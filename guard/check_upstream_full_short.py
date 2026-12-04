"""Run upstream check_result on the complete B=1 attention tensors for S2=1024."""
import hashlib

import pytest
import torch

import ascendc_reference
from check_upstream_accuracy import CASES, compare, device, write_result
from common import model_inputs, prepare_model_runner
from pytest_reference import pytest_outputs

SHORT_CASES = [c for c in CASES if c['strategy']['case_spec']['B'] == 1
               and c['strategy']['case_spec']['S2'] == 1024]


def full_reference(data, seed):
    q, kv, ids, table = (t.cpu() for t in data[:4])
    scale = data[9]
    total = len(q)
    capacity = int(data[6][0])
    raw = kv.view(torch.uint8).reshape(-1, 656)
    result = torch.empty(total, 64, 512, dtype=torch.float32)
    # Each CPU projection preserves the actual sparse order. check_result below sees one tensor.
    for first in range(0, total, 32):
        queries = q[first:first+32]
        records = []
        for pos, indices in enumerate(ids[first:first+32], start=first):
            visible = max(0, capacity - total + pos + 1)
            count = min(2048, visible)
            live = indices[:count].long()
            assert bool(((live >= 0) & (live < visible)).all()) and bool((indices[count:] == -1).all())
            physical = table[0, live // 128].long() * 128 + live % 128
            records.append(raw.index_select(0, physical))
        result[first:first+len(queries)] = pytest_outputs(queries, records, seed+first, scale)['default']
    return result


@pytest.mark.parametrize('case', SHORT_CASES, ids=[c['strategy']['case_spec']['uuid'] for c in SHORT_CASES])
@torch.inference_mode()
def test_full_short_context(case, device):
    spec = case['strategy']['case_spec']
    qlen = spec['S1']
    _, data = model_inputs(1, qlen, spec['S2'], 'npu:0')
    qsfa = prepare_model_runner(data)()[0].cpu()
    native, _ = ascendc_reference.run(data)
    native = native.cpu()
    expected = full_reference(data, 771001+case['id'])
    first_live = max(0, qlen-spec['S2'])
    if first_live:
        for value in (expected, qsfa, native):
            assert torch.count_nonzero(value[:first_live]) == 0
    result = dict(**device, id=case['id'], uuid=spec['uuid'], B=1, S1=qlen, S2=spec['S2'],
                  total_rows=qlen, empty_rows=first_live,
                  golden_sha256=hashlib.sha256(expected.numpy()).hexdigest(),
                  qsfa=compare(expected, qsfa), ascendc=compare(expected, native))
    if first_live:
        result['nonempty_qsfa'] = compare(expected[first_live:], qsfa[first_live:])
    else:
        result['nonempty_qsfa'] = result['qsfa']
    rows = spec['rows']
    result['sampled_sha256'] = {
        'qsfa': hashlib.sha256(qsfa[rows].float().numpy().tobytes()).hexdigest(),
        'ascendc': hashlib.sha256(native[rows].float().numpy().tobytes()).hexdigest(),
        'golden': hashlib.sha256(expected[rows].numpy().tobytes()).hexdigest(),
    }
    write_result(result)
    assert result['ascendc']['status'] == 'Pass', result['ascendc']['matched_percent']
    assert result['qsfa']['status'] == 'Pass', result['qsfa']['matched_percent']
