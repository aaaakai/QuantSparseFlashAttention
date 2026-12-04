"""Compare native online Prefill, direct BF16 replay and both CPU references on extreme inputs."""
import argparse
import json
from pathlib import Path

import torch
from common import model_inputs, prepare_model_runner
from measure import row_golden
from model_rows import audit_l2
from pytest_reference import pytest_outputs
from qsfa_group_wide import _run_quant_mode2
from qsfa_uniform_partition import model_offsets


@torch.no_grad()
def measure_edge(name):
    span, context = 4096, 10240
    _, inputs = model_inputs(1, span, context, 'npu:0')
    q, kv, ids, table, _, _, lengths, _, _, scale, *_ = inputs
    records = kv.view(-1, 656)
    rows = [0, span // 2, span - 1]
    selected = int(ids[0, 256 if name == 'large-score' else 0].item())
    if name == 'large-query':
        q[0, 0, 0] = 4096.
    elif name == 'tiny-query':
        q[0, 0, 0] = 1e-15
    elif name == 'tiny-rope':
        records[selected, 512:640].view(torch.bfloat16)[0] = 1e-15
    elif name == 'large-value':
        records[selected, :128].fill_(0x38)  # E4M3 value +1
        records[selected, 640:].view(torch.float32)[0] = 128.
    elif name == 'large-score':
        # Put a late maximum in tile three, after the first transport basis is set.
        q[0, 0].zero_()
        q[0, 0, :128] = 12.
        records[selected, :128].fill_(0x38)
        records[selected, 640:].view(torch.float32)[0] = 1.
    else:
        raise ValueError(name)
    output, _ = prepare_model_runner(inputs)()
    with model_offsets(1, span, q.device) as cu:
        exact, _ = _run_quant_mode2(q, kv, ids, table, cu, None, lengths, None, None,
                                    scale, 3, False, True,
                                    destination=torch.empty_like(output))
    selected_rows = torch.tensor(rows, dtype=torch.long, device=q.device)
    queries = q.index_select(0, selected_rows).cpu()
    tokens = ids.index_select(0, selected_rows).cpu().long()
    packed = [records.index_select(0, row.to(q.device)).cpu() for row in tokens]
    shift = None
    if name == 'large-score':
        rec = packed[0]
        content = rec[:, :512].contiguous().view(torch.float8_e4m3fn).float().view(-1, 4, 128)
        coeff = rec[:, 640:].contiguous().view(torch.float32)
        key = (content * coeff[:, :, None]).flatten(1).bfloat16().float()
        logits = (key @ queries[0, 0, :512].float()) * scale
        first = max(0.0, logits[:128].max().item())
        shift = max(0.0, logits.max().item()) - first
        assert shift > 32.0, shift
    high = row_golden(queries, packed, scale)
    peer = pytest_outputs(queries, packed, 771001, scale)['default'].bfloat16()
    actual = output.index_select(0, selected_rows).cpu()
    control = exact.index_select(0, selected_rows).cpu()
    checks = {k: audit_l2(x, high, peer) for k, x in [('public', actual), ('direct', control)]}
    # Count full-output differences in slices to avoid a 256-MiB boolean temporary.
    differences = sum(int((a != b).sum().item()) for a, b in zip(output.split(256), exact.split(256)))
    return dict(name=name, max_shift_from_first=shift, rows=rows, l2=checks, elements=output.numel(),
                different_from_direct=differences,
                passed=all(c['passed'] for c in checks.values()) and bool(torch.isfinite(actual).all()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = []
    for name in ('large-query', 'tiny-query', 'tiny-rope', 'large-value', 'large-score'):
        result = measure_edge(name)
        print(json.dumps(result), flush=True)
        rows.append(result)
    args.output.write_text(json.dumps(rows, indent=2) + '\n')
    raise SystemExit(int(not all(row['passed'] for row in rows)))
