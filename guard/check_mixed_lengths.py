"""Check one fixed allocation with different live KV lengths and physical page maps per sequence."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import affine_indices, model_inputs, prepare_model_runner
from measure import pytest_check, row_golden
from model_rows import audit_l2
from pytest_reference import pytest_outputs

# Include short Decode, the TopK transition, zero-visible query prefixes and long KV.
CASES = (
    (6, 2317, (2317, 2173, 2045, 1025)),
    (37, 12557, (12557, 2051, 1049)),
    (727, 2843, (2843, 2801, 1777)),
    (739, 2917, (2917, 2801, 1231)),
    (1025, 3217, (3217, 3109, 1793)),
    (1023, 1151, (1151, 1037, 1024)),
    (2371, 18773, (18773, 4409, 1031)),
    (3819, 5857, (5857, 5803, 2039)),
    (7531, 982451, (982451, 9573, 1025)),
    (4097, 477773, (477773, 417961, 300017, 170041, 8193, 6141, 2047, 1025)),
)


@torch.inference_mode()
def check(span, capacity, lengths):
    batch = len(lengths)
    _, inputs = model_inputs(batch, span, capacity, 'npu:0')
    query, kv, indices, table = inputs[:4]
    device = query.device
    rng = np.random.default_rng(995773 + span + capacity)
    # Disjoint physical pages in random order. Poison the unused part of each last page.
    mapping = rng.permutation(table.numel()).astype(np.int32).reshape(batch, -1)
    table.copy_(torch.from_numpy(mapping))
    inputs[6].copy_(torch.tensor(lengths, dtype=torch.int32))
    selected = []
    records = []
    live_counts = []
    for seq, length in enumerate(lengths):
        count = (np.arange(1, span + 1, dtype=np.int32) + length - span).clip(min=0)
        ids = affine_indices(count, rng)
        indices[seq * span:(seq + 1) * span].copy_(torch.from_numpy(ids))
        if length % 128:
            tail = kv[int(mapping[seq, length // 128]), length % 128:]
            tail[..., :512].fill_(0x48)
            tail[..., 640:].view(torch.float32).fill_(64.)
        positions = set(range(span)) if span == 6 else {0, 1, span // 2, span - 1}
        for visible in (0, 1, 127, 128, 129, 2047, 2048, 2049):
            pos = visible - (length - span) - 1
            if 0 <= pos < span:
                positions.add(pos)
        for pos in sorted(positions):
            selected.append(seq * span + pos)
            n = min(2048, int(count[pos]))
            live_counts.append(n)
            tokens = ids[pos, :n]
            assert np.all((tokens >= 0) & (tokens < count[pos])) and np.all(ids[pos, n:] == -1)
            physical = mapping[seq, tokens // 128].astype(np.int64) * 128 + tokens % 128
            keys = kv.reshape(-1, 656).index_select(0, torch.from_numpy(physical).to(device)).cpu()
            records.append(keys)
    output, _ = prepare_model_runner(inputs)()
    rows = torch.tensor(selected, device=device, dtype=torch.long)
    actual = output.index_select(0, rows).cpu()
    q = query.index_select(0, rows).cpu()
    high = row_golden(q, records, inputs[9])
    original = pytest_outputs(q, records, 771103 + span, inputs[9])['default']
    l2 = audit_l2(actual, high, original.bfloat16())
    upstream = pytest_check(original, actual)
    empty = [i for i, n in enumerate(live_counts) if not n]
    zeros = all(torch.count_nonzero(actual[i]).item() == 0 for i in empty)
    return dict(B=batch, S1=span, capacity=capacity, live_lengths=lengths, rows=selected,
                live_counts=live_counts, empty_rows_zero=zeros, l2=l2, upstream=upstream,
                passed=l2['passed'] and upstream['pass'] and zeros)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    results = []
    for spec in CASES:
        result = check(*spec)
        print(result['S1'], result['capacity'], result['passed'], result['l2']['ratios'], flush=True)
        results.append(result)
    args.output.write_text(json.dumps(results, indent=2) + '\n')
    raise SystemExit(int(any(not r['passed'] for r in results)))
