"""Check negative scale, valid duplicates, page remaps and empty selections on each native route."""
import argparse
import json
from pathlib import Path

import torch
from common import model_inputs, prepare_model_runner
from measure import row_golden
from model_rows import audit_l2
from pytest_reference import pytest_outputs


@torch.no_grad()
def check(context, sign):
    span = 4096
    _, inputs = model_inputs(1, span, context, 'npu:0')
    inputs = list(inputs)
    q, kv, ids, table = inputs[:4]
    inputs[9] = sign * float(inputs[9])
    # Reverse physical page ownership and clear one page. Selected records below
    # are gathered from the live table and keep their original 128-KV ordering.
    table.copy_(table.flip((1,)))
    table[0, 3] = -1
    rows = [0, span // 2, span - 1]
    for row in rows:
        ids[row].fill_(-1)
    for row, count in zip(rows[1:], (256, 384)):
        repeated = torch.arange(count, dtype=torch.int32, device=q.device) // 2
        ids[row, :count] = repeated + 5 * 128
        ids[row, count:count + 128] = 3 * 128
    out, _ = prepare_model_runner(inputs)()
    where = torch.tensor(rows, dtype=torch.long, device=q.device)
    observed = out.index_select(0, where).cpu()
    blocks = table[0].cpu().long()
    tokens = ids.index_select(0, where).cpu().long()
    records = []
    for logical in tokens:
        logical = logical[logical >= 0]
        page = blocks[logical // 128]
        keep = page >= 0
        physical = page[keep] * 128 + logical[keep] % 128
        records.append(kv.view(-1, 656).index_select(0, physical.to(q.device)).cpu())
    # The all-masked row has the single implicit sink and an exact zero output.
    # Check the two nonempty rows against the original pytest and independent CPU FP64.
    query = q.index_select(0, where[1:]).cpu()
    high = row_golden(query, records[1:], inputs[9])
    peer = pytest_outputs(query, records[1:], 27641, inputs[9])['default'].bfloat16()
    l2 = audit_l2(observed[1:], high, peer)
    empty_zero = bool((observed[0] == 0).all())
    return dict(S1=span, S2=context, scale=inputs[9], rows=rows, empty_zero=empty_zero,
                valid_counts=[len(r) for r in records], l2=l2,
                passed=bool(l2['passed'] and empty_zero and torch.isfinite(observed).all()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, nargs='?')
    args = parser.parse_args()
    tests = [check(k, sign) for sign in (-1, 1) for k in (10240, 102400, 1048576)]
    text = json.dumps(tests, indent=2) + '\n'
    print(text, flush=True)
    if args.output:
        args.output.write_text(text)
    raise SystemExit(int(not all(t['passed'] for t in tests)))
