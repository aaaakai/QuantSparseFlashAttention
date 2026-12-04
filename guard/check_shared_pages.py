"""Check shared, invalid and remapped physical pages in the long-Prefill workspace."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import qsfa
from common import kv_cpu, model_inputs
from measure import pytest_check, row_golden
from model_rows import audit_l2
from pytest_reference import pytest_outputs
from qsfa_aclgraph import QSFAGraph


@torch.no_grad()
def check():
    batch, span, capacity, pool_size = 8, 4097, 277771, 17
    storage, data = model_inputs(batch, span, capacity, 'npu:0')
    q, ids, table, cu, lengths, scale = (data[i] for i in (0, 2, 3, 4, 6, 9))
    del data, storage
    rng = np.random.default_rng(639771)
    pool = kv_cpu(rng, pool_size).npu()
    width = table.shape[1]
    mapping = rng.integers(0, pool_size, (batch, width), dtype=np.int32)
    mapping[:, 3], mapping[:, 5] = -1, pool_size + 7
    table.copy_(torch.from_numpy(mapping))
    live = [capacity, 207799, 87043, 53279, 19073, 6141, 4651, 1025]
    lengths.copy_(torch.tensor(live, dtype=torch.int32))
    rows, selections = [], []
    for seq in range(batch):
        for pos in (0, span // 2, span - 1):
            row = seq * span + pos
            visible = max(0, live[seq] - span + pos + 1)
            n = 0 if (seq == pos == 0 or visible == 0) else min(384, visible)
            tokens = rng.integers(0, visible, n, dtype=np.int32) if n else np.empty(0, np.int32)
            # Keep the valid prefix in pytest's 128-token order. Add both kinds of
            # invalid physical page in a later tile. Repeated token IDs are legal.
            tokens = tokens[~np.isin(tokens // 128, (3, 5))]
            tail = [128 * page for page in (3, 5) if 128 * page < visible]
            sparse = torch.full((2048,), -1, dtype=torch.int32)
            sparse[:len(tokens)] = torch.from_numpy(tokens)
            sparse[len(tokens):len(tokens) + len(tail)] = torch.tensor(tail, dtype=torch.int32)
            ids[row].copy_(sparse)
            rows.append(row)
            selections.append((seq, tokens))
    assert any((tokens // 128 >= pool_size).any() for _, tokens in selections)
    where = torch.tensor(rows, device=q.device, dtype=torch.long)
    chosen_q = q.index_select(0, where).cpu()
    kwargs = dict(ori_kv=pool, ori_sparse_indices=ids, ori_block_table=table,
                  seqused_ori_kv=lengths, softmax_scale=scale, ori_mask_mode=3,
                  layout_q='TND', layout_kv='PA_BBND', packed_causal_topk=True,
                  return_softmax_lse=False, sinks=None)
    graph = QSFAGraph(q, cu_seqlens_q=cu, **kwargs)
    results, previous = [], None
    for state in ('initial', 'remap_shared_pages', 'modify_kv_in_place'):
        if state == 'remap_shared_pages':
            valid = (mapping >= 0) & (mapping < pool_size)
            mapping[valid] = (mapping[valid] + 1) % pool_size
            table.copy_(torch.from_numpy(mapping))
        elif state == 'modify_kv_in_place':
            pool[..., 640:].view(torch.float32).mul_(-0.5)
        out, _ = graph.replay()
        eager, _ = qsfa.run(q, 2, cu_seqlens_q=cu, **kwargs)
        for start in range(0, out.shape[0], 1024):
            assert torch.equal(out[start:start + 1024], eager[start:start + 1024])
        actual = out.index_select(0, where).cpu()
        del eager
        if previous is not None:
            assert not torch.equal(previous, actual)
        previous = actual
        records = []
        for seq, tokens in selections:
            address = mapping[seq, tokens // 128].astype(np.int64) * 128 + tokens % 128
            records.append(pool.reshape(-1, 656).index_select(0, torch.from_numpy(address).to(q.device)).cpu())
        high = row_golden(chosen_q, records, scale)
        peer = pytest_outputs(chosen_q, records, 19033, scale)['default']
        ratios = audit_l2(actual, high, peer.bfloat16())
        upstream = pytest_check(peer, actual)
        empty_zero = all(not actual[i].count_nonzero().item() for i, (_, t) in enumerate(selections) if not len(t))
        results.append(dict(state=state, rows=rows, l2=ratios, upstream=upstream,
                            empty_zero=empty_zero, full_replay_equals_eager=True,
                            passed=bool(empty_zero and ratios['passed'] and upstream['pass'])))
    return dict(B=batch, S1=span, S2=capacity, physical_pages=pool_size,
                pages_per_sequence=width, live_lengths=live, states=results,
                passed=all(x['passed'] for x in results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    result = check()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print([(s['state'], s['passed'], s['l2']['ratios']) for s in result['states']], flush=True)
    raise SystemExit(int(not result['passed']))
