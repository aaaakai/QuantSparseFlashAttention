"""Compare graph replay against eager QSFA after live input changes on an Ascend NPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch_npu

from common import model_inputs
import qsfa
from qsfa_aclgraph import QSFAGraph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('case', choices=('decode', 'prefill', 'predecode'))
    parser.add_argument('--lse', action='store_true')
    opts = parser.parse_args()
    batch, s1, s2 = {'decode': (1, 6, 4096), 'prefill': (1, 8192, 16384),
                     'predecode': (4, 4096, 8192)}[opts.case]
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    _, args = model_inputs(batch, s1, s2, 'npu:0')
    q, kv, ids, table, cu, _, lengths, _, _, scale, mask, layout_q, layout_kv, packed, _ = args
    kwargs = dict(ori_kv=kv, ori_sparse_indices=ids, ori_block_table=table,
                  seqused_ori_kv=lengths, softmax_scale=scale, ori_mask_mode=mask,
                  layout_q=layout_q, layout_kv=layout_kv, packed_causal_topk=packed,
                  return_softmax_lse=opts.lse, sinks=None)
    decode = opts.case == 'decode'
    if decode:
        # Reserve 4096 KV slots, then capture with legal packed indices for a 1024-token prefix.
        lengths.fill_(1024)
        slots = torch.arange(2048, dtype=torch.int32, device=q.device)
        visible = 1024 - s1 + torch.arange(1, s1 + 1, dtype=torch.int32, device=q.device)
        ids.copy_(torch.where(slots < visible[:, None], slots, -1))
        kwargs['seqused_q'] = cu[1:] - cu[:-1]
    else:
        kwargs['cu_seqlens_q'] = cu
    print('Capturing', opts.case, (batch, s1, s2), 'lse', opts.lse, flush=True)
    plan = QSFAGraph(q, **kwargs)
    checks = []
    previous = None

    def check(step, changed=True):
        nonlocal previous
        y, lse = plan.replay()
        eager_y, eager_lse = qsfa.run(q, 2, **kwargs)
        assert torch.equal(y, eager_y), (step, 'output')
        assert torch.equal(lse, eager_lse), (step, 'lse')
        sample = y[-1, :2].cpu()
        if previous is not None:
            assert (not torch.equal(sample, previous)) == changed, (step, 'change witness')
        if step == 'grow_kv':
            # All new IDs exceed the captured length, so a stale length would give zeros.
            assert bool(sample.count_nonzero()), step
        if step == 'zero_kv_values':
            assert sample.count_nonzero().item() == 0, step
        previous = sample
        checks.append(step)
        print('PASS', step, flush=True)

    check('initial')
    q.neg_()
    check('update_q')
    if decode:
        lengths.fill_(s2)
        # Every new ID is visible even to the first query and exceeds the capture-time KV length.
        ids.copy_(slots + (s2 - 2048 - s1 + 1))
        check('grow_kv')
    table.copy_(table.flip([1]))
    check('remap_pages')
    kv[..., :512].zero_()
    check('zero_kv_values')
    check('repeat', changed=False)
    result = dict(case=opts.case, B=batch, S1=s1, S2_capacity=s2,
                  capture_kv_length=1024 if decode else s2, lse=opts.lse,
                  physical_device=os.getenv('ASCEND_RT_VISIBLE_DEVICES'),
                  torch=torch.__version__, torch_npu=torch_npu.__version__,
                  entry=str(Path(qsfa.__file__).resolve()),
                  dispatch_sha256=hashlib.sha256(Path(qsfa.run.__code__.co_filename).read_bytes()).hexdigest(),
                  graph_equals_eager=checks)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    with torch.no_grad():
        main()
