"""Functional ACL Graph acceptance for the documented model grid; no timers or profiler."""
import argparse
import gc
import hashlib
import importlib.metadata
import itertools
import json
import os
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import qsfa
from common import PERF_SCALE, affine_indices, kv_cpu
from qsfa_model_op import QSFAModelAttention, model_graph_backend

SPANS = (6, 1024, 4096, 8192)
CAPS = (1024, 10240, 102400, 1048576)
GRID = list(itertools.product(range(1, 21), SPANS, CAPS))


@lru_cache(maxsize=16)
def host_indices(s1, s2):
    visible = np.maximum(0, np.arange(1, s1 + 1, dtype=np.int32) + s2 - s1)
    return torch.from_numpy(affine_indices(visible, np.random.default_rng(22003+s1+s2)))


def fill_periodic(shape, tile):
    out = torch.empty(shape, dtype=tile.dtype, device=tile.device)
    n = min(tile.shape[0], shape[0]); out[:n].copy_(tile[:n])
    while n < shape[0]:
        count = min(n, shape[0]-n)
        out[n:n+count].copy_(out[:count]); n += count
    return out


def inputs(b, s1, s2):
    t, p = b*s1, (s2+127)//128
    rng = np.random.default_rng(10201)
    qt = torch.from_numpy(rng.standard_normal((17, 64, 576), dtype=np.float32)*0.55).bfloat16().npu()
    q = fill_periodic((t, 64, 576), qt)
    kv = fill_periodic((b*p, 128, 1, 656), kv_cpu(rng, 17).npu())
    ids = fill_periodic((t, 2048), host_indices(s1, s2).npu())
    table = torch.arange(b*p, dtype=torch.int32, device=q.device).reshape(b, p)
    lengths = torch.full((b,), s2, device=q.device, dtype=torch.int32)
    cu = torch.arange(0, (b+1)*s1, s1, device=q.device, dtype=torch.int32)
    return (q, kv, ids, table, lengths), cu


def reference(args, cu):
    q, kv, ids, table, lengths = args
    return qsfa.run(q, 2, ori_kv=kv, ori_sparse_indices=ids, ori_block_table=table,
                    cu_seqlens_q=cu, seqused_ori_kv=lengths, softmax_scale=PERF_SCALE,
                    ori_mask_mode=3, layout_q='TND', layout_kv='PA_BBND',
                    packed_causal_topk=True, sinks=None, return_softmax_lse=False)[0]


def compare(y, expected):
    assert y.shape == expected.shape and y.dtype == expected.dtype == torch.bfloat16
    for i in range(0, y.shape[0], 2048):
        assert torch.equal(y[i:i+2048], expected[i:i+2048]), ('eager mismatch at row block', i)


def check(b, s1, s2):
    args, cu = inputs(b, s1, s2)
    evidence = Counter()
    graph_ids = {'capture_end': set(), 'replay': set()}
    real_backend = model_graph_backend()

    def backend(gm, example_inputs):
        ops = [n.target for n in gm.graph.nodes if n.op == 'call_function']
        assert ops.count(torch.ops.qsfa.model_attention.default) == 1, ops
        evidence['fx_graphs'] += 1
        return real_backend(gm, example_inputs)

    def observe(name, original):
        def call(self, *a, **kw):
            result = original(self, *a, **kw)
            evidence[name] += 1
            graph_ids[name].add(id(self))
            return result
        return call

    mod = QSFAModelAttention().eval()
    # Prime CATLASS JIT and device constants outside capture; compare with the public eager route.
    warmup = mod(*args)
    torch.npu.synchronize()
    del warmup
    with ExitStack() as stack:
        for name in ('capture_end', 'replay'):
            stack.enter_context(patch.object(torch.npu.NPUGraph, name, observe(name, getattr(torch.npu.NPUGraph, name))))
        compiled = torch.compile(mod, backend=backend, fullgraph=True, dynamic=False)
        out = compiled(*args)
        compare(out, reference(args, cu))
        before = out[-1, :2].cpu()
        del out
        captured = evidence['capture_end']; replays = evidence['replay']
        first_replayed = set(graph_ids['replay'])
        assert captured >= 1 and first_replayed and first_replayed <= graph_ids['capture_end'], dict(evidence)
        args[0].neg_()
        args[3].copy_(args[3].flip([1]))
        args[4].sub_(torch.arange(1, b + 1, dtype=torch.int32, device=args[4].device))
        out = compiled(*args)
        compare(out, reference(args, cu))
        assert not torch.equal(before, out[-1, :2].cpu()), 'live-input witness did not change'
        assert evidence['fx_graphs'] == 1 and evidence['capture_end'] == captured
        assert evidence['replay'] > replays, ('no device replay on changed input', dict(evidence))
        assert graph_ids['replay'] == first_replayed, 'changed inputs did not reuse the captured graph'
    return dict(evidence, output_elements=out.numel(), full_output_checks=2, live_input_changed=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--case', action='append', help='B,S1,S2; default: all 320 cases')
    p.add_argument('--part', type=int, default=0)
    p.add_argument('--parts', type=int, default=1)
    args = p.parse_args()
    if not 0 <= args.part < args.parts:
        p.error('expected 0 <= part < parts')
    cases = [tuple(map(int, x.split(','))) for x in args.case] if args.case else GRID
    if len(cases) != len(set(cases)) or any(not (1 <= b <= 20 and 6 <= q <= 8192 and 1024 <= k <= 1048576) for b, q, k in cases):
        p.error('duplicate model case or shape outside the model range')
    cases = cases[args.part::args.parts]
    torch.npu.set_device(0); torch.npu.set_compile_mode(jit_compile=False)
    torch._dynamo.config.suppress_errors = False
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    source = {x.relative_to(root).as_posix():hashlib.sha256(x.read_bytes()).hexdigest()
              for x in sorted([*root.joinpath('operator').glob('*.py'), Path(__file__), Path(__file__).with_name('qsfa_model_op.py')])}
    meta = dict(torch=torch.__version__, torch_npu=importlib.metadata.version('torch-npu'),
                device=torch.npu.get_device_name(), physical_device=os.getenv('ASCEND_RT_VISIBLE_DEVICES'),
                backend='npugraph_ex', fullgraph=True, dynamic=False, clone_input=False, source=source, cases=cases)
    with (args.output/'environment.json').open('x') as f:
        json.dump(meta, f, indent=2)
    with (args.output/'cases.jsonl').open('x', buffering=1) as f, torch.no_grad():
        for b, s1, s2 in cases:
            row = dict(B=b, S1=s1, S2=s2)
            torch._dynamo.reset(); gc.collect(); torch.npu.empty_cache()
            try:
                row.update(check(b,s1,s2), status='passed')
            except Exception as e:
                print(json.dumps(dict(row, status='failed', error=repr(e))), file=f)
                raise
            print(json.dumps(row), file=f)
            print('PASS', b, s1, s2, flush=True)


if __name__ == '__main__':
    main()
