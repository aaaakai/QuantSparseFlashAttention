"""Run identical QSFA and native CANN cases for msprof task-level comparison."""
import argparse
import importlib.metadata
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

import ascendc_reference
import qsfa
from accuracy import configure_device, summarize
from common import digest, model_inputs, prepare_model_runner
from model_perf import TOLERANCE, sample_rows


def shapes(group):
    if group == 'smoke':
        return [(1, 6, 4096), (1, 8192, 16384), (4, 4096, 8192)]
    if group == 'pilot':
        return [(1, 1024, 1024), (1, 8192, 1024), (1, 8192, 131072), (1, 6, 1024), (20, 6, 1048576)]
    if group == 'decode':
        return [(b, 6, 1024 << i) for b in range(1, 21) for i in range(11)]
    span = int(group.split('-')[1])
    return [(1, span, 1024 * k) for k in range(1, 129)]


def native_runner(args):
    q, kv, indices, table, offsets, _, lengths, cap, sinks, scale, mask, _, _, packed, lse = args
    assert packed and mask == 3 and cap is None and sinks is None and not lse
    assert all(t.is_contiguous() for t in (q, kv, indices, table, offsets, lengths))
    # Model inputs already have valid causal indices followed by -1 and native packed KV bytes.
    # Both implementations read exactly these device buffers. CANN takes inclusive Q ends.
    q_ends = offsets[1:]
    out = torch.full((q.shape[0], 64, 512), float('nan'), dtype=q.dtype, device=q.device)
    maxima = torch.empty(1, dtype=torch.float32, device=q.device)
    sums = torch.empty_like(maxima)
    # Match the Torch V2 wrapper: sinks=None creates one zero logit per head.
    zero_sink = torch.zeros(q.shape[1], dtype=torch.float32, device=q.device)
    stream = torch.npu.current_stream(q.device).npu_stream
    ptrs = [t.data_ptr() if t is not None else None for t in
            (q, kv, indices, table, q_ends, lengths, zero_sink, out, maxima, sums)]
    launch, _ = ascendc_reference._load()

    def run():
        status = launch(*ptrs, stream, q.shape[0], table.shape[0], kv.shape[0], table.shape[1], scale, mask, False)
        if status:
            raise RuntimeError(f'native CANN returned status {status}')
        return out, maxima[:0]

    # Keep all tensors alive while their data pointers are used by CANN.
    return run, (q_ends, zero_sink, out, maxima, sums)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', choices=('smoke','pilot','prefill-1024','prefill-4096','prefill-8192','decode'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--trials', type=int, default=7)
    parser.add_argument('--page-order', choices=('sequential', 'shuffled'),
                        default=os.environ.get('QSFA_PROFILE_PAGE_ORDER', 'sequential'))
    parser.add_argument('--case-file', type=Path, help='JSON list of [B, S1, S2] triples')
    parser.add_argument('--part', type=int, default=0)
    parser.add_argument('--parts', type=int, default=1)
    args = parser.parse_args()
    assert 0 <= args.part < args.parts and args.warmup >= 1 and args.trials >= 1
    configure_device('npu:0')
    planned = json.loads(args.case_file.read_text()) if args.case_file else shapes(args.group)
    cases = planned[args.part::args.parts]
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    meta = dict(group=args.group, part=args.part, parts=args.parts, physical_device=os.environ['ASCEND_RT_VISIBLE_DEVICES'],
                device=torch.npu.get_device_name(), catlass=importlib.metadata.version('ascend-catlass-dsl'),
                qsfa_sha256=digest(qsfa.__file__), dispatch_sha256=digest(qsfa.run.__code__.co_filename),
                operator_files={p.name:digest(p) for p in sorted(Path(qsfa.__file__).parent.glob("*.py"))},
                ascendc_sink="explicit_fp32_zeros_64", reference=ascendc_reference.provenance(),
                warmup=args.warmup, trials=args.trials, cases=len(cases), peak_tflops=432, page_order=args.page_order)
    (dest / 'environment.json').write_text(json.dumps(meta, indent=2)+'\n')
    storage = None
    group = None
    events = [torch.npu.Event(enable_timing=True) for _ in range(2)]
    with (dest / 'calls.jsonl').open('x', buffering=1) as log, (dest / 'checks.jsonl').open('x', buffering=1) as checks:
        for ordinal, (b, s1, s2) in enumerate(cases):
            if group != (b, s1):
                storage = None
                group = (b, s1)
            if b * s1 >= 81920:
                torch.npu.empty_cache()
            storage, data = model_inputs(b, s1, s2, 'npu:0', storage)
            if args.page_order == 'shuffled':
                table = data[3]
                rng = np.random.default_rng(39001 + s1 + s2)
                pages = rng.permutation(table.numel()).astype(np.int32).reshape(b, -1)
                table.copy_(torch.from_numpy(pages))
            catlass = prepare_model_runner(data)
            native, keepalive = native_runner(data)
            case = dict(B=b, S1=s1, S2=s2)
            rows = sample_rows(case)
            row_outputs = {}
            torch.npu.synchronize()
            for trial in range(-args.warmup, args.trials):
                order = ('qsfa', 'ascendc') if (ordinal+trial)%2 == 0 else ('ascendc', 'qsfa')
                for name in order:
                    begin = time.time_ns()
                    events[0].record()
                    result = catlass() if name == 'qsfa' else native()
                    events[1].record()
                    torch.npu.synchronize()
                    end = time.time_ns()
                    print(json.dumps({**case,'implementation':name,'trial':trial,'begin_ns':begin,'end_ns':end,
                                      'event_ms':events[0].elapsed_time(events[1])}), file=log)
                    if trial == -1:
                        row_outputs[name] = (torch.stack([result[0][r].cpu() for r in rows]),result[1].cpu())
                    del result
                if trial == -1:
                    acc = summarize(row_outputs['qsfa'],row_outputs['ascendc'],TOLERANCE)
                    print(json.dumps({**case,'rows':rows,'accuracy':acc}),file=checks)
                    print('CASE',ordinal+1,len(cases),b,s1,s2,'accuracy',acc['passed'],flush=True)
                    if not acc['passed']:
                        raise RuntimeError(f'AscendC comparison failed at {case}: {acc}')
            del native, keepalive, catlass, data, row_outputs


if __name__ == '__main__':
    main()
