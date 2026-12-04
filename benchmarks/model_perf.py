"""Measure full batch QSFA scenarios; keep actual samples and failures incrementally."""

import argparse
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import statistics
import time
import traceback

import torch

import ascendc_reference
import reference
from accuracy import configure_device, deadline, summarize, synchronize
from common import (BASE_SHA, CANDIDATE_SHA, ROOT, digest, load_candidate, load_jsonl,
                    model_inputs, run_candidate)

ALIGNMENT_RESERVE = 256 * 1024**2
MAX_QUERY_ROWS = 1 + (2**31 - 1) // (64 * 576)
TOLERANCE = dict(max_atol=0.015, max_rtol=0.02, required_matched_ratio=0.999,
                 max_error_cap=0.06, allow_negative_inf=True)


def sample_rows(case):
    b, s1, s2 = (case[name] for name in ('B', 'S1', 'S2'))
    first_visible = max(0, s1 - s2)
    return sorted({0, first_visible, s1 - 1, (b // 2) * s1 + first_visible,
                   (b - 1) * s1 + min(s1 - 1, first_visible + 128), b * s1 - 1})


def contract_check(candidate):
    q = torch.empty((1, 64, 576), dtype=torch.bfloat16)
    kv = torch.empty((1, 128, 1, 656), dtype=torch.uint8)
    page_limit = int(getattr(candidate, '_MODE2_MAX_PAGES_PER_SEQ', 1024))
    table = torch.zeros((1, page_limit + 1), dtype=torch.int32)
    try:
        candidate.run(q, 2, ori_kv=kv, ori_block_table=table, layout_q='TND', layout_kv='PA_BBND')
    except ValueError as exc:
        text = str(exc)
        if 'page-table columns' in text:
            return {'status': 'rejected_as_expected', 'max_pages_per_seq': page_limit, 'error': text}
        if 'ori_sparse_indices' in text:
            return {'status': 'unexpectedly_accepted', 'max_pages_per_seq': page_limit,
                    'probe': 'page-table validation passed; probe stopped at missing sparse indices'}
        raise
    raise AssertionError('candidate did not reject an 8192-column page table')


def small_output(result, rows):
    y, lse = result
    return torch.stack([y[i].cpu() for i in rows]), lse.cpu()


def inputs_for_reference(args, rows, reference_kind='ascendc', details=None):
    if reference_kind == 'ascendc':
        return ascendc_reference.run(args, rows=rows, details=details)
    if reference_kind != 'fp32':
        raise ValueError(f'unrecognized reference {reference_kind}')
    # Gather against short flat views when the pool spans multiple GiB. This
    # keeps PyTorch indexing ranges small while checking the exact on-device bytes.
    if args[1].shape[0] <= 16384:
        return reference.run_rows(args, rows)
    q, kv, indices, table, _, _, lengths, *flags = args
    q_seq = q.shape[0] // table.shape[0]
    outputs = []
    for row in rows:
        batch, local = divmod(row, q_seq)
        pages = table.shape[1]
        narrow_kv = kv[batch * pages:(batch + 1) * pages]
        local_table = torch.arange(pages, dtype=torch.int32, device='cpu').reshape(1, -1).to(q.device)
        one = (q[batch*q_seq:(batch+1)*q_seq], narrow_kv,
               indices[batch*q_seq:(batch+1)*q_seq], local_table,
               None, torch.tensor([q_seq], dtype=torch.int32, device='cpu').to(q.device),
               lengths[batch:batch+1], *flags)
        outputs.append(reference.run_rows(one, [local])[0].cpu())
    return torch.cat(outputs, dim=0), torch.empty(0, dtype=torch.float32)


def timings(samples):
    return dict(mean_ms=statistics.mean(samples), median_ms=statistics.median(samples),
                std_ms=statistics.pstdev(samples), all_ms=samples)



def prepare_candidate_runner(candidate, inputs, batch, q_span):
    q, kv, indices, table, offsets, q_lengths, kv_lengths, topk, sinks, scale, mask, layout_q, layout_kv, packed, lse = inputs
    max_sequences = max(1, int(getattr(candidate, '_MODE2_SINGLE_LAUNCH_ROWS', MAX_QUERY_ROWS)) // q_span)
    chunks = []
    for first in range(0, batch, max_sequences):
        last = min(batch, first + max_sequences)
        if first == 0 and last == batch:
            part = inputs
        else:
            lo, hi = first * q_span, last * q_span
            fixed_lengths = torch.full((last-first,), q_span, dtype=torch.int32, device=q.device)
            part = (q[lo:hi], kv, indices[lo:hi], table[first:last], None, fixed_lengths,
                    kv_lengths[first:last], topk[lo:hi] if topk is not None else None,
                    sinks, scale, mask, layout_q, layout_kv, packed, lse)
        chunks.append(part)

    def run(join=True):
        outputs = [run_candidate(candidate, part) for part in chunks]
        if not join or len(outputs) == 1:
            return outputs[0] if len(outputs) == 1 else outputs
        ys = torch.cat([item[0] for item in outputs], dim=0)
        if outputs[0][1].numel():
            lses = torch.cat([item[1] for item in outputs], dim=1)
        else:
            lses = outputs[0][1]
        return ys, lses

    return run, len(chunks)

def model_case(candidate, case, opt, q_storage):
    b, s1, s2 = (case[name] for name in ('B', 'S1', 'S2'))
    record = dict(case)
    stage = 'memory_precheck'
    try:
        with deadline(opt.case_timeout):
            gc.collect()
            torch.npu.empty_cache()
            free, total = torch.npu.mem_get_info()
            record.update(hbm_free_bytes=free, hbm_total_bytes=total,
                          hbm_runtime_reserve_bytes=ALIGNMENT_RESERVE)
            budget = free + (case['bytes_by_tensor']['q'] if q_storage is not None else 0)
            if case['tensor_bytes'] + ALIGNMENT_RESERVE > budget:
                record.update(status='hbm_budget_exceeded',
                              detail='input and output tensor bytes plus runtime reserve exceed free HBM')
                return record, q_storage
            stage = 'input_generation'
            start = time.perf_counter()
            q_storage, args = model_inputs(b, s1, s2, opt.device, q_storage)
            runner, launch_chunks = prepare_candidate_runner(candidate, args, b, s1)
            synchronize(opt.device)
            record['query_launch_chunks'] = launch_chunks
            record['timed_contiguous_result'] = bool(opt.timed_join or launch_chunks == 1)
            record['input_seconds'] = time.perf_counter() - start
        stage = 'cold_launch'
        begin = time.perf_counter()
        with deadline(opt.compile_timeout):
            result = runner(join=opt.timed_join)
            synchronize(opt.device)
            del result
        record['cold_launch_seconds'] = time.perf_counter() - begin
        stage = 'warmup_and_timing'
        with deadline(opt.case_timeout):
            for _ in range(opt.warmup):
                result = runner(join=opt.timed_join)
                synchronize(opt.device)
                del result
            device_samples, wall_samples = [], []
            for idx in range(opt.trials):
                ev0 = torch.npu.Event(enable_timing=True)
                ev1 = torch.npu.Event(enable_timing=True)
                start_ns = time.perf_counter_ns()
                ev0.record()
                result = runner(join=opt.timed_join)
                ev1.record()
                synchronize(opt.device)
                stop_ns = time.perf_counter_ns()
                device_samples.append(float(ev0.elapsed_time(ev1)))
                wall_samples.append((stop_ns - start_ns) / 1e6)
                if idx + 1 < opt.trials:
                    del result
            if not all(s > 0 for s in device_samples + wall_samples):
                raise ValueError('received a nonpositive duration')
            record.update(stream_event=timings(device_samples), synchronized_wall=timings(wall_samples),
                          nominal_tflops_event=case['nominal_flops'] / statistics.mean(device_samples) / 1e9)
            rows = sample_rows(case)
            stage = 'sample_selection'
            del result
            result = runner(join=True)
            synchronize(opt.device)
            actual = small_output(result, rows)
            del result
        stage = 'sample_accuracy'
        with deadline(opt.case_timeout):
            details = {}
            expected = inputs_for_reference(args, rows, opt.reference, details)
            if details:
                record['ascendc_inputs'] = details
            synchronize(opt.device)
            metrics = summarize(actual, expected, TOLERANCE)
            record.update(sample_rows=rows, accuracy=metrics,
                          status='measured' if metrics['passed'] else 'accuracy_failed')
        return record, q_storage
    except Exception as exc:
        message = str(exc)
        status = ('hbm_allocation_failed' if 'out of memory' in message.lower() else
                  'case_timeout' if isinstance(exc, TimeoutError) else 'execution_failed')
        record.update(status=status, stage=stage, detail=f'{type(exc).__name__}: {message}',
                      traceback=traceback.format_exc())
        return record, None


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='npu:0')
    p.add_argument('--reference', choices=('ascendc', 'fp32'), default='ascendc')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workload', type=Path, default=Path(__file__).resolve().parent / 'workloads' / 'model.jsonl')
    p.add_argument('--s1', type=int, nargs='+')
    p.add_argument('--case', nargs='+')
    p.add_argument('--shard', default='1/1')
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--trials', type=int, default=3)
    p.add_argument('--case-timeout', type=float, default=60)
    p.add_argument('--compile-timeout', type=float, default=600)
    p.add_argument('--timed-join', action='store_true', help='Include concatenation when the baseline must split Q')
    opt = p.parse_args()
    if opt.trials < 1 or opt.warmup < 0:
        p.error('expected a positive trial count and nonnegative warmup count')
    i, n = (int(part) for part in opt.shard.split('/'))
    if not 1 <= i <= n:
        p.error('--shard must be i/n with 1 <= i <= n')
    opt.output.mkdir(parents=True, exist_ok=True)
    target = opt.output / 'cases.jsonl'
    if target.exists():
        raise FileExistsError(target)
    workload_path = opt.workload.resolve()
    plan = load_jsonl(workload_path)
    if opt.s1:
        plan = [row for row in plan if row['S1'] in opt.s1]
    if opt.case:
        plan = [row for row in plan if row['uuid'] in opt.case]
        if len(plan) != len(set(opt.case)):
            p.error('some --case values were not found')
    plan = [row for index, row in enumerate(plan) if index % n == i - 1]
    configure_device(opt.device)
    candidate = load_candidate()
    ref = ascendc_reference if opt.reference == 'ascendc' else reference
    base_module = importlib.import_module(os.environ.get('QSFA_BASE_MODULE', 'mixed_quant_sparse_flash_mla_prefill'))
    environment = dict(candidate_sha256=digest(candidate.__file__), dependency_sha256=digest(base_module.__file__),
                       candidate_module=candidate.__name__, base_module=base_module.__name__,
                       workload_sha256=digest(workload_path), reference=opt.reference,
                       ref_sha256=digest(ref.__file__),
                       device=opt.device, physical_device=os.environ.get('ASCEND_RT_VISIBLE_DEVICES'),
                       device_name=torch.npu.get_device_name(), torch=torch.__version__,
                       torch_npu=importlib.metadata.version('torch-npu'),
                       catlass=importlib.metadata.version('ascend-catlass-dsl'),
                       cann_path=os.environ.get('ASCEND_HOME_PATH'),
                       task_queue_enable=os.environ.get('TASK_QUEUE_ENABLE'),
                       max_safe_q_rows=getattr(candidate, '_MODE2_SINGLE_LAUNCH_ROWS', MAX_QUERY_ROWS), timed_join=opt.timed_join,
                       warmup=opt.warmup, trials=opt.trials, page_limit=contract_check(candidate))
    if opt.reference == 'ascendc':
        environment['reference_runtime'] = ascendc_reference.provenance()
    (opt.output / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n')
    print('ENV', json.dumps(environment), flush=True)
    current, q_storage = None, None
    with target.open('x', encoding='utf-8') as handle:
        for case in plan:
            group = case['B'], case['S1']
            if group != current:
                q_storage = None
                current = group
            page_limit = environment['page_limit']['max_pages_per_seq']
            if case['pages_per_seq'] > page_limit:
                record = dict(case, status='page_limit', detail=f"requires {case['pages_per_seq']} pages per sequence; candidate supports {page_limit}")
            else:
                print('BEGIN', case['uuid'], flush=True)
                record, q_storage = model_case(candidate, case, opt, q_storage)
            record['physical_device'] = environment['physical_device']
            record['workload_sha256'] = digest(workload_path)
            handle.write(json.dumps(record, allow_nan=False) + '\n')
            handle.flush()
            print('MODEL', record['uuid'], record['status'],
                  round(record.get('stream_event', {}).get('mean_ms', 0), 4),
                  record.get('stage', ''), flush=True)


if __name__ == '__main__':
    main()
