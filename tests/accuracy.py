"""Compare QSFA with AscendC V2 or with the frozen FP32 diagnostic."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import time
import traceback

import torch

import ascendc_reference
import reference
from common import ROOT, digest, load_candidate, load_jsonl, make_accuracy, run_candidate


@contextmanager
def deadline(seconds):
    def expired(signum, frame):
        raise TimeoutError(f'case exceeded {seconds} seconds')

    previous_handler = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def configure_device(device):
    torch.set_num_threads(1)
    if device.startswith('npu'):
        import torch_npu  # Registers the NPU extension.

        torch.npu.set_device(device)
        torch.npu.matmul.allow_hf32 = False
        if hasattr(torch.npu, 'conv'):
            torch.npu.conv.allow_hf32 = False
    torch.set_float32_matmul_precision('highest')


def synchronize(device):
    if device.startswith('npu'):
        torch.npu.synchronize()


def analytic_assert(actual, device):
    # Logits are all 0. Values 1 and 4 with a sink average to 5/3. A repeated
    # value 4 has a distinct softmax slot, so the second row averages to 8/3.
    y, lse = actual
    target = torch.tensor([5 / 3, 8 / 3], dtype=torch.bfloat16).reshape(2, 1, 1)
    assert torch.equal(y.cpu(), target.expand_as(y)), 'analytic BF16 oracle mismatch'
    torch.testing.assert_close(lse.cpu(), torch.full((1, 2, 64), 3.0).log(), atol=1e-6, rtol=0)
    # Check all 254 numerical codes independently via Torch's built-in CPU FP8.
    bytes_ = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    torch.testing.assert_close(reference.fp8_values(torch.device(device)).cpu(),
                               bytes_.view(torch.float8_e4m3fn).float(), atol=0, rtol=0, equal_nan=True)


def summarize(candidate, expected, tolerance):
    y, lse = [tensor.cpu() for tensor in candidate]
    gold, gold_lse = [tensor.cpu() for tensor in expected]
    if y.shape != gold.shape or y.dtype != gold.dtype or lse.shape != gold_lse.shape or lse.dtype != gold_lse.dtype:
        raise AssertionError(f'output shape/dtype differs: {y.shape}/{y.dtype}, {lse.shape}/{lse.dtype}')
    y, gold = y.float(), gold.float()
    y_finite = bool(torch.isfinite(y).all() and torch.isfinite(gold).all())
    diff = (y - gold).abs()
    limit = tolerance['max_atol'] + tolerance['max_rtol'] * gold.abs()
    match = float((diff <= limit).float().mean()) if diff.numel() else 1.0
    max_abs = float(diff.max()) if diff.numel() and y_finite else 0.0 if not diff.numel() else None
    row_rel = (float((torch.linalg.vector_norm(diff.flatten(1), dim=-1) /
                    torch.linalg.vector_norm(gold.flatten(1), dim=-1).clamp(min=1e-5)).max())
               if diff.numel() and y_finite else 0.0 if not diff.numel() else None)
    empty = (gold == 0).flatten(1).all(dim=1)
    zeros = bool((y[empty] == 0).all())
    negative_inf_match = bool(torch.equal(lse.isneginf(), gold_lse.isneginf()))
    finite_lse = gold_lse.isfinite()
    lse_values_finite = bool(lse[finite_lse].isfinite().all() and
                             (gold_lse.isfinite() | gold_lse.isneginf()).all())
    lse_delta = (lse[finite_lse] - gold_lse[finite_lse]).abs()
    lse_max = float(lse_delta.max()) if lse_delta.numel() and lse_values_finite else None
    lse_ok = bool((lse_delta <= (0.015 + 0.002 * gold_lse[finite_lse].abs())).all())
    passed = (y_finite and zeros and match >= tolerance['required_matched_ratio'] and
              max_abs <= tolerance['max_error_cap'] and row_rel <= 0.012 and
              negative_inf_match and lse_values_finite and lse_ok)
    return dict(passed=passed, rows_compared=y.shape[0], compared_elements=y.numel(),
                output_finite=y_finite, output_match_ratio=match, output_max_abs=max_abs,
                output_max_row_rel_l2=row_rel, zero_rows=int(empty.sum()), zero_rows_exact=zeros,
                lse_max_abs=lse_max, lse_negative_inf_mask_matches=negative_inf_match,
                lse_negative_inf_mismatched_elements=int((lse.isneginf() != gold_lse.isneginf()).sum()))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='npu:0')
    parser.add_argument('--case-timeout', type=float, default=60)
    parser.add_argument('--compile-timeout', type=float, default=600)
    parser.add_argument('--case', action='append')
    parser.add_argument('--shard', default='1/1')
    parser.add_argument('--reference', choices=('ascendc', 'fp32'), default='ascendc')
    parser.add_argument('--reference-only', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    opt = parser.parse_args()
    configure_device(opt.device)
    candidate = None if opt.reference_only else load_candidate()
    data_dir = ROOT / 'data'
    reference_dir = ROOT.parent / 'reference'
    all_cases = load_jsonl(data_dir / 'workload.jsonl')
    definition = json.loads((data_dir / 'definition.json').read_text(encoding='utf-8'))
    if definition['reference'] != (reference_dir / 'reference.py').read_bytes().decode('utf-8'):
        raise ValueError('definition reference source mismatch')
    sampled = json.loads((data_dir / 'accuracy_sample_rows.json').read_text(encoding='utf-8'))
    shard, nshard = (int(val) for val in opt.shard.split('/'))
    if not 1 <= shard <= nshard:
        raise ValueError('invalid shard')
    all_cases = all_cases[shard - 1::nshard] if opt.case is None else [
        w for w in all_cases if w['uuid'] in opt.case]
    if not all_cases:
        raise ValueError('no accuracy workloads selected')
    opt.output.parent.mkdir(parents=True, exist_ok=True)
    sources = [reference_dir / 'reference.py', *(data_dir / n for n in ('definition.json', 'workload.jsonl', 'accuracy_sample_rows.json'))]
    if opt.reference == 'ascendc':
        sources.extend(reference_dir / n for n in ('ascendc_reference.py', 'ascendc_reference.cpp'))
    result = dict(device=opt.device, reference=opt.reference, reference_only=opt.reference_only,
                  shard=opt.shard, sha256={f.name: digest(f) for f in sources}, cases=[])
    if opt.reference == 'ascendc':
        result['reference_runtime'] = ascendc_reference.provenance()
    def save():
        opt.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')

    for work in all_cases:
        uuid = work['uuid']
        print('BEGIN', uuid, flush=True)
        args = None
        actual = None
        row = {'uuid': uuid, 'T': work['inputs']['q']['shape'][0]}
        try:
            if list(work['inputs']) != list(definition['inputs']):
                raise ValueError(f'{uuid}: definition input ordering mismatch')
            rows = sampled.get(uuid)
            row['sample_rows'] = rows
            with deadline(opt.case_timeout):
                args = make_accuracy(work, opt.device)
                if opt.reference == 'ascendc':
                    details = {}
                    expected = ascendc_reference.run(args, rows=rows, details=details)
                    row['ascendc_inputs'] = details
                else:
                    expected = reference.run(*args) if rows is None else reference.run_rows(args, rows)
                synchronize(opt.device)
                if uuid == 'analytic-sink-duplicate':
                    analytic_assert(expected, opt.device)
            if candidate is None:
                passed = bool(expected[0].isfinite().all()) and bool(
                    (expected[1].isfinite() | expected[1].isneginf()).all())
                row.update(reference_finite=passed, status='passed' if passed else 'failed')
            else:
                start = time.monotonic()
                with deadline(opt.compile_timeout):
                    # First invocation of each specialization may JIT. Compare a second clean invocation.
                    warm = run_candidate(candidate, args)
                    synchronize(opt.device)
                    del warm
                row['warmup_s'] = time.monotonic() - start
                with deadline(opt.case_timeout):
                    actual = run_candidate(candidate, args)
                    synchronize(opt.device)
                    if rows is not None:
                        out, lse = actual
                        actual = out[rows], lse[:, rows] if lse.numel() else lse
                    metrics = summarize(actual, expected, work['tolerance'])
                    row.update(metrics, status='passed' if metrics['passed'] else 'failed')
        except ascendc_reference.UnsupportedInput as exc:
            row.update(status='skipped', reason=str(exc))
        except Exception as exc:
            row.update(status='failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        result['cases'].append(row)
        save()
        print('ACCURACY', json.dumps(row, allow_nan=False), flush=True)
        del args, actual
    result['passed'] = sum(row['status'] == 'passed' for row in result['cases'])
    result['skipped'] = sum(row['status'] == 'skipped' for row in result['cases'])
    result['failed'] = sum(row['status'] == 'failed' for row in result['cases'])
    result['total'] = len(all_cases)
    result['status'] = 'failed' if result['failed'] else 'passed' if result['passed'] else 'skipped'
    save()
    if result['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
