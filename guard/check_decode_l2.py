"""Run the 11 decode guard shapes against the CPU FP64 and selected BF16 reference."""
import argparse
import json
from pathlib import Path

import torch
from accuracy import configure_device
from bf16_reference import pytest_bf16
from common import PERF_SCALE
from measure import row_golden
from model_rows import audit_l2, capture
from pytest_reference import pytest_outputs

CASES = [(1, 1024), (2, 2048), (1, 10240), (2, 102400), (5, 1024), (16, 1024),
         (1, 262144), (8, 524288), (16, 524288), (16, 1048576), (20, 1048576)]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='New JSONL file')
    parser.add_argument('--case', nargs=2, type=int, metavar=('B', 'S2'), action='append')
    args = parser.parse_args()
    cases = [tuple(case) for case in args.case] if args.case else CASES
    if not set(cases) <= set(CASES):
        parser.error('Select an existing guard shape')
    configure_device('npu:0')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    passed = True
    with args.output.open('x', buffering=1) as report:
        for batch, capacity in cases:
            n = batch * 6
            rows = sorted({0, 5, 6 if batch > 1 else 2, n//2 + min(3, n//2-1), n-1})
            if (batch, capacity) == (16, 524288):
                rows = [0, 5, 6, 51, 95]
            spec = dict(B=batch, S1=6, S2=capacity, rows=rows, softmax_scale=PERF_SCALE)
            q, records, output, trace, native = capture(spec)
            high = row_golden(q, records, PERF_SCALE)
            upstream = pytest_outputs(q, records, 20261202, PERF_SCALE)['default']
            low = pytest_bf16(upstream)
            result = dict(**spec, dispatch=trace, low_reference={'mode': 'pytest'}, qsfa=audit_l2(output, high, low), native=audit_l2(native, high, low))
            print(json.dumps(result, allow_nan=False), file=report)
            passed &= result['qsfa']['passed'] and result['native']['passed']
            torch.npu.empty_cache()
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
