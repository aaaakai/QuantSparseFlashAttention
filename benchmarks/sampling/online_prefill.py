"""Profile and compare the declared 24-shape large-batch Prefill grid on one NPU."""
import argparse
import json
import os
from pathlib import Path
from statistics import median

from metrics import PEAK_FLOPS
from sweep import measure

GRID = [(b, q, k) for b in (8, 12, 16, 20) for q in (4096, 8192)
        for k in (10240, 102400, 1048576)]


def summarize(rows):
    by_shape = {(r['B'], r['S1'], r['S2']): r for r in rows}
    if len(rows) != len(GRID) or set(by_shape) != set(GRID):
        raise ValueError('Expected exactly one completed result for every shape in the 24-case grid')
    if len({r['physical_card'] for r in rows}) != 1:
        raise ValueError('A profile must use a single physical card')
    trials = {r['hot_samples'] for r in rows}
    if len(trials) != 1:
        raise ValueError('A profile must use the same hot sample count for every shape')
    flops = sum(r['useful_flops'] for r in rows)
    main = sum(r['qsfa_main_median_us'] for r in rows)
    event = sum(r['qsfa_event_median_ms'] for r in rows)
    return dict(cases=len(rows), physical_card=rows[0]['physical_card'], hot_samples=trials.pop(),
                total_useful_flops=flops, sum_main_median_us=main, sum_event_median_ms=event,
                aggregate_main_mfu_pct=100*flops/(PEAK_FLOPS*main*1e-6),
                aggregate_event_mfu_pct=100*flops/(PEAK_FLOPS*event*1e-3),
                median_case_mfu_pct=median(r['qsfa_main_mfu_pct'] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--trials', type=int, default=7)
    parser.add_argument('--baseline', type=Path, help='profiles.json from a comparison run on this card')
    args = parser.parse_args()
    if args.trials < 2:
        parser.error('--trials must be at least 2')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = list(measure(out/'msprof', GRID, args.trials).values())
    (out/'profiles.json').write_text(json.dumps(rows, indent=2)+'\n')
    summary = summarize(rows)
    if args.baseline:
        ref = summarize(json.loads(args.baseline.read_text()))
        if ref['physical_card'] != summary['physical_card']:
            raise ValueError('Compare runs on the same physical NPU')
        if ref['hot_samples'] != summary['hot_samples']:
            raise ValueError('Compare runs with the same number of hot samples per shape')
        if ref['total_useful_flops'] != summary['total_useful_flops']:
            raise ValueError('Compare runs with equal valid query–KV work')
        summary['baseline_main_mfu_pct'] = ref['aggregate_main_mfu_pct']
        summary['main_speedup_vs_baseline'] = ref['sum_main_median_us']/summary['sum_main_median_us']
        summary['event_speedup_vs_baseline'] = ref['sum_event_median_ms']/summary['sum_event_median_ms']
    (out/'aggregate.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
