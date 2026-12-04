"""Measure the exact shapes in an accuracy manifest using device-side msprof tasks."""
import argparse
import json
from pathlib import Path

from sweep import measure, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--trials', type=int, default=7)
    parser.add_argument('--page-order', choices=('sequential', 'shuffled'), default='sequential')
    args = parser.parse_args()
    cases = json.loads(args.manifest.read_text())
    # Accept the engineering guard manifest or an explicit JSON list of [B, S1, S2].
    if cases and isinstance(cases[0], list):
        shapes = [tuple(c) for c in cases]
    else:
        shapes = [tuple(c['strategy']['case_spec'][k] for k in ('B', 'S1', 'S2')) for c in cases]
    if (not shapes or any(len(s) != 3 or any(type(n) is not int or n < 1 for n in s) for s in shapes)
            or len(set(shapes)) != len(shapes) or args.trials < 2):
        parser.error('expected unique model shapes and at least two timed calls')
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = measure(args.output / 'msprof', shapes, args.trials, page_order=args.page_order)
    write_csv(args.output / 'measurements.csv', [rows[shape] for shape in shapes])


if __name__ == '__main__':
    main()
