"""Profile QSFA and CANN with identical inputs, then verify each task against op_summary."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

from cases import build, context_cases
from metrics import read_run, shape

HERE = Path(__file__).resolve().parent
SMOKE = [(1, 6, 1024), (1, 8192, 16384), (4, 4096, 8192)]


def measure(directory, cases, trials, page_order='sequential'):
    directory.mkdir(parents=True)
    case_file = directory / 'cases.json'
    case_file.write_text(json.dumps(cases) + '\n')
    profile = directory / 'profile'
    env = dict(os.environ, QSFA_RUN_DIR=str(directory), QSFA_CASE_FILE=str(case_file), QSFA_TRIALS=str(trials),
               QSFA_PROFILE_PAGE_ORDER=page_order)
    with (directory / 'msprof.log').open('w') as log:
        subprocess.run(['msprof', '--application=/bin/bash ./profile.sh', f'--output={profile}',
                        '--task-time=on', '--aic-metrics=PipeUtilization'], env=env, cwd=HERE,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    for kind in ('task_time', 'op_summary'):
        matches = list(profile.rglob(f'{kind}_*.csv'))
        if len(matches) != 1:
            raise ValueError(f'Expected one {kind} CSV in {profile}, found {len(matches)}')
        # Keep one copy of the raw tables in the msprof output directory.
        (directory / f'{kind}.csv').symlink_to(matches[0].relative_to(directory))
    return {shape(row): row for row in read_run(directory, cases)}


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def repeat_cases(measured):
    repeated = {key for key, row in measured.items() if row['qsfa_main_mfu_pct'] >= 90 or
                max(row['qsfa_main_iqr_pct'], row['ascendc_main_iqr_pct']) > 10}
    for phase in ('prefill', 'decode'):
        group = sorted((key for key, row in measured.items() if row['phase'] == phase),
                       key=lambda key: (-measured[key]['qsfa_main_mfu_pct'], key))
        repeated.update(group[:3])
    return sorted(repeated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=('smoke', 'full'))
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    groups = build() if args.group == 'full' else {'smoke': SMOKE}
    original = {case for cases in groups.values() for case in cases}
    context = context_cases()
    if args.group == 'full':
        groups['context-extra'] = sorted(context - original)
    measured = {}
    for name, cases in groups.items():
        print(f'{name}: {len(cases)} shapes', flush=True)
        measured.update(measure(root/'runs'/name, cases, trials=7))
    if args.group == 'full':
        repeated = repeat_cases(measured)
        for start in range(0, len(repeated), 12):
            chunk = repeated[start:start + 12]
            measured.update(measure(root/'repeat'/f'group-{start//12:02d}', chunk, trials=21))
    rows = [dict(row, original_grid=int(key in original), context_grid=int(key in context))
            for key, row in sorted(measured.items(), key=lambda item: (item[0][1] == 6, item[0][1], item[0][0], item[0][2]))]
    write_csv(root/'all-shapes.csv', rows)
    if args.group == 'full':
        write_csv(root/'context-mfu.csv', [r for r in rows if r['context_grid']])
    print(f'{len(rows)} paired shapes saved to {root}', flush=True)


if __name__ == '__main__':
    main()
