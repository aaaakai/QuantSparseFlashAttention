"""Join native ATK and CANNBot L2 results by immutable fixture id and gate both."""
import argparse
import json
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook


def fixture_key(case):
    return int(case['inputs'][0]['range_values'][0])


def native_results(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(book['statistic'].values)
        headers = next(rows)
        records = {}
        for row in rows:
            item = dict(zip(headers, row))
            key = fixture_key(json.loads(item['用例json信息']))
            if key in records:
                raise ValueError(f'duplicate native result for fixture {key}')
            execution = str(item['运行结果']).upper()
            accuracy = str(item['cpu_0_精度通过']).strip().lower()
            if execution != 'SUCCESS' or accuracy not in ('true', 'false'):
                records[key] = 'error'
            else:
                records[key] = 'pass' if accuracy == 'true' else 'fail'
        summary_rows = iter(book['summary'].values)
        columns = next(summary_rows)
        summaries = [dict(zip(columns, row)) for row in summary_rows]
        matches = [row for row in summaries if row['名称'] == 'cpu_0']
        if len(matches) != 1:
            raise ValueError('missing or ambiguous ATK summary row for cpu_0')
        summary = matches[0]
        if (int(summary['总用例数']) != len(records) or
                int(summary['通过用例个数']) != sum(x == 'pass' for x in records.values())):
            raise ValueError('ATK summary and case rows disagree')
        return records, summary
    finally:
        book.close()


def load_report(manifest, audit_path, native_path, cli_status):
    cases = json.loads(manifest.read_text(encoding='utf-8'))
    expected = [fixture_key(c) for c in cases]
    if not cases or len(expected) != len(set(expected)):
        raise ValueError('empty manifest or duplicate fixture id')
    audit = json.loads(audit_path.read_text(encoding='utf-8'))
    l2 = {r['key']:r['status'] for r in audit['cases']}
    if len(l2) != len(audit['cases']) or set(l2) != set(expected) or audit['total'] != len(expected):
        raise ValueError('L2 and manifest fixture ids disagree')
    native, summary = native_results(native_path)
    if set(native) != set(expected):
        raise ValueError('native report and manifest fixture ids disagree')
    by_key = {}
    for key in expected:
        pair = [native[key], l2[key]]
        by_key[key] = 'pass' if pair == ['pass', 'pass'] else 'fail' if 'error' not in pair else 'error'
    counts = dict(Counter(by_key.values()))
    native_pass = str(summary['精度是否达标']).lower() == 'pass'
    passed = cli_status == 0 and counts == {'pass':len(cases)} and native_pass
    out = dict(total=len(cases), counts=counts, native_counts=dict(Counter(native.values())),
               l2_counts=dict(Counter(l2.values())), passed=passed, cli_exit=cli_status,
               native_summary=summary, native_failed_keys=[k for k in expected if native[k]!='pass'],
               l2_failed_keys=[k for k in expected if l2[k]!='pass'],
               different_keys=[k for k in expected if l2[k]!=native[k]],
               failed_keys=[k for k in expected if by_key[k]!='pass'])
    return out, [c for c in cases if by_key[fixture_key(c)]!='pass']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('audit',type=Path)
    parser.add_argument('native',type=Path,help='native Excel report or its parent ATK output directory')
    parser.add_argument('result_directory',type=Path)
    parser.add_argument('--cli-status',type=int,default=0)
    args = parser.parse_args()
    args.result_directory.mkdir(parents=True, exist_ok=True)
    try:
        path = args.native
        if path.is_dir():
            paths = list(path.glob('atk_output/*/report/*_reports_accuracy_*.xlsx'))
            if len(paths) != 1:
                raise ValueError(f'expected one accuracy workbook, found {len(paths)}')
            path = paths[0]
        result, failed = load_report(args.manifest, args.audit, path, args.cli_status)
        (args.result_directory/'failed_cases.json').write_text(json.dumps(failed,ensure_ascii=False)+'\n',encoding='utf-8')
        status = 0 if result['passed'] else 1
    except Exception as exc:
        result = dict(passed=False, cli_exit=args.cli_status, error=f'{type(exc).__name__}: {exc}')
        status = 2
    (args.result_directory/'guard.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(result, ensure_ascii=True))
    return status


if __name__ == '__main__':
    raise SystemExit(main())
