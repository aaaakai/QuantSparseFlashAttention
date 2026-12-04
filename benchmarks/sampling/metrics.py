"""Join paired model calls with msprof task_time and PipeUtilization counters."""
import csv
import json
import math
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median, quantiles

from cases import historical, near

PEAK_FLOPS = 432e12
NEAR = near()
IMPLS = ('qsfa', 'ascendc')
DENSE, DECODE, MODEL = historical()


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def jsonl(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def shape(row):
    return tuple(row[k] for k in ('B', 'S1', 'S2'))


def main_tasks(tasks, counters, interval, impl, card):
    first, last = interval
    stream = tasks[first]['stream_id']
    assert card == tasks[first]['Device_id'] == tasks[last]['Device_id']
    assert stream == tasks[last]['stream_id']
    window = [r for r in tasks[first+1:last] if r['Device_id'] == card and r['stream_id'] == stream]
    mains = [r for r in window if r['kernel_type'] == 'MIX_AIC']
    assert mains and (impl != 'ascendc' or len(mains) == 1)
    stop = Decimal(tasks[last]['task_start(us)'])
    previous = Decimal(tasks[first]['task_stop(us)'])
    names, durations, weighted_mac = [], [], 0.0
    for task in mains:
        name = task['kernel_name']
        native = name.startswith('KvQuantSparseFlashAttentionV2_')
        assert native == (impl == 'ascendc'), (impl, name)
        assert native or name == 'sparse_flash_mla_quant_mode2_kernel' or name.endswith('_attention_kernel'), name
        start, end = Decimal(task['task_start(us)']), Decimal(task['task_stop(us)'])
        assert previous <= start <= end <= stop
        previous = end
        duration = float(task['task_time(us)'])
        assert duration > 0
        op = 'KvQuantSparseFlashAttentionV2' if native else name
        matches = [r for r in counters[card, stream, task['task_id']] if r['Op Name'] == op
                   and abs(Decimal(r['Task Start Time(us)']) - start) < 1
                   and abs(float(r['Task Duration(us)']) - duration) < 0.2]
        assert len(matches) == 1, (name, stream, task['task_id'], len(matches))
        mac = float(matches[0]['aic_mac_ratio'])
        assert 0 <= mac <= 1
        names.append(name)
        durations.append(duration)
        weighted_mac += duration * mac
    # Accumulate in task order for the same result on the server and newer Python runtimes.
    main_us = 0.0
    for duration in durations:
        main_us += duration
    return dict(main_us=main_us, mac_ratio=weighted_mac/main_us, kernels=tuple(names))


def read_run(path, planned):
    env = json.loads((path/'environment.json').read_text())
    assert env['peak_tflops'] == 432 and env['reference']['op'] == 'aclnnKvQuantSparseFlashAttentionV2'
    assert env['ascendc_sink'] == 'explicit_fp32_zeros_64'
    card = str(env['physical_device'])
    checks = jsonl(path/'checks.jsonl')
    calls = jsonl(path/'calls.jsonl')
    tasks = csv_rows(path/'task_time.csv')
    counters = defaultdict(list)
    for counter in csv_rows(path/'op_summary.csv'):
        counters[counter['Device_id'],counter['Stream ID'],counter['Task ID']].append(counter)
    marks = [i for i,t in enumerate(tasks) if t['kernel_type']=='EVENT RECORD']
    assert env['warmup'] >= 1 and env['trials'] >= 2 and env['cases'] == len(planned)
    trials = range(-env['warmup'],env['trials'])
    assert len(marks)==2*len(calls)==4*len(planned)*len(trials)
    assert list(map(shape,checks)) == planned
    assert all(c['accuracy']['passed'] and c['accuracy']['output_finite'] for c in checks)
    samples = defaultdict(dict)
    for c,first,last in zip(calls, marks[::2], marks[1::2], strict=True):
        impl, trial = c['implementation'], c['trial']
        assert impl in IMPLS and trial in trials
        rec = main_tasks(tasks, counters, (first,last), impl, card)
        event = c['event_ms']
        assert event > 0 and math.isfinite(event)
        series = samples[shape(c), impl]
        assert trial not in series
        series[trial] = dict(**rec, event_ms=event)
    assert set(samples) == {(s,impl) for s in planned for impl in IMPLS}
    result = []
    for check in checks:
        case = b,s1,s2 = shape(check)
        pairs = b*sum(min(2048, max(0,s2-s1+i)) for i in range(1,s1+1))
        row = dict(phase='decode' if s1==6 else 'prefill',B=b,S1=s1,S2=s2,
                   s2_sweep=int(case in DENSE or case in DECODE),model_grid=int(case in MODEL),near_1m=int(case in NEAR),
                   physical_card=int(card),shard=path.name,checked_rows=len(check['rows']),hot_samples=env['trials'],
                   valid_pairs=pairs,useful_flops=pairs*2*64*(576+512))
        for impl in IMPLS:
            series = samples[case,impl]
            assert set(series) == set(trials)
            hot = [series[t] for t in range(env['trials'])]
            assert len({r['kernels'] for r in hot}) == 1
            names = hot[0]['kernels']
            times = [r['main_us'] for r in hot]
            mid = median(times)
            q1,_,q3 = quantiles(times,n=4,method='inclusive')
            stats = dict(main_median_us=mid, main_mfu_pct=100*row['useful_flops']/(mid*1e-6*PEAK_FLOPS),
                         main_launches=len(names), main_kernel='|'.join(dict.fromkeys(names)),
                         main_iqr_pct=100*(q3-q1)/mid, main_mac_ratio=median(x['mac_ratio'] for x in hot),
                         event_median_ms=median(x['event_ms'] for x in hot))
            row.update({f'{impl}_{k}':v for k,v in stats.items()})
        row['main_speedup'] = row['ascendc_main_median_us']/row['qsfa_main_median_us']
        result.append(row)
    return result
