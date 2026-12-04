"""Plot model and variable-length attention main-kernel MFU on the same scale."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SERIES = [('QSFA', 'qsfa', 'o', '#007582'), ('CANN AscendC', 'ascendc', 's', '#a54524')]


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def plot(rows, phase, output, variable=()):
    model = [r for r in rows if r['phase'] == phase]
    irregular = sorted((r for r in variable if r['phase'] == phase),
                       key=lambda r: tuple(int(r[k]) for k in ('S1', 'S2', 'B')))
    spans = sorted({int(r['S1']) for r in model})
    fig = plt.figure(figsize=(15 if irregular else 10, max(4.7, 2.65 * len(spans) + 1.4)))
    grid = fig.add_gridspec(len(spans), 2 if irregular else 1,
                            width_ratios=[1.65, 1] if irregular else [1],
                            hspace=.75, wspace=.43, left=.06, right=.98, top=.87, bottom=.13)
    for i, span in enumerate(spans):
        ax = fig.add_subplot(grid[i, 0])
        data = sorted((r for r in model if int(r['S1']) == span), key=lambda r: (int(r['S2']), int(r['B'])))
        for label, impl, mark, color in SERIES:
            ax.scatter(range(len(data)), [float(r[impl + '_main_mfu_pct']) for r in data],
                       label=label, marker=mark, color=color, s=24, zorder=3)
        ax.set_xticks(range(len(data)), [r['B'] for r in data], fontsize=8)
        for length in sorted({int(r['S2']) for r in data}):
            pos = [j for j, r in enumerate(data) if int(r['S2']) == length]
            ax.text((pos[0] + pos[-1]) / 2, 1.03, f'S2={length:,}', transform=ax.get_xaxis_transform(), ha='center', fontsize=8)
            if pos[0]:
                ax.axvline(pos[0] - .5, color='#bdc9ca', lw=.7)
        ax.grid(axis='y', alpha=.23)
        ax.set(ylim=(0, 100), xlim=(-.8, len(data)-.2), ylabel='Main MFU (%)', xlabel=f'Batch size   ·   S1={span:,}')
    if irregular:
        ax = fig.add_subplot(grid[:, 1])
        for i, r in enumerate(irregular):
            a, b = (float(r[k + '_main_mfu_pct']) for k in ('qsfa', 'ascendc'))
            ax.plot([a, b], [i, i], color='#b7c3c4', lw=1.4, zorder=1)
        for _, impl, mark, color in SERIES:
            ax.scatter([float(r[impl + '_main_mfu_pct']) for r in irregular], range(len(irregular)),
                       marker=mark, color=color, s=25, zorder=2)
        labels = [f"{int(r['B']):2d}  {int(r['S1']):5,d}  {int(r['S2']):9,d}" for r in irregular]
        ax.set_yticks(range(len(irregular)), labels, fontfamily='monospace', fontsize=8)
        ax.set(xlim=(0, 100), ylim=(len(irregular)-.4, -.6), xlabel='Main MFU (%)')
        ax.set_title('Variable lengths   ·   B / S1 / S2', loc='left', fontsize=10, pad=12)
        ax.grid(axis='x', alpha=.23)
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc='upper right', bbox_to_anchor=(.985,.998), ncol=2, frameon=False)
    fig.suptitle(f'{phase.capitalize()}   |   Ascend 950DT', x=.06, y=.985, ha='left', fontsize=16, fontweight='semibold')
    fig.savefig(output / (phase + '-mfu.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--variable', type=Path, help='Additional variable-length measurements')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = read_rows(args.data)
    variable = read_rows(args.variable) if args.variable else ()
    for phase in ('prefill', 'decode'):
        plot(model, phase, args.output, variable)
