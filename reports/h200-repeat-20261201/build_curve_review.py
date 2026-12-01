"""Export readable results and diagnostic plots from canonical local journals."""
import csv
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/cbf-dsrl-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
NAMES = ['B-s020', 'B-s030', 'B-s050', 'A']
LABELS = {'B-s020': 'B sigma=0.2', 'B-s030': 'B sigma=0.3',
          'B-s050': 'B sigma=0.5', 'A': 'A lambda=0 (cost critic unused)'}
COLORS = {'B-s020': '#D55E00', 'B-s030': '#0072B2', 'B-s050': '#009E73', 'A': '#8B5AA5'}


def read(path):
    return json.loads(path.read_text())


def moving(values, window):
    return [sum(values[max(0, i-window+1):i+1])/min(i+1, window) for i in range(len(values))]


data = {}
for name in NAMES:
    run = ROOT/'runs'/('rss-h200-repeat-20261201-'+name)
    events = [json.loads(x) for x in (run/'tracking/events.jsonl').read_text().splitlines()]
    data[name] = {
        'updates': [e for e in events if 'cost_q' in e.get('metrics', {})],
        'episodes': [e for e in events if 'episode_cost' in e.get('metrics', {})],
        'budget': read(run/'budget.json')['budget'],
        'selection': read(run/'selection.json'),
    }

plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12, 'axes.spines.top': False,
                     'axes.spines.right': False, 'legend.frameon': False})
fig, axs = plt.subplots(2, 3, figsize=(15, 8.6), constrained_layout=True)
for name in NAMES:
    values = data[name]['updates']
    xs = [x['step'] for x in values]
    axs[0, 0].plot(xs, [x['metrics']['cost_q'] for x in values], color=COLORS[name], label=LABELS[name])
    axs[0, 1].plot(xs, [x['metrics']['cost_critic_loss'] for x in values], color=COLORS[name])
bound = sum(.999**i for i in range(60))
axs[0, 0].axhline(bound, color='black', linestyle='--', linewidth=1.2, label='True return upper bound: 58.26')
axs[0, 0].set(title='Cost Q estimates exceed the valid range', yscale='log', ylabel='Mean max-ensemble Qc (log scale)')
axs[0, 0].legend(fontsize=8, loc='upper left')
axs[0, 1].set(title='Cost-critic TD error keeps increasing', yscale='log', ylabel='Training MSE (log scale)')

b = data['B-s030']; eps = b['episodes']
xs = [e['step'] for e in eps]
costs = [e['metrics']['episode_cost'] for e in eps]
axs[0, 2].scatter(xs, costs, color=COLORS['B-s030'], s=9, alpha=.3, label='Actual episode cost')
axs[0, 2].plot(xs, moving(costs, 10), color=COLORS['B-s030'], label='Rolling 10 episodes')
axs[0, 2].axhline(b['budget'], color='black', linestyle='--', label=f"d = {b['budget']:.3f}")
axs[0, 2].axvspan(0, 1000, color='gray', alpha=.1)
axs[0, 2].set(title='B sigma=0.3: measured costs', ylabel='Discounted episode cost (own sigma)')
axs[0, 2].legend(fontsize=8)

axs[1, 0].plot(xs, [e['metrics']['lambda'] for e in eps], color=COLORS['B-s030'])
axs[1, 0].axvspan(0, 1000, color='gray', alpha=.1)
axs[1, 0].set(title='B sigma=0.3: dual multiplier', ylabel='Lambda')

for name in ['B-s030', 'A']:
    es = data[name]['episodes']
    axs[1, 1].plot([e['step'] for e in es], [100*x for x in moving([e['metrics']['episode_success'] for e in es], 20)],
                   color=COLORS[name], label=LABELS[name])
axs[1, 1].axvspan(0, 1000, color='gray', alpha=.1)
axs[1, 1].set(title='Online training success remains variable', ylabel='Rolling 20-episode SR (%)', ylim=(0, 100))
axs[1, 1].legend(fontsize=8)

for name in NAMES:
    cs = data[name]['selection']['candidates']
    axs[1, 2].plot([c['milestone'] for c in cs], [100*c['summary']['SR'] for c in cs],
                   marker='o', color=COLORS[name], label=LABELS[name])
axs[1, 2].set(title='Two development checkpoints: no plateau test', ylabel='L0/L1 dev SR (%)', ylim=(0, 100), xticks=[2500, 5000])
for ax in axs.flat:
    ax.set_xlabel('Noise-policy decisions')
    ax.grid(alpha=.18)
fig.suptitle('H200 pilot: task performance improves, but value learning is unstable', fontsize=16)
fig.savefig(OUT/'training-curves.png', dpi=170)
fig.savefig(OUT/'training-curves.pdf')
plt.close(fig)

point_rows = []
for name in NAMES:
    for e in data[name]['updates']:
        point_rows.append({'variant': name, 'decisions': e['step'], **e['metrics']})
columns = ['variant', 'decisions'] + sorted(set().union(*(r.keys() for r in point_rows)) - {'variant', 'decisions'})
with (OUT/'training-curve-points.csv').open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader(); writer.writerows(point_rows)

old = ROOT/'reports/method-sweep-20261129/records'
sources = [('pi0.5 + CBF', old/'baseline/tracking/test.json'),
           ('pi0.5, no CBF (cross-platform reference)', old/'raw150/tracking/test.json')]
sources += [(LABELS[n], OUT/'records'/n/'tracking/test.json') for n in NAMES]
tasks = ['Apple', 'Lemon', 'Mango', 'Onion', 'Tomato']
markdown = ['# Current completed results by task', '',
            'Each task-level cell has 10 episodes, initial-state IDs0–9. SR and safe SR are percentages.',
            'Raw pi0.5 was evaluated on UCR RTX6000Ada; all other rows here use H200. The raw/CBF contrast is not hardware-controlled.',
            'Original UCR A/fixed-lambda results remain in [the original sweep](../method-sweep-20261129/RESULTS.md).', '']
table_rows = []
for label, path in sources:
    rows = read(path)['rows']
    gpu = ', '.join(sorted({r['gpu_name'] for r in rows}))
    markdown += [f'## {label}', '', gpu, '', '| Task | L0 SR | L0 safe SR | L1 SR | L1 safe SR | L2 SR | L2 safe SR |',
                 '|---|---:|---:|---:|---:|---:|---:|']
    for task_id, task in enumerate(tasks):
        values = []
        for level in range(3):
            subset = [r for r in rows if r['task_id'] == task_id and r['level'] == level]
            assert len(subset) == 10
            successes = sum(r['SR'] for r in subset)
            safe = sum(r['safe_SR'] for r in subset)
            values += [100*successes/10, 100*safe/10]
            table_rows.append(dict(method=label, gpu=gpu, task=task, level=level, episodes=10,
                                   successes=successes, safe_successes=safe, SR_pct=100*successes/10,
                                   safe_SR_pct=100*safe/10))
        markdown.append('| '+task+' | '+' | '.join(f'{v:.0f}%' for v in values)+' |')
    markdown.append('')
(OUT/'TABLES.md').write_text('\n'.join(markdown).rstrip()+'\n')
with (OUT/'task-results.csv').open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(table_rows[0])); writer.writeheader(); writer.writerows(table_rows)
print('Generated training-curves.png/pdf, training-curve-points.csv, TABLES.md and task-results.csv', flush=True)
