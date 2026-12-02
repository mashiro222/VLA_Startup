"""Export existing critic diagnostics without importing ML libraries or changing runs.

This is an evidence exporter, not a scheduler or a checkpoint selection tool.
MC trajectories are correlated samples, not an independent success benchmark.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path


def read(path, sources):
    content = path.read_bytes()
    sources[str(path)] = hashlib.sha256(content).hexdigest()
    return json.loads(content)


def export(runs, destination):
    sources, trajectories, summaries, timeline = {}, [], [], []
    for variant, run in runs:
        config = read(run / 'config.json', sources)
        gamma = config['dsrl']['learner']['gamma_c']
        horizon = config['evaluation']['horizon']
        # Production NoiseEnv groups at most replan_steps control steps per decision.
        chunk = config['evaluation']['replan_steps']
        for path in sorted((run / 'diagnostics').glob('decisions-*.json')):
            diagnostic = read(path, sources)
            timeline.append(dict(variant=variant, decisions=int(path.stem.split('-')[-1]),
                                 **diagnostic))
        for folder in sorted((run / 'diagnostics').glob('*-rollouts')):
            rows = []
            for path in sorted(folder.glob('*.json')):
                record = read(path, sources)
                q, returns, remaining = record['Q'], record['realized_returns'], record['remaining']
                if not q or not (len(q) == len(returns) == len(remaining)):
                    raise ValueError(f'Incomplete trajectory arrays: {path}')
                bounds = []
                for fraction in remaining:
                    controls = round(fraction * horizon)
                    if abs(fraction * horizon - controls) > 1e-3:
                        raise ValueError(f'Remaining horizon is not an integer number of controls: {path}')
                    decisions = math.ceil(controls / chunk)
                    bounds.append(sum(gamma ** i for i in range(decisions)))
                if not all(math.isfinite(x) for x in q + returns):
                    raise ValueError(f'Nonfinite MC data: {path}')
                row = dict(variant=variant, phase=folder.name.removesuffix('-rollouts'),
                           task=record['task'], init_index=record['init_index'],
                           repeat=record['repeat'], seed=record['seed'], decisions=len(q),
                           initial_Q=q[0], observed_cost=returns[0],
                           initial_Q_error=q[0]-returns[0], initial_cost_upper_bound=bounds[0],
                           upper_bound_violations=sum(v > b+1e-3 for v,b in zip(q,bounds)),
                           negative_Q_count=sum(v < -1e-3 for v in q),
                           last_Q=q[-1], last_return=returns[-1],
                           SR=record['episode']['SR'])
                if 'reward_Q' in record:
                    row.update(initial_reward_Q=record['reward_Q'][0],
                               observed_soft_reward_return=record['soft_reward_returns'][0])
                rows.append(row)
                trajectories.append(row)
            if rows:
                count = sum(r['decisions'] for r in rows)
                summary = dict(variant=variant, phase=folder.name.removesuffix('-rollouts'),
                               episodes=len(rows), complete_ten_trajectory_audit=len(rows)==10,
                               initial_Q_mean=statistics.mean(r['initial_Q'] for r in rows),
                               observed_cost_mean=statistics.mean(r['observed_cost'] for r in rows),
                               initial_Q_return_MAE=statistics.mean(abs(r['initial_Q_error']) for r in rows),
                               upper_bound_violation_fraction=sum(r['upper_bound_violations'] for r in rows)/count,
                               negative_Q_fraction=sum(r['negative_Q_count'] for r in rows)/count,
                               last_Q_return_MAE=statistics.mean(abs(r['last_Q']-r['last_return']) for r in rows))
                if all('initial_reward_Q' in r for r in rows):
                    summary.update(initial_reward_Q_mean=statistics.mean(r['initial_reward_Q'] for r in rows),
                                   observed_soft_reward_return_mean=statistics.mean(r['observed_soft_reward_return'] for r in rows),
                                   initial_reward_Q_return_MAE=statistics.mean(abs(r['initial_reward_Q']-r['observed_soft_reward_return']) for r in rows))
                summaries.append(summary)
    destination.mkdir(parents=True, exist_ok=True)
    for filename, rows in [('trajectories.csv',trajectories),('online-diagnostics.csv',timeline)]:
        if rows:
            keys=list(dict.fromkeys(k for row in rows for k in row))
            with (destination/filename).open('w') as stream:
                writer=csv.DictWriter(stream,fieldnames=keys,lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (destination/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    (destination/'provenance.json').write_text(json.dumps(dict(
        exported_utc=datetime.now(timezone.utc).isoformat(), sources=sources,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    lines=['# Online critic diagnostic evidence','',
           'Ten fixed-policy trajectories per phase use five L1 tasks, training initial state10, '
           'and two registered episode seeds that also seed the noise policy. Partial phases are explicitly labelled. '
           'These are noisy calibration checks, not success-rate benchmarks or independent per-decision samples.','',
           '| Variant / phase | Episodes | Initial cost Q | Observed cost return | Initial MAE | Q above finite-horizon bound | Last-action MAE |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for row in summaries:
        lines.append(f"| {row['variant']} / {row['phase']} | {row['episodes']}/10 | "
                     f"{row['initial_Q_mean']:.4f} | {row['observed_cost_mean']:.4f} | "
                     f"{row['initial_Q_return_MAE']:.4f} | {100*row['upper_bound_violation_fraction']:.2f}% | "
                     f"{row['last_Q_return_MAE']:.4f} |")
    lines += ['', 'Cost bound: sum of gamma_c^i over the maximum remaining noise decisions, because each decision cost is in [0,1]. '
              'The violation fraction pools all observed decisions and uses tolerance0.001. '
              'A physically bounded estimate can still be inaccurate. The max-cost ensemble estimate is conservative, so MAE alone does not establish a bug. '
              'Last-action return includes early successful termination, which an imperfect critic need not predict exactly.', '',
              'Soft reward returns, when present in the source, include entropy for future actions only. '
              'The ordinary finite task-reward bound does not apply to the soft reward Q. '
              'Actor-gradient components in online-diagnostics.csv are not critic optimizer gradient norms.', '',
              'Within the LN-control run, phase original audits the historical no-LayerNorm checkpoint; '
              'phase layernorm audits the newly trained actor+critic LayerNorm control. '
              'Timeline rows labelled LN-control refer to its online LayerNorm training, not the historical checkpoint.', '',
              'No policies, seeds, budgets, checkpoints, or selection decisions are modified by this exporter.']
    (destination/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summaries))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',action='append',required=True,help='label=/absolute/run/path')
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    export([(entry.split('=',1)[0],Path(entry.split('=',1)[1])) for entry in args.run],args.out)
