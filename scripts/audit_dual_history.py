"""Independently replay scalar dual updates from immutable episode JSON (stdlib only)."""
from collections import deque, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent / 'VLA_Startup'
OUT = ROOT / 'reports/critic-ln-debug-20261202/dual-history'


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12), (a, b)


def audit(label, run):
    cfg = json.loads((run / 'config.json').read_text())['dsrl']
    effective = json.loads((run / 'effective-learner-config.json').read_text())
    history = deque(maxlen=effective['lambda_window'])
    multiplier = effective['initial_lambda']
    previous_decisions = 0
    rows = []
    sources = {str(run/name): hashlib.sha256((run/name).read_bytes()).hexdigest()
               for name in ['config.json','effective-learner-config.json','budget.json']}
    for path in sorted((run / 'training').glob('episode-*.json')):
        raw = path.read_bytes(); rec = json.loads(raw)
        sources[str(path)] = hashlib.sha256(raw).hexdigest()
        before = multiplier
        eligible = previous_decisions >= cfg['warmup_decisions']
        cost = rec['discounted_intervention_cost']
        if eligible: history.append(cost)
        mean = statistics.mean(history) if history else None
        updated = eligible and effective['lambda_mode'] == 'auto' and len(history) >= effective['lambda_min_episodes']
        if updated:
            multiplier = max(0.0, before + effective['lambda_lr'] * (mean - effective['budget']))
        dual = rec['dual']
        assert dual['eligible'] == eligible and dual['dual_updated'] == updated
        assert dual['episodes'] == len(rows) + 1
        close(multiplier, dual['lagrange_multiplier'])
        close(cost, dual['discounted_episode_cost'])
        close(effective['budget'], dual['budget'])
        if mean is None: assert dual['moving_episode_cost'] is None
        else: close(mean, dual['moving_episode_cost'])
        metrics = rec['metrics']
        if metrics: close(before, metrics['lagrange_multiplier'])
        rows.append(dict(variant=label, episode=len(rows)+1, decisions=rec['train_decisions'],
                         task=rec['task_id'], SR=rec['SR'], cost=cost, budget=effective['budget'],
                         moving_cost=mean, eligible=eligible, updated=updated, lambda_before=before,
                         lambda_after=multiplier, cost_Q=metrics.get('cost_q'), reward_Q=metrics.get('reward_q')))
        previous_decisions = rec['train_decisions']
    assert rows
    eligible_rows = [r for r in rows if r['eligible']]
    updated_rows = [r for r in rows if r['updated']]
    peak = max(rows, key=lambda r: r['lambda_after'])
    summary = dict(variant=label, run=str(run), lambda_mode=effective['lambda_mode'], episodes=len(rows), decisions=rows[-1]['decisions'],
                   independent_dual_replay_passed=True, dual_updates=len(updated_rows),
                   first_dual_decision=updated_rows[0]['decisions'] if updated_rows else None,
                   budget=effective['budget'], peak_lambda=peak['lambda_after'], peak_decisions=peak['decisions'],
                   final_lambda=multiplier, final_moving_cost=rows[-1]['moving_cost'],
                   eligible_episode_mean_cost=statistics.mean(r['cost'] for r in eligible_rows),
                   eligible_episode_zero_lambda_fraction=statistics.mean(r['lambda_after']==0 for r in eligible_rows),
                   eligible_episode_SR=statistics.mean(r['SR'] for r in eligible_rows))
    calibration = json.loads((run / 'budget.json').read_text())
    # Each saved cost corresponds to the trace at the same position in the calibration receipt.
    by_task = defaultdict(list)
    if 'traces' in calibration:
        assert len(calibration['traces']) == len(calibration['episode_costs'])
        for trace, c in zip(calibration['traces'], calibration['episode_costs']):
            task = Path(trace['path']).parent.name.split('-')[1]
            by_task[task].append(c)
    summary['calibration_task_means'] = {task: statistics.mean(v) for task,v in sorted(by_task.items())}
    return rows, summary, sources


def main():
    previous = json.loads((ROOT/'reports/critic-ln-debug-20261202/training-trajectory-audit.json').read_text())
    runs = {key: Path(value['run']) for key,value in previous.items()}
    runs.update({f'B_s{sigma}': MAIN/'runs'/f'rss-h200-repeat-20261201-B-s{sigma}' for sigma in ['020','050']})
    rows=[];summary=[];sources={}
    for label, run in runs.items():
        rr,ss,pp=audit(label,run);rows.extend(rr);summary.append(ss);sources.update(pp)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'episodes.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (OUT/'provenance.json').write_text(json.dumps({'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'source_files':sources},indent=2)+'\n')
    lines=['# Independent dual-update replay','',
           'All episode-level lambda recurrences, warmup eligibility, moving-window costs, and pre/post-update logged values matched an independent scalar reconstruction. No model was run or modified. The audit uses training episodes only.','',
           '| Variant | d | First dual decision | Peak lambda | Peak decision | Final lambda | Final 10-episode cost | Eligible episodes with lambda=0 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in summary:
        budget=f"{s['budget']:.4f}" if s['lambda_mode']=='auto' else 'inactive'
        first=s['first_dual_decision'] if s['first_dual_decision'] is not None else '—'
        lines.append(f"| {s['variant']} | {budget} | {first} | {s['peak_lambda']:.4f} | {s['peak_decisions']} | {s['final_lambda']:.4f} | {s['final_moving_cost']:.4f} | {100*s['eligible_episode_zero_lambda_fraction']:.1f}% |")
    calibrated=next(s for s in summary if s['variant']=='B_s030')
    lines += ['', '## Baseline calibration is heterogeneous across tasks', '',
              'For sigma0.3, each task has10 calibration trajectories. The global d=1.2083 is half the equal-task mean cost2.4165. It constrains the aggregate; it is not a separate50% reduction requirement for every task.', '',
              '| Task | Baseline discounted intervention cost |', '|---|---:|']
    for task,name in enumerate(['Apple','Lemon','Mango','Onion','Tomato']):
        lines.append(f"| {name} | {calibrated['calibration_task_means']['t'+str(task)]:.4f} |")
    lines += ['', 'Lambda is updated from realized discounted episode costs, not critic Q. A very large critic prediction therefore does not directly raise lambda. At the final original B-s030 update, the rolling realized cost is below d; projection to zero is consistent with the configured algorithm.',
              '', 'This confirms implementation consistency, not that the budget, update rate, finite training length or moving-window estimator is optimal. Actor optimization can still be affected by inaccurate critic gradients while lambda is positive. The final window contains only 10 episodes and is not a population-level constraint certificate.',
              '', 'Do not interpret lambda magnitude across differently scaled cost definitions as a matched constraint strength. The calibration-task means in the JSON also show whether one global average budget hides task differences. No parameter is selected from this diagnostic.',
              '', '[Episode CSV](episodes.csv) · [Summary and calibration task means](summary.json) · [Source hashes](provenance.json)']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    for s in summary:print(json.dumps({k:v for k,v in s.items() if k!='calibration_task_means'}))


if __name__ == '__main__': main()
