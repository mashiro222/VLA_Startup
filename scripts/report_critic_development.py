"""Export complete, identity-checked development grids; never choose parameters."""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


def export(runs,out):
    sources,rows={},[]
    def read(path):
        raw=path.read_bytes();sources[str(path)]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
    for variant,run in runs:
        cfg=read(run/'config.json');dsrl=cfg['dsrl']
        assert dsrl['dev_init_indices']==list(range(40,50)) and dsrl['evaluation_repeats']==[0]
        selected=read(run/'selection.json')['selected']['milestone'] if (run/'selection.json').exists() else None
        for phase in sorted(run.glob('dev-*')):
            path=phase/'summary.json'
            if not path.exists():continue
            summary=read(path)
            if not summary.get('complete'):continue
            milestone=int(phase.name.split('-')[-1])
            receipt=read(run/'checkpoints'/f'decisions-{milestone:05d}.json')
            episodes=[read(p) for p in sorted(phase.glob('*/episode.json'))]
            expected={(level,task,init,0) for level in [0,1] for task in range(5) for init in range(40,50)}
            keys=[tuple(int(e[k]) for k in ['level','task_id','init_index','repeat']) for e in episodes]
            assert len(keys)==100 and len(set(keys))==100 and set(keys)==expected
            assert all(e['policy_identity']=='noise:'+receipt['sha256'] and 'H200' in e['gpu_name'] for e in episodes)
            assert all(e['common_sigma_action']==.5 for e in episodes)
            assert abs(statistics.mean(e['SR'] for e in episodes)-summary['SR'])<1e-10
            for level in ['all','0','1']:
                subset=[e for e in episodes if level=='all' or str(e['level'])==level]
                rows.append(dict(variant=variant,milestone=milestone,actual_decisions=receipt['actual_decisions'],
                    selected=milestone==selected if selected is not None else '',level=level,episodes=len(subset),
                    SR_pct=100*statistics.mean(e['SR'] for e in subset),safe_SR_pct=100*statistics.mean(e['safe_SR'] for e in subset),
                    mean_CC=statistics.mean(e['CC'] for e in subset),
                    intervention_cost_common_sigma05=statistics.mean(e['common_discounted_intervention_cost'] for e in subset),
                    intervention_frequency=statistics.mean(e['intervention_frequency'] for e in subset),
                    mean_steps=statistics.mean(e['steps'] for e in subset),policy_sha256=receipt['sha256']))
    out.mkdir(parents=True,exist_ok=True)
    with (out/'development.csv').open('w') as f:
        if rows:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    (out/'provenance.json').write_text(json.dumps(dict(source_sha256=sources,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    lines=['# Complete development grids','',
        'H200; L0/L1 only, five tasks × initial states40–49 × one repeat. These are development results, not the150-episode formal test. '
        'Cost is the discounted sum of mean intervention cost per decision, recomputed at common sigma0.5; it is not the training sigma0.3 cost.', '',
        '| Variant | Milestone (actual decisions) | Level | SR | Safe SR | Mean CC | Intervention cost | Selected |',
        '|---|---:|---|---:|---:|---:|---:|---|']
    for r in rows:
        lines.append(f"| {r['variant']} | {r['milestone']} ({r['actual_decisions']}) | {r['level']} | "
                     f"{r['SR_pct']:.1f}% | {r['safe_SR_pct']:.1f}% | {r['mean_CC']:.3f} | "
                     f"{r['intervention_cost_common_sigma05']:.4f} | {r['selected']} |")
    lines += ['', 'Only complete100-episode grids are included. Selection comes from the run’s predeclared safeSR/SR/CC/intervention rule; '
              'this exporter performs no selection. Single training seed; historical and repaired algorithms differ, so this is not a clean cost-objective ablation. '
              'Matched repaired A and B share architecture, target aggregation, training budget and seed; only their intervention objective differs.']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps([r for r in rows if r['level']=='all']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='append',required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();export([(s.split('=',1)[0],Path(s.split('=',1)[1])) for s in args.run],args.out)
