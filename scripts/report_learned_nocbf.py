"""Export completed, paired H200 no-CBF ablation results using stdlib only."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/overnight-20261202/learned-no-cbf-comparison'
LIVE = ROOT / 'runs/rss-learned-no-cbf-20261202-B-s030'
RUNS = {
    'raw': ROOT / 'reports/h200-completion-20261201/records/raw150',
    'base_cbf': ROOT / 'reports/method-sweep-20261129/records/baseline',
    'learned_cbf': ROOT / 'reports/h200-repeat-20261201/records/B-s030',
    'learned_nocbf': OUT / 'snapshot',
}
LABELS = {'raw':'Original pi0.5, no CBF','base_cbf':'Original pi0.5 + CBF',
          'learned_cbf':'B sigma=0.3, automatic lambda + CBF',
          'learned_nocbf':'Same trained B, no inference CBF'}
KEY = lambda x: (x['level'],x['task_id'],x['init_index'],x['repeat'])


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    final = RUNS['learned_nocbf']
    if not (final/'tracking/test.json').exists():
        assert read(LIVE/'finished-evaluate.json')['exit_code']==0
        assert read(LIVE/'execution-audit.json')['passed']
        # Capture only small, non-secret artifacts. Large traces stay on storage.
        files=['config.json','manifest.json','runtime-evaluate.json','finished-evaluate.json',
               'execution-audit.json','comparison.json','tracking/metadata.json','tracking/test.json']
        for rel in files:
            destination=final/rel;destination.parent.mkdir(parents=True,exist_ok=True)
            payload=(LIVE/rel).read_bytes()
            if destination.exists():assert destination.read_bytes()==payload
            else:destination.write_bytes(payload)
    assert read(final/'finished-evaluate.json')['exit_code']==0
    audit=read(final/'execution-audit.json')
    assert audit['passed'] and audit['episodes']==150 and audit['raw_commands_equal_executed']
    expected={(level,task,init,0) for level in range(3) for task in range(5) for init in range(10)}
    data={};config={};provenance={};summaries=[];task_rows=[]
    for name,run in RUNS.items():
        source=run/'tracking/test.json';rows=read(source)['rows'];cfg=read(run/'config.json')
        assert len(rows)==150 and {KEY(r) for r in rows}==expected
        assert all(r['gpu_name']=='NVIDIA H200' for r in rows)
        assert all(r['common_sigma_action']==0.5 for r in rows)
        assert cfg['evaluation']['replan_steps']==5 and cfg['dsrl']['gamma_c']==0.999
        applied=name in ('base_cbf','learned_cbf')
        assert all(r['applied_cbf'] is applied for r in rows)
        if not applied:assert all(r['common_discounted_intervention_cost']==0 for r in rows)
        data[name]={KEY(r):r for r in rows};config[name]=cfg
        provenance[name]=dict(run=str(run),test_sha256=sha(source),config_sha256=sha(run/'config.json'),
            jobs=sorted({str(r['job_id']) for r in rows}),
            wandb_id=read(run/'tracking/metadata.json')['id'])
        for level in [0,1,2,'all']:
            part=[r for r in rows if level=='all' or r['level']==level]
            summaries.append(dict(method=name,label=LABELS[name],level=level,episodes=len(part),
                successes=sum(r['SR'] for r in part),SR_pct=100*mean(r['SR'] for r in part),
                safe_successes=sum(r['safe_SR'] for r in part),safe_SR_pct=100*mean(r['safe_SR'] for r in part),
                collision_episodes=sum(bool(r['collision_episode']) for r in part),
                collision_episode_pct=100*mean(bool(r['collision_episode']) for r in part),
                mean_collision_cost=mean(r['CC'] for r in part),
                applied_CBF=applied,common_intervention_cost=mean(r['common_discounted_intervention_cost'] for r in part),
                mean_steps=mean(r['steps'] for r in part)))
        for level in range(3):
            for task in range(5):
                part=[r for r in rows if r['level']==level and r['task_id']==task]
                task_rows.append(dict(method=name,level=level,task_id=task,task_name=part[0]['name'],
                    episodes=len(part),successes=sum(r['SR'] for r in part),safe_successes=sum(r['safe_SR'] for r in part),
                    mean_collision_cost=mean(r['CC'] for r in part)))
    ref=data['learned_cbf'];identity=('seed','bddl_sha256','init_sha256')
    for name,rows in data.items():
        assert all(tuple(rows[k][f] for f in identity)==tuple(ref[k][f] for f in identity) for k in expected)
        for field in ('checkpoint','norm_stats','policy_config'):
            assert config[name][field]==config['learned_cbf'][field],(name,field)
        for field in ('horizon','num_steps','settle_steps','render_size','policy_size','hz','replan_steps'):
            assert config[name]['evaluation'][field]==config['learned_cbf']['evaluation'][field],(name,field)
    assert all(data['learned_nocbf'][k]['policy_identity']==ref[k]['policy_identity'] for k in expected)
    assert all(data['learned_nocbf'][k]['steps']==ref[k]['steps'] and data['learned_nocbf'][k]['SR']==ref[k]['SR']
               for k in expected if k[0]==0)
    pairs=[]
    for reference in ('raw','learned_cbf','base_cbf'):
        for level in [0,1,2,'all']:
            keys=sorted(k for k in expected if level=='all' or k[0]==level)
            for metric in ('SR','safe_SR'):
                a=[data[reference][k][metric] for k in keys];b=[data['learned_nocbf'][k][metric] for k in keys]
                pairs.append(dict(reference=reference,method='learned_nocbf',level=level,metric=metric,episodes=len(keys),
                    both_success=sum(x and y for x,y in zip(a,b)),
                    reference_only=sum(x and not y for x,y in zip(a,b)),
                    learned_nocbf_only=sum(y and not x for x,y in zip(a,b)),
                    both_failure=sum(not x and not y for x,y in zip(a,b)),delta_pp=100*(mean(b)-mean(a))))
    OUT.mkdir(parents=True,exist_ok=True)
    for filename,rows in [('by-level.csv',summaries),('by-task.csv',task_rows),('paired-counts.csv',pairs)]:
        with (OUT/filename).open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    (OUT/'provenance.json').write_text(json.dumps(dict(sources=provenance,exact150grid=True,
        paired_states_assets_seeds=True,same_trained_checkpoint=True,execution_audit=audit),indent=2)+'\n')
    (OUT/'results.json').write_text(json.dumps(dict(by_level=summaries,paired_counts=pairs,by_task=task_rows),indent=2)+'\n')
    lines=['# Same trained B checkpoint with inference CBF removed','',
        'All runs use H200 and the same 150 static-obstacle episodes (5 tasks × 3 levels × initial states 0–9, one seeded repeat).',
        'B uses the original no-LayerNorm, sigma=0.3, automatic-lambda checkpoint selected on development states at milestone 5000 (5012 actual decisions). No retraining or reselection was performed.','',
        '| Method | L0 SR | L1 SR | L2 SR | Overall SR | Safe SR | Collision episodes |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name in RUNS:
        rows={r['level']:r for r in summaries if r['method']==name};allrow=rows['all']
        lines.append('| '+LABELS[name]+' | '+' | '.join(f"{rows[l]['SR_pct']:.0f}%" for l in range(3))+
            f" | {allrow['SR_pct']:.2f}% | {allrow['safe_SR_pct']:.2f}% | {allrow['collision_episodes']}/150 |")
    lines += ['', '## Paired descriptive outcomes','',
        '| Reference | Both succeed | Only reference succeeds | Only learned no-CBF succeeds | Both fail | SR difference |',
        '|---|---:|---:|---:|---:|---:|']
    for row in pairs:
        if row['level']=='all' and row['metric']=='SR':
            lines.append(f"| {LABELS[row['reference']]} | {row['both_success']} | {row['reference_only']} | {row['learned_nocbf_only']} | {row['both_failure']} | {row['delta_pp']:+.2f} pp |")
    lines += ['', 'L0 outcomes and step counts agree exactly for the same learned policy with and without CBF. Removing CBF therefore changes the intended obstacle-intervention treatment while preserving this control.','',
        'Applied intervention cost is zero by construction when CBF is disabled; it is not evidence of safer proposals. Collision and safe-success measurements remain meaningful. Shadow QP traces are stored but are not applied to execution.','',
        'These are single-training-seed pilot results on the registered evaluation population. Paired counts are descriptive; they do not establish training-seed robustness.','',
        '- [By-level metrics, including intervention cost and steps](by-level.csv)',
        '- [Per-task outcomes](by-task.csv)', '- [Paired success and safe-success counts](paired-counts.csv)',
        '- [Provenance and execution checks](provenance.json)']
    (OUT/'README.md').write_text('\n'.join(lines)+'\n')
    print(OUT)


if __name__=='__main__':main()
