#!/usr/bin/env python3
"""Publish compact, derived result tables without changing experiment records."""
import argparse,base64,csv,hashlib,json,netrc,statistics,time,urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser();p.add_argument('run');p.add_argument('--upload',action='store_true');p.add_argument('--verify-only',action='store_true');a=p.parse_args()
if a.upload and a.verify_only:p.error('--upload and --verify-only are mutually exclusive')
run=ROOT/'runs'/a.run
source=run/'tracking/test.json';payload=json.loads(source.read_text());rows=payload['rows']
grid={(int(r['level']),int(r['task_id']),int(r['init_index']),int(r['repeat'])) for r in rows}
expected={(l,t,i,0) for l in range(3) for t in range(5) for i in range(10)}
if len(rows)!=150 or grid!=expected or payload['summary']['complete'] is not True:
    raise ValueError('Only complete registered static150 results can be published')
out=ROOT/'reports/method-sweep-20261129/result-tables'/a.run;out.mkdir(parents=True,exist_ok=True)
columns=['Level','Episodes','Successes','SR_pct','Safe_successes','Safe_SR_pct',
    'Collision_episodes_pct','CBF_intervention_steps_pct','Mean_discounted_intervention_cost','Mean_steps','GPU']
def aggregate(label,subset):
    mean=lambda k:statistics.mean(float(r[k]) for r in subset)
    return [label,len(subset),sum(int(r['success']) for r in subset),100*mean('SR'),
        sum(int(r['safe_SR']) for r in subset),100*mean('safe_SR'),100*mean('collision_episode'),
        100*mean('intervention_frequency'),mean('common_discounted_intervention_cost'),mean('steps'),
        ', '.join(sorted(set(r['gpu_name'] for r in subset)))]
levels=[aggregate('L'+str(l),[r for r in rows if int(r['level'])==l]) for l in range(3)]
levels.append(aggregate('Overall',rows))
tasks=['Apple','Lemon','Mango','Onion','Tomato']
task_columns=['Task','L0_SR_pct','L1_SR_pct','L2_SR_pct','L0_Safe_SR_pct','L1_Safe_SR_pct','L2_Safe_SR_pct','Episodes_per_level']
task_rows=[]
for t,name in enumerate(tasks):
    cells=[[r for r in rows if int(r['level'])==l and int(r['task_id'])==t] for l in range(3)]
    task_rows.append([name,*[100*statistics.mean(r['SR'] for r in c) for c in cells],
        *[100*statistics.mean(r['safe_SR'] for r in c) for c in cells],10])
for name,header,data in [('summary',columns,levels),('tasks',task_columns,task_rows)]:
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(data)
metadata=json.loads((run/'tracking/metadata.json').read_text())
receipt={'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
    'created_unix':time.time(),'rows_verified':150,'summary':dict(zip(columns,levels[-1])),
    'conventions':{'percent_columns':'0..100; raw test/* ratios stay0..1',
    'safe_success':'task success and zero counted collisions',
    'intervention_steps':'mean across episodes of fraction of control steps intervened',
    'cost_sigma_action':0.5,'historical_data_changed':False}}
print(json.dumps({'by_level':levels,'by_task':task_rows},indent=2),flush=True)
receipt['verification_status']='local_tables_complete'
(out/'publication-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
if a.upload:
    import wandb
    rid=metadata['id']
    if not rid:raise ValueError('Missing registered W&B run id')
    with wandb.init(entity='gliu386-georgia-institute-of-technology',project='cbf-dsrl',
        id=rid,resume='must',dir=str(out),settings=wandb.Settings(init_timeout=90)) as wrun:
        wrun.log({'results/summary_table':wandb.Table(columns=columns,data=levels),
            'results/task_table':wandb.Table(columns=task_columns,data=task_rows)})
        wrun.summary.update({'results/SR_pct':levels[-1][3],'results/Safe_SR_pct':levels[-1][5],
            'results/episodes':150,'results/L0_SR_pct':levels[0][3],
            'results/L1_SR_pct':levels[1][3],'results/L2_SR_pct':levels[2][3],
            'results/tables_source_sha256':receipt['source_sha256']})
        for f in out.glob('*.csv'):wrun.save(str(f),base_path=str(out),policy='now')
        receipt['wandb_url']=wrun.url
    receipt['verification_status']='upload_finished_verification_pending'
    (out/'publication-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
if a.upload or a.verify_only:
    rid=metadata['id']
    receipt['wandb_url']='https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/'+rid
    auth=netrc.netrc().authenticators('api.wandb.ai')
    query='query { project(name:"cbf-dsrl", entityName:"gliu386-georgia-institute-of-technology") { run(name:"'+rid+'") { state summaryMetrics } } }'
    for attempt in range(24):
        request=urllib.request.Request('https://api.wandb.ai/graphql',data=json.dumps({'query':query}).encode(),
            headers={'Content-Type':'application/json','Authorization':'Basic '+base64.b64encode((auth[0]+':'+auth[2]).encode()).decode()})
        with urllib.request.urlopen(request,timeout=60) as response:cloud=json.load(response)
        record=cloud['data']['project']['run'];summary=json.loads(record['summaryMetrics'])
        if (all(k in summary for k in ['results/summary_table','results/task_table'])
                and summary.get('results/tables_source_sha256')==receipt['source_sha256']):break
        time.sleep(5)
    required=['results/summary_table','results/task_table']
    if not all(k in summary for k in required) or summary.get('results/tables_source_sha256')!=receipt['source_sha256']:
        receipt['verification_status']='cloud_verification_pending'
        (out/'publication-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
        raise SystemExit('Table upload completed, but cloud summary is not current yet; rerun with --verify-only (do not upload again).')
    assert summary['results/summary_table']['nrows']==4 and summary['results/task_table']['nrows']==5
    assert summary['results/episodes']==150
    assert abs(summary['results/SR_pct']-levels[-1][3])<1e-9
    assert abs(summary['results/Safe_SR_pct']-levels[-1][5])<1e-9
    receipt['verification_status']='verified'
    receipt['uploaded_tables']={k:summary[k] for k in required}
    receipt['verified_cloud_state']=record['state']
    print(json.dumps({'url':receipt['wandb_url'],'tables':receipt['uploaded_tables']}),flush=True)
(out/'publication-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
