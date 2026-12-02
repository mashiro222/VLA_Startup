import json,pathlib,hashlib,statistics,time
import numpy as np
root=pathlib.Path('/storage/scratch1/1/gliu386/VLA_Startup_critic_targets')
base=pathlib.Path('/storage/scratch1/1/gliu386/VLA_Startup/reports/method-sweep-20261129/records/baseline/tracking/test.json')
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
key=lambda r:tuple(r[x] for x in ('level','task_id','init_index','repeat'))
pair=lambda rows:{key(r):tuple(r[x] for x in ('seed','bddl_sha256','init_sha256')) for r in rows}
ref=pair(read(base)['rows'])
for name in ['B','B-actorLN','A']:
 p=root/'runs'/('rss-repair20k-20261202-'+name)
 if not (p/'comparison.json').exists():continue
 rows=read(p/'tracking/test.json')['rows'];cfg=read(p/'config.json');manifest=read(p/'manifest.json');selected=read(p/'selection.json')['selected']
 assert len(rows)==150 and pair(rows)==ref and len({key(r) for r in rows})==150
 assert sha(p/'config.json')==manifest['config_sha256']
 assert sha(pathlib.Path(selected['path']))==selected['sha256']
 assert all(r['gpu_name']=='NVIDIA H200' and r['applied_cbf'] and r['policy_identity']=='noise:'+selected['sha256'] and r['common_sigma_action']==.5 and r['config_sha256']==manifest['config_sha256'] for r in rows)
 assert cfg['dsrl']['gamma_c']==.999 and cfg['evaluation']['replan_steps']==5 and cfg['dsrl']['execution_contract']=='clip_xyz_before_cbf_v2'
 assert all(r['common_discounted_intervention_cost']==0 for r in rows if r['level']==0)
 for r in rows:
  folder=p/'test'/f"L{r['level']}-t{r['task_id']}-i{r['init_index']}-r{r['repeat']}"
  ep=read(folder/'episode.json');assert key(ep)==key(r) and ep['SR']==r['SR']
  with np.load(folder/'trace.npz',allow_pickle=False) as tr:assert np.array_equal(tr['actions'],tr['projected_actions'])
 summary=read(p/'comparison.json')['test']
 for k in ['SR','safe_SR','common_discounted_intervention_cost','intervention_frequency','collision_episode','steps']:
  assert abs(statistics.mean(r[k] for r in rows)-summary[k])<1e-9
 audit=dict(passed=True,episodes=150,exact_grid=True,paired_seeds_and_assets=True,config_sha256=manifest['config_sha256'],selected_sha256=selected['sha256'],selected_milestone=selected['milestone'],projected_commands_equal_executed=True,applied_cbf=True,reporting_sigma=.5,time=time.time())
 (p/'execution-audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(name,json.dumps(audit),flush=True)
