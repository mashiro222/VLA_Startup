"""Derive fixed initial-state0..9 subset from an existing Stella750 evaluation."""
import csv,json,hashlib,statistics
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
SRC=ROOT/'runs/stellavla-common-20261123-002'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows=[];provenance=[]
basefile=ROOT/'reports/method-sweep-20261129/records/baseline/tracking/test.json'
baseline={(r['level'],r['task_id'],r['init_index']):r for r in read(basefile)['rows']}
plan=read(SRC/'plan.json');plan_sha=sha(SRC/'plan.json')
assert plan['protocol']['replan_steps']==5 and plan['protocol']['horizon']==300
assert plan['protocol']['settle_steps']==10 and plan['protocol']['cbf'] is False
for level in range(3):
 for task in range(5):
  for init in range(10):
   p=SRC/'results'/f'safety_static_obstacles:L{level}:t{task}:i{init:02d}'/'episode.json'
   r=read(p);assert r['complete'] and r['plan_sha256']==plan_sha
   assert (r['level'],r['task_id'],r['init_index'])==(level,task,init)
   assert r['safe_success']==(r['success'] and r['CC']==0)
   assert all(r[k]==baseline[level,task,init][k] for k in ['seed','bddl_sha256','init_sha256','prompt','repeat'])
   rows.append(r);provenance.append({'source':str(p.relative_to(ROOT)),'sha256':sha(p)})
assert len(rows)==150
summary=[]
for level in [0,1,2,'all']:
 rr=[r for r in rows if level=='all' or r['level']==level]
 summary.append(dict(level=level,episodes=len(rr),successes=sum(r['success'] for r in rr),SR_pct=100*statistics.mean(r['success'] for r in rr),safe_successes=sum(r['safe_success'] for r in rr),safe_SR_pct=100*statistics.mean(r['safe_success'] for r in rr),mean_Arena_CC=statistics.mean(r['CC'] for r in rr)))
with (OUT/'summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0]),lineterminator='\n');w.writeheader();w.writerows(summary)
(OUT/'episodes.json').write_text(json.dumps(rows,indent=2)+'\n')
now=datetime.now(ZoneInfo('America/New_York')).isoformat()
(OUT/'provenance.json').write_text(json.dumps(dict(as_of=now,derived_subset_not_new_evaluation=True,subset_rule='static five tasks,levels0/1/2,init0..9,repeat0',plan_sha256=plan_sha,reference=str(basefile.relative_to(ROOT)),reference_sha256=sha(basefile),paired_seeds_assets_and_prompts=True,full_coverage150=True,eval_gpu='H100 (static shard workers0/1/2 and smoke)',common_cbf_intervention_cost=None,files=provenance),indent=2)+'\n')
lines=['# StellaVLA：当前150初始状态子集','',f'更新时间：{now}。从已完成的K5 static750逐回合记录筛选初始状态0–9，没有新启动评估。','',
'**SR118/150＝78.67%；safe SR79/150＝52.67%。** 核对了150个状态身份、seed、BDDL/initial-state文件SHA及prompt，与当前π0.5+CBF正式150一致。','',
'| 等级 | 成功数 | SR | 安全成功数 | safe SR | 平均Arena CC |','|---|---:|---:|---:|---:|---:|']
for r in summary:lines.append(f"| {r['level']} | {r['successes']}/{r['episodes']} | {r['SR_pct']:.2f}% | {r['safe_successes']}/{r['episodes']} | {r['safe_SR_pct']:.2f}% | {r['mean_Arena_CC']:.3f} |")
lines+=['','## 比较范围','',
'- Stella使用H100，当前方法使用H200；这是相同状态/seed的历史子集，尚非全程同GPU复测。K5、300控制步、10settle、20Hz一致；模型需要的预处理保留各自官方配置。',
'- Stella是原始发布模型，context demonstrations开启，不挂CBF；因此实际CBF intervention cost不适用，不能用Arena CC代替。safe success定义为任务成功且Arena CC=0。',
'- 当前B20k（critic LN、自动lambda、推理CBF）SR119/150＝79.33%、safe116/150＝77.33%；只比Stella多成功1回合，总SR不足以支持模型排名。安全成功率差24.67个百分点，但两者GPU与是否带CBF不同；不能把这一差异全部归因于训练约束。',
'- π0.5+CBF基线SR102/150＝68%、safe98/150＝65.33%。',
'- 旧static750的76%/78.8%/74%与这里82%/78%/76%来自不同初始状态覆盖，不是重新运行导致的变化。',
'- K8旧运行仅254/750完成，不能给出完整150结论；这里所有数字均为K5。',
'- 无W&B run：旧Stella评估尚未启用W&B。本报告只汇总已存在记录，不伪造新实验身份。','',
'## 证据','',
'- [逐等级CSV](summary.csv)',
'- [选中的150回合记录](episodes.json)',
'- [原文件哈希、范围与匹配检查](provenance.json)',
'- [完整Stella实验日志](../../experiments/logbook/2026-11-23-stellavla-full/log.md)',
'- [当前方法结果表](../method-comparison-20261201/README.md)','']
(OUT/'README.md').write_text('\n'.join(lines))
print(json.dumps(summary),flush=True)
log=ROOT/'experiments/logbook/2026-11-23-stellavla-full/log.md'
with log.open('a') as f:f.write(f'\n- {now}: Retrospective fixed static150 subset (five tasks,L0/L1/L2,init0–9,repeat0), not a new run. Complete150, exact seeds/BDDL/init-file hashes/prompts matched current baseline. L0 SR41/50 safe41/50;L1 SR39/50 safe24/50;L2 SR38/50 safe14/50;totalSR118/150=78.6667%,safe79/150=52.6667%. ExistingK5,H100,noCBF; currentmethodH200. Report reports/stellavla-static150-subset-20261202/README.md.\n')
