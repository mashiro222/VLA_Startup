"""Report only a complete native50 reference, with its actual import/runtime evidence."""
import csv,hashlib,json,math
from pathlib import Path
from datetime import datetime
ROOT=Path(__file__).resolve().parents[2];REPORT=Path(__file__).resolve().parent
RUN=ROOT/'runs/rss-official-default-reference-20261123-001'
m=json.loads((RUN/'manifest.json').read_text());summary=json.loads((RUN/'summary.json').read_text())
finished=json.loads((RUN/'finished.json').read_text());rows=json.loads((RUN/'episodes.json').read_text())
assert finished['exit_code']==0 and summary['coverage']=='complete' and summary['episodes']==50
assert len(rows)==50 and [r['episode'] for r in rows]==list(range(50)) and sum(r['success'] for r in rows)==summary['successes']
assert not (RUN/'infrastructure-error.json').exists()
assert all(r['status']=='complete' and r['task_id']==r['episode']//10 and r['trial']==r['episode']%10 and r['configured_init_index']==0 and 1<=r['steps']<=300 for r in rows)
for name,subset in [('episodes.csv',rows),('failures.csv',[r for r in rows if not r['success']])]:
 with (REPORT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(subset)
def wilson(k,n):
 z=1.959963984540054;p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
 return [c-h,c+h]
def percent(p):return f'{100*p:.1f}%'
def interval(k,n):return '–'.join(percent(p) for p in wilson(k,n))
imports=[json.loads((RUN/f'{role}-import-provenance.json').read_text()) for role in ['server','evaluator']]
modules=[r for data in imports for r in data['modules']]
assert all(r['matches_frozen_source'] for r in modules)
checks=json.loads((RUN/'evaluator-environment-check.json').read_text())
policy=json.loads((RUN/'policy-native-start.json').read_text());assert policy['rng_key_data']==[0,0] and policy['warmup_inferences']==0 and policy['rng_overrides']==0
prior=json.loads((ROOT/'runs/arena-baseline-official-20261119-001/summary.json').read_text())
expanded=json.loads((ROOT/'runs/rss-baseline-l0-fresh250-20261123-001/summary.json').read_text())
now=datetime.now().astimezone().isoformat()
video_paths=sorted(str(p.relative_to(ROOT)) for p in RUN.rglob('*.mp4'))
(REPORT/'videos.json').write_text(json.dumps(video_paths,indent=2)+'\n')
evidence={'time':now,'summary':summary,'wilson95':wilson(summary['successes'],50),'all_imports_match':True,'recorded_modules':len(modules),'evaluator_environment':checks,'policy_start':policy,'manifest_sha256':hashlib.sha256((RUN/'manifest.json').read_bytes()).hexdigest(),'timeout_failures':sum(not r['success'] and r['steps']==300 for r in rows),'infrastructure_errors':0,'videos':video_paths}
(REPORT/'audit-findings.json').write_text(json.dumps(evidence,indent=2)+'\n')
lines=['# Native official-default pi05 L0 reference','',f"Complete at {now}: **{summary['successes']}/50 = {percent(summary['success_rate'])}**, mean collision cost {summary['mean_cost']:g}; descriptive Wilson95% {interval(summary['successes'],50)}.",'','| Task | Successes | SR | Wilson95% | Mean CC |','|---|---:|---:|---|---:|']
for g in summary['by_task']:
 prompt=m['tasks']['L0-t'+str(g['task_id'])]['prompt']
 lines.append(f"| {g['task_id']}: {prompt} | {g['successes']}/10 | {percent(g['success_rate'])} | {interval(g['successes'],10)} | {g['mean_cost']:g} |")
lines+=['','This is the current public default recipe: five tasks in native order, init0 repeated ten times per task, NumPy seed7 once, continuous native JAX key0, K5/H10, ten flow steps, ten settling plus300 control steps. It uses the native policy server/client and unchanged official eval_vla_arena/run_task/run_episode. Only passive official logging records metrics; all50 episodes and five task summaries agree with the native result JSON. No probe or warmup inference was inserted. No90% score threshold was applied.','',f"All{len(modules)} recorded runtime module paths/hashes match frozen sources. Evaluator NumPy1.26.4, Torch2.5.1+cpu, MuJoCo3.5.0 and robosuite1.5.1 remained in the arena environment. Native config import required missing dependencies from the server environment plus isolated torchvision0.20.1+cpu matching arena Torch2.5.1. The official CPU wheel SHA256 is a4153bcc9f6219596c65761aa00588704e91e3db91d911c251e614f6140ed047; no existing environment was modified. The first preflight failure and recovery logs remain preserved. The compatibility pair is documented at https://pytorch.org/get-started/previous-versions/.",'','The evaluator Torch2.5.1+cpu differs from published lock2.7.1; policy server Torch2.7.1 matches. Physics, NumPy and JAX versions match the published lock, which does not prove the historical paper runtime. Evaluator config-resolution JAX was CPU-only and deterministic server flags were set before process startup.','',f"Failure count {50-summary['successes']};300-step timeout failures {evidence['timeout_failures']}; infrastructure errors0. All outcomes and failures are exported in episodes.csv and failures.csv. Native first-success/first-failure videos are indexed in videos.json. Native execution intentionally has no injected action/state recorder, so these50 episodes have native videos/logs rather than the expanded run's action traces.",'','The earlier official-loop A100 reference already measured41/50 (82%; per-task9,7,10,6,9), using custom transport and observation wrappers. This H200 native reference changes both transport/instrumentation and hardware, so differences cannot isolate one cause. The separate full-state run measured '+f"{expanded['overall']['successes']}/250 ({percent(expanded['overall']['success_rate'])})"+' across unique states with per-episode RNG reset; that population differs from these repeated-init0 trials. Neither protocol is an exact reproduction of the self-reported historical90% leaderboard result, whose historical counts/seeds/config are unpublished. The binomial interval is descriptive and does not quantify variation across repeated seeds or prove independent sampling.','', 'All work was local on PACE; no leaderboard submission was made.','']
(REPORT/'report.md').write_text('\n'.join(lines))
log=ROOT/'experiments/logbook/2026-11-23-rss-official-default-reference/log.md'
s=log.read_text().replace('status: running','status: complete').replace('status: preparing','status: complete').replace('key_value: pending',f"key_value: {summary['successes']}/50 ({percent(summary['success_rate'])})")
s=s.replace('Pending. Shared INDEX will be regenerated by parent after milestones to avoid concurrent writes.',f"Complete: {summary['successes']}/50 ({percent(summary['success_rate'])}), mean CC {summary['mean_cost']:g}; detailed report at reports/rss-official-default-reference-20261123/report.md. Parent regenerates shared INDEX.")
s=s.replace('Running: native reference50, job16051488 step39, started18:57:12EST after successful250 cleanup. Shared INDEX is maintained by parent.',f"Complete: {summary['successes']}/50 ({percent(summary['success_rate'])}), mean CC {summary['mean_cost']:g}; detailed report at reports/rss-official-default-reference-20261123/report.md. Shared INDEX is maintained by parent.")
s+='\n- '+now+f": COMPLETE native50 exit0: {summary['successes']}/50={percent(summary['success_rate'])}, per-task "+', '.join(str(g['successes'])+'/10' for g in summary['by_task'])+f"; mean CC{summary['mean_cost']:g}, infrastructure errors0. All recorded imports matched, native RNGkey0/no warmup verified; all50 records agree with native JSON. Complete report/CSVs/videos index written. No historical90% reproduction claim and no external submission.\n"
log.write_text(s)
print(json.dumps(evidence,indent=2))
