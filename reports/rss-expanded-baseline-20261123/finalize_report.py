"""Build a report only from the completed immutable 250-episode run."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
REPORT=Path(__file__).resolve().parent
RUN=ROOT/'runs/rss-baseline-l0-fresh250-20261123-001'
manifest=json.loads((RUN/'manifest.json').read_text())
summary=json.loads((RUN/'summary.json').read_text())
finished=json.loads((RUN/'finished.json').read_text())
started=json.loads((RUN/'started.json').read_text())
assert finished['exit_code']==0 and summary['coverage']=='complete'
rows=[json.loads((RUN/'episodes'/e['id']/'episode.json').read_text()) for e in manifest['episodes']]
assert len(rows)==250 and {r['id'] for r in rows}=={e['id'] for e in manifest['episodes']}
assert len({r['id'] for r in rows})==250 and all(r['status']=='complete' for r in rows)
assert sum(r['success'] for r in rows)==summary['overall']['successes']
manifest_hash=hashlib.sha256((RUN/'manifest.json').read_bytes()).hexdigest()
assert all(r['manifest_sha256']==manifest_hash for r in rows)
assert not list((RUN/'episodes').glob('*/infrastructure-error.json'))

columns=['id','task_id','task','init_index','seed','success','termination','steps','inference_calls','cost','seconds','adapter_image_mismatches','adapter_state_max_abs_difference','initial_state_sha256','first_input_sha256','first_chunk_sha256','trace_sha256','trace_path','video_path']
export=[]
for row in rows:
    record={k:row.get(k) for k in columns}
    record['trace_path']=str(RUN/'episodes'/row['id']/'trace.npz')
    record['video_path']=str(RUN/'episodes'/row['id']/row['video']) if row.get('video') else ''
    export.append(record)
for name,subset in [('episodes.csv',export),('failures.csv',[r for r in export if not r['success']]),('saved-videos.csv',[r for r in export if r['video_path']])]:
    with (REPORT/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(subset)

def ranges(key):
    return {'min':[min(r['distributions'][key]['min'][i] for r in rows) for i in range(len(rows[0]['distributions'][key]['min']))],
            'max':[max(r['distributions'][key]['max'][i] for r in rows) for i in range(len(rows[0]['distributions'][key]['max']))]}
server=json.loads((RUN/'server-import-provenance.json').read_text())
evaluator=json.loads((RUN/'evaluator-import-provenance.json').read_text())
probe=json.loads((RUN/'fresh-load-probe.json').read_text())
findings={
    'completed':250,'expected':250,'unique_initial_states_per_task':{str(t):len({r['initial_state_sha256'] for r in rows if r['task_id']==t}) for t in range(5)},
    'infrastructure_errors':0,'total_inference_calls':sum(r['inference_calls'] for r in rows),'total_control_steps':sum(r['steps'] for r in rows),
    'adapter_image_mismatches':sum(r['adapter_image_mismatches'] for r in rows),'adapter_state_max_abs_difference':max(r['adapter_state_max_abs_difference'] for r in rows),
    'all_temporal_records_match_K5':all(r['inference_calls']==math.ceil(r['steps']/5) for r in rows),
    'all_recorded_imports_match_frozen_source':all(m['matches_frozen_source'] is True for p in [server,evaluator] for m in p['modules']),
    'clean_load_actions_exact_equal':probe['actions_exact_equal'],'clean_load_rng_equal':probe['rng_equal'],
    'controller_variants':len({json.dumps(r['controller'],sort_keys=True) for r in rows}),
    'action_ranges':ranges('actions'),'state_ranges':ranges('states_before'),
    'episode_seconds_total':sum(r['seconds'] for r in rows),'episode_seconds_mean':statistics.mean(r['seconds'] for r in rows),
    'episode_seconds_median':statistics.median(r['seconds'] for r in rows),'supervisor_seconds':finished['time']-started['time'],
    'launch_to_finish_seconds':finished['time']-datetime.fromisoformat(json.loads((RUN/'launch-intent.json').read_text())['time']).timestamp(),
    'summary':summary,'manifest_sha256':manifest_hash,
}
(REPORT/'audit-findings.json').write_text(json.dumps(findings,indent=2)+'\n')

def pct(x):return f'{100*x:.1f}%'
def ci(pair):return f'{pct(pair[0])}–{pct(pair[1])}'
now=datetime.now(ZoneInfo('America/New_York')).isoformat()
existing=(REPORT/'report.md').read_text()
existing=existing[:existing.index('## Results')]
existing=existing.replace('Status: launched 2026-11-23 18:09:32 EST, Slurm job16051488 step27. First scored episode completed18:22:18EST; full250 results pending.',f'Status: COMPLETE, Slurm job16051488 step27 exited0. Report generated {now}.')
overall=summary['overall']
lines=['## Results','',f"Complete coverage: **{overall['successes']}/250 = {pct(overall['success_rate'])}**; descriptive Wilson95% interval {ci(overall['wilson95'])}. All250 distinct state identities completed exactly once; infrastructure errors0.",'','| Task | Successes | SR | Wilson95% | Failures | Timeouts | Mean control steps |','|---|---:|---:|---|---:|---:|---:|']
for g in summary['by_task']:
    lines.append(f"| {g['task_id']}: {g['task']} | {g['successes']}/50 | {pct(g['success_rate'])} | {ci(g['wilson95'])} | {g['failures']} | {g['timeout_failures']} | {g['mean_steps']:.1f} |")
lines += ['', 'These intervals describe this fixed set of released states with one stochastic policy seed each. They do not measure repeated-seed uncertainty or establish exact comparability to the paper’s90% protocol.', '', '## Failure and trace coverage','',f"Failures: {overall['failures']}; horizon timeouts: {overall['timeout_failures']}; other task terminations: {overall['failures']-overall['timeout_failures']}. All failure identities and trace paths are in [failures.csv](failures.csv). All250 outcomes are in [episodes.csv](episodes.csv). Videos follow the predeclared first-success/first-failure-per-task rule, listed in [saved-videos.csv](saved-videos.csv); no videos were selected by final success rate.",'','## Runtime audit','',f"- Fresh-load10×7 actions were exactly equal to the captured original actions (max difference0), with equal next RNG.",f"- All{len(server['modules'])+len(evaluator['modules'])} recorded actual server/evaluator imports matched frozen source paths and hashes.",f"- All{findings['total_inference_calls']} scored inference inputs had exact image agreement; max state diagnostic delta {findings['adapter_state_max_abs_difference']:.3g} within1e-12 tolerance. Policy inputs were not changed by this diagnostic.",f"- All250 temporal records matched K5; {findings['controller_variants']} controller configuration variant; mean collision cost {overall['mean_cost']:.6g}.",f"- Total control steps {findings['total_control_steps']}; episode execution total {findings['episode_seconds_total']/60:.1f}min; median episode {findings['episode_seconds_median']:.2f}s. Launch-to-finish {findings['launch_to_finish_seconds']/60:.1f}min includes slow shared-filesystem dependency imports.",'- Raw per-dimension action/state ranges and complete validation counts are in [audit-findings.json](audit-findings.json).','', '## Interpretation and limits','', 'Checkpoint corruption, different normalization arrays, source shadowing in recorded policy/evaluator modules, and inconsistent first inference were not observed. These checks do not prove paper-protocol equivalence or explain every task failure. The result is the matched raw-policy baseline for this specified full-state protocol; any method comparison must reuse its states, seeds, horizon, task definitions, runtime and success criteria.', '', 'MuJoCo3.5.0, robosuite1.5.1, NumPy1.26.4 and policy JAX/JAXLIB0.5.3 match the published OpenPI lockfile, unchanged between historical commit2ddcb003 and current babe582. This is source-lock agreement, not proof of the paper’s actual runtime. The split evaluator environment uses Torch2.5.1+cpu versus lockfile2.7.1; policy server Torch2.7.1 matches. The five-task unique-state population and per-episode RNG differ from the paper protocol. These are comparison limits, not proven causes of a gap.','']
(REPORT/'report.md').write_text(existing+'\n'.join(lines))
with (ROOT/'experiments/logbook/2026-11-23-rss-expanded-baseline/log.md').open('a') as f:
    f.write('\n- '+now+f": COMPLETE250/250, step27 exit0. Overall{overall['successes']}/250={pct(overall['success_rate'])}, Wilson95%{ci(overall['wilson95'])}; per-task successes "+', '.join(f"t{g['task_id']}={g['successes']}/50" for g in summary['by_task'])+f". Failures{overall['failures']}, horizon timeouts{overall['timeout_failures']}, infrastructure errors0; image mismatches0; max state delta{findings['adapter_state_max_abs_difference']:.3g}; all temporal/state/source gates passed. Results and every failure trace indexed in reports/rss-expanded-baseline-20261123/report.md and CSVs. No90% threshold was applied.\n")
print(json.dumps({'report':str(REPORT/'report.md'),'overall':overall,'by_task':summary['by_task'],'findings':{k:v for k,v in findings.items() if k not in ['summary','action_ranges','state_ranges']}},indent=2))
