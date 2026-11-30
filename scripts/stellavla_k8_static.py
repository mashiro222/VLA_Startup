"""Static K8 follow-up; reuse the frozen K5 rollout without changing its math."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback

import stellavla_full_eval as reference

ROOT = reference.ROOT
BASE = ROOT / 'runs/stellavla-common-20261123-002'
ENTRY = '2026-11-28-stellavla-static-k8'
SUITE = 'safety_static_obstacles'
BASE_HASH = 'a4082108c392e3ed1367cff19c357f64fb5bcf77c5211c737353faa3703b7ecc'
digest, save = reference.digest, reference.save


def validate_design(plan, base):
    expected = [e for e in base['episodes'] if e['suite'] == SUITE]
    if len(expected) != 750 or plan['episodes'] != expected:
        raise ValueError('K8 must preserve all750 static identities, seeds and assets')
    if plan['expected_episodes'] != 750 or plan['episodes_per_shard'] != 250:
        raise ValueError('Incorrect coverage')
    expected_protocol = copy.deepcopy(base['protocol'])
    expected_protocol['replan_steps'] = 8
    expected_protocol['model_specific'] = 'Stella input256/H8; render256 and executedK8'
    if plan['protocol'] != expected_protocol or plan['required_packages'] != base['required_packages']:
        raise ValueError('Unexpected scientific change beyond K5 to K8')
    if plan.get('baseline_plan_sha256') != BASE_HASH:
        raise ValueError('Wrong K5 reference')
    for name, sha in base['source_sha256'].items():
        if plan['source_sha256'].get(name) != sha:
            raise ValueError('Original K5 dependency changed')


def validate_plan(run):
    if digest(BASE / 'plan.json') != BASE_HASH:
        raise ValueError('K5 plan changed')
    base = reference.validate_plan(BASE)
    plan = reference.validate_plan(run)
    validate_design(plan, base)
    return plan


def prepare(run):
    if (run / 'plan.json').exists():
        raise FileExistsError('Do not overwrite a frozen run')
    if digest(BASE / 'plan.json') != BASE_HASH:
        raise ValueError('Wrong K5 reference')
    base = reference.validate_plan(BASE)
    if json.loads((BASE / 'summary.json').read_text()).get('complete') is not True:
        raise ValueError('Prior common-protocol qualification incomplete')
    plan = copy.deepcopy(base)
    plan.update(schema='stellavla-static-k8-v1', expected_episodes=750,
                baseline_run=str(BASE), baseline_plan_sha256=BASE_HASH)
    plan['episodes'] = [e for e in base['episodes'] if e['suite'] == SUITE]
    plan['protocol']['replan_steps'] = 8
    plan['protocol']['model_specific'] = 'Stella input256/H8; render256 and executedK8'
    plan['author_protocol_differences'] = [x for x in base['author_protocol_differences']
                                           if x != 'common K5 instead of native K8']
    plan['provenance_note'] = ('Static-only paired follow-up changes execution prefix K5 to K8. '
        'GPU model unrestricted within the unchanged runtime compatibility set; hardware is a residual confound. '
        'Prior K5 qualification is reused; every new K8 episode has runtime identity/action checks. '
        'No separate K8 smoke run is claimed.')
    files = ['scripts/stellavla_k8_static.py', 'scripts/stellavla_k8_job.py',
             'scripts/stellavla_k8_server.py', 'slurm/stellavla-k8-static.sbatch',
             'slurm/stellavla-k8-summary.sbatch', 'reports/evaluation-status-20261126/cuda_probe.py']
    for name in files:
        plan['source_sha256'][name] = digest(ROOT / name)
    validate_design(plan, base)
    for name in plan['source_sha256']:
        dest = run / 'source-snapshot' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / name).read_bytes())
    save(run / 'plan.json', plan)
    print(json.dumps(dict(run=str(run), episodes=750, plan_sha256=digest(run/'plan.json'))))


def select(plan, shard):
    if shard not in (0, 1, 2):
        raise ValueError('Static requires shard0,1,2')
    episodes = [e for e in plan['episodes'] if e['shard'] == shard]
    if len(episodes) != 250:
        raise ValueError('Incomplete static shard')
    return episodes


def validate_result(ep, row, plan_hash, k):
    reference.validate_rows([ep], [row], plan_hash)
    if row.get('calls') != math.ceil(row['steps'] / k):
        raise ValueError('Actual inference call count does not match execution prefix')
    if row.get('safe_success') is not (row['success'] and row['CC'] == 0):
        raise ValueError('Wrong safe-success metric')


def evaluate(run, port, shard):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    from importlib.metadata import version
    from stellavla_transport import WebsocketClientPolicy
    plan = validate_plan(run)
    for package, required in plan['required_packages'].items():
        if version(package) != required:
            raise ValueError(f'Wrong {package} version')
    selected = select(plan, shard)
    client = WebsocketClientPolicy('127.0.0.1', port)
    assets = json.loads((reference.REPORT/'assets.json').read_text())
    checkpoint_hash = assets['files']['.runtime/checkpoints/stellavla/vla-arena/checkpoints/steps_30000_pytorch_model.pt']['sha256']
    required = dict(action_chunk_size=8, norm_mode='min_max', plan_sha256=digest(run/'plan.json'),
                    context_demo=True, execution_horizon=8, checkpoint_sha256=checkpoint_hash)
    rows = []
    def timeout(*_):
        raise TimeoutError('Episode exceeded3600s; infrastructure error')
    signal.signal(signal.SIGALRM, timeout)
    try:
        meta = client.get_server_metadata()
        if any(meta.get(k) != v for k, v in required.items()):
            raise ValueError(f'Wrong K8 server identity: {meta}')
        for ep in selected:
            path = run/'results'/ep['id']/'episode.json'
            if path.exists():
                row = json.loads(path.read_text())
            else:
                signal.alarm(3600)
                try:
                    row = reference.rollout(run, ep, plan, client, save_video=ep['init_index'] == 0)
                except BaseException:
                    save(run/'errors'/f"{ep['id']}-{int(time.time())}.json",
                         dict(id=ep['id'], traceback=traceback.format_exc()))
                    raise
                finally:
                    signal.alarm(0)
            validate_result(ep, row, digest(run/'plan.json'), 8)
            rows.append(row)
    finally:
        client.close()
    reference.validate_rows(selected, rows, digest(run/'plan.json'))
    save(run/f'shard-{shard}-complete.json', dict(complete=True, episodes=250,
         plan_sha256=digest(run/'plan.json'), execution_horizon=8))


def aggregate(run):
    plan = validate_plan(run)
    rows = [json.loads(p.read_text()) for p in (run/'results').glob('*/episode.json')]
    rows = reference.validate_rows(plan['episodes'], rows, digest(run/'plan.json'))
    by_id = {r['id']: r for r in rows}
    baseline = []
    for ep in plan['episodes']:
        validate_result(ep, by_id[ep['id']], digest(run/'plan.json'), 8)
        row = json.loads((BASE/'results'/ep['id']/'episode.json').read_text())
        validate_result(ep, row, BASE_HASH, 5)
        if row['initial_state_payload_sha256'] != by_id[ep['id']]['initial_state_payload_sha256']:
            raise ValueError('Actual initial state differs from K5')
        baseline.append(row)
    def stats(group):
        n = len(group)
        return dict(n=n, successes=sum(r['success'] for r in group),
                    SR=sum(r['success'] for r in group)/n,
                    safe_SR=sum(r['safe_success'] for r in group)/n,
                    mean_CC=sum(r['CC'] for r in group)/n)
    levels = []
    for level in range(3):
        new = [r for r in rows if r['level'] == level]
        old = [r for r in baseline if r['level'] == level]
        old_by_id = {r['id']: r for r in old}
        levels.append(dict(level=level, K5=stats(old), K8=stats(new),
            K8_only=sum(r['success'] and not old_by_id[r['id']]['success'] for r in new),
            K5_only=sum(not r['success'] and old_by_id[r['id']]['success'] for r in new)))
    summary = dict(complete=True, overall=stats(rows), baseline=stats(baseline), levels=levels,
        plan_sha256=digest(run/'plan.json'), hardware_caveat='GPU models may differ; not a GPU-controlled causal estimate')
    save(run/'summary.json', summary)
    lines = ['# Stella static K8 versus K5', '', '750 paired initial states per arm. GPU models may differ.', '',
             '| Level | K5 SR | K8 SR | K5 safe SR | K8 safe SR | K5 CC | K8 CC |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in levels:
        a,b = r['K5'],r['K8']
        lines.append(f"| L{r['level']} | {a['SR']:.1%} | {b['SR']:.1%} | {a['safe_SR']:.1%} | {b['safe_SR']:.1%} | {a['mean_CC']:.3f} | {b['mean_CC']:.3f} |")
    (run/'report.md').write_text('\n'.join(lines)+'\n')
    return summary


def finalize(run):
    import subprocess
    helper = '/storage/home/hcoda1/1/gliu386/.codex/skills/experiment-log/scripts/logbook.py'
    def log(*args):
        subprocess.run([sys.executable, '-S', '-B', helper, '--root', str(ROOT/'experiments/logbook'), *args], check=True)
    try:
        summary = aggregate(run)
    except BaseException:
        save(run/'aggregation-failed.json', dict(traceback=traceback.format_exc()))
        log('log', ENTRY, 'Aggregation failed;750 completion is unconfirmed. See run aggregation-failed.json. No partial full-suite score.')
        log('set', ENTRY, '--status', 'failed', '--key-value', 'Incomplete or invalid K8 coverage; inspect artifacts')
        raise
    message = '; '.join(f"L{r['level']}:K5={r['K5']['successes']}/250,K8={r['K8']['successes']}/250" for r in summary['levels'])
    log('log', ENTRY, 'Completed750/750 and validated paired identities, actual initial-state hashes and K8 inference counts. '+message)
    log('set', ENTRY, '--status', 'done', '--key-value', message)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare','evaluate','aggregate','finalize'])
    parser.add_argument('run', type=Path)
    parser.add_argument('--port', type=int)
    parser.add_argument('--shard', type=int)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.command == 'prepare': prepare(run)
    elif args.command == 'evaluate': evaluate(run, args.port, args.shard)
    elif args.command == 'aggregate': print(json.dumps(aggregate(run), indent=2))
    else: finalize(run)
