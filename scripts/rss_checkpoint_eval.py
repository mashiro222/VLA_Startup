"""Evaluation only: a frozen noise checkpoint and two paired pi05 controls."""
import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cbf_static.common import digest, episode_seed, save
from cbf_dsrl.runner import ep_spec, require_record, runtime_env, source_manifest

ARMS = ('base_raw', 'base_cbf', 'learned_cbf')
ORIGIN = ROOT / 'runs/rss-dsrl-smoke-20261123-004'
PLAN = ROOT / 'config/plans/rss-static-routine150-evaluation.json'
ENTRY = '2026-11-26-rss-smoke-checkpoint-eval'


def identity(ep):
    return ep['level'], ep['task_id'], ep['init_index'], ep['repeat']


def check_population(episodes):
    expected = {(l, t, i, 0) for l in range(3) for t in range(5) for i in range(40, 50)}
    if len(episodes) != 150 or {identity(e) for e in episodes} != expected:
        raise ValueError('Evaluation must cover exactly the registered150 identities')
    for e in episodes:
        if e['seed'] != episode_seed(*identity(e)):
            raise ValueError('Episode seed differs from the paired protocol')


def summarize(rows):
    return dict(episodes=len(rows), successes=sum(r['success'] for r in rows),
                SR=sum(r['success'] for r in rows) / len(rows),
                safe_SR=sum(r['success'] and r['CC'] == 0 for r in rows) / len(rows),
                CC=sum(r['CC'] for r in rows) / len(rows),
                mean_intervention_m=sum(r['mean_intervention_m'] for r in rows) / len(rows),
                intervention_frequency=sum(r['intervention_frequency'] for r in rows) / len(rows),
                discounted_intervention_cost=sum(r['discounted_intervention_cost'] for r in rows) / len(rows),
                solver_failures=sum(r['solver_failures'] for r in rows))


def aggregate(rows, episodes, policy_ids, config_hash, hardware):
    check_population(episodes)
    expected = {identity(e): e for e in episodes}
    seen = set()
    for r in rows:
        k = (r['arm'], identity(r))
        if r['arm'] not in ARMS or identity(r) not in expected or k in seen:
            raise ValueError('Duplicate or unexpected evaluation identity')
        require_record(r, expected[identity(r)], r['arm'], config_hash, policy_ids[r['arm']])
        if r.get('hardware_identity') != hardware or not hardware:
            raise ValueError('Evaluation arms must share the recorded physical GPU')
        if not isinstance(r.get('steps'), int) or not 1 <= r['steps'] <= 300:
            raise ValueError('Invalid episode length')
        for metric in ('mean_intervention_m', 'intervention_frequency'):
            if not math.isfinite(r.get(metric, float('nan'))) or r[metric] < 0:
                raise ValueError('Invalid intervention metric')
        seen.add(k)
    if len(seen) != 450:
        raise ValueError(f'Incomplete comparison: {len(seen)}/450')
    result = dict(complete=True, episodes_total=450, arms={})
    for arm in ARMS:
        selected = [r for r in rows if r['arm'] == arm]
        result['arms'][arm] = dict(summarize(selected),
            by_level={str(l): summarize([r for r in selected if r['level'] == l]) for l in range(3)},
            by_task_level={f'L{l}-t{t}': summarize([r for r in selected if (r['level'], r['task_id']) == (l, t)])
                           for l in range(3) for t in range(5)})
    result['gain_vs_raw'] = result['arms']['learned_cbf']['SR'] - result['arms']['base_raw']['SR']
    result['gain_vs_cbf_control'] = result['arms']['learned_cbf']['SR'] - result['arms']['base_cbf']['SR']
    result['interpretation'] = ('313-decision smoke checkpoint trained only on L1 apple for8 episodes; '
        'other tasks test transfer. No additional training or calibration. Not a converged-method result. '
        'base_raw intervention metrics are counterfactual projections; its executed actions are unfiltered.')
    return result


def prepare(run):
    if run.exists():
        raise FileExistsError('Use a fresh evaluation directory')
    plan = json.loads(PLAN.read_text())
    csv_path = ROOT / plan['episode_plan']
    if digest(csv_path) != plan['episode_plan_sha256']:
        raise ValueError('Registered episode CSV changed')
    cfg = json.loads((ORIGIN / 'config.json').read_text())
    origin_manifest = json.loads((ORIGIN / 'manifest.json').read_text())
    if digest(ORIGIN / 'config.json') != origin_manifest['config_sha256']:
        raise ValueError('Training config identity changed')
    for path, h in origin_manifest['source_sha256'].items():
        if digest(ROOT / path) != h:
            raise ValueError('Training implementation changed: ' + path)
    catalog = list(csv.DictReader((ROOT / 'reports/preparation/arena-task-catalog.csv').open()))
    catalog = [r for r in catalog if r['suite'] == 'safety_static_obstacles']
    by_cell = {(int(r['level']), int(r['task_id'])): r for r in catalog}
    episodes = []
    for row in csv.DictReader(csv_path.open()):
        e = ep_spec(by_cell[(int(row['level']), int(row['task_id']))], int(row['init_index']), int(row['repeat']))
        for key in ('name', 'bddl', 'bddl_sha256', 'init_file', 'init_sha256'):
            if e[key] != row[key]:
                raise ValueError('Catalog differs from frozen episode CSV')
        if e['seed'] != int(row['seed']):
            raise ValueError('Seed differs from CSV')
        episodes.append(e)
    check_population(episodes)
    # Every early block contains paired arms and multiple levels/tasks.
    episodes.sort(key=lambda e: (e['init_index'], e['task_id'], e['level']))
    cfg = copy.deepcopy(cfg)
    cfg['dsrl'].update(tasks=list(range(5)), eval_levels=list(range(3)),
                       eval_init_indices=list(range(40, 50)), stage='evaluation_only')
    checkpoint = ORIGIN / 'checkpoints/latest.pt'
    reload_receipt = json.loads((ORIGIN / 'reload-check.json').read_text())
    if not reload_receipt['passed'] or digest(checkpoint) != reload_receipt['checkpoint_sha256']:
        raise ValueError('Noise checkpoint differs from the verified smoke artifact')
    save(run / 'config.json', cfg)
    save(run / 'episodes.json', episodes)
    sources = source_manifest()
    for p in ('scripts/rss_checkpoint_eval.py', 'tests/test_rss_checkpoint_eval.py', 'slurm/rss-checkpoint-eval.sbatch'):
        sources[p] = digest(ROOT / p)
    save(run / 'manifest.json', dict(schema='rss-checkpoint-eval-v1',
        config_sha256=digest(run / 'config.json'), episode_sha256=digest(run / 'episodes.json'),
        source_sha256=sources, origin=str(ORIGIN), origin_config_sha256=origin_manifest['config_sha256'],
        origin_manifest_sha256=digest(ORIGIN / 'manifest.json'), checkpoint=str(checkpoint),
        checkpoint_sha256=reload_receipt['checkpoint_sha256'], training_decisions=313,
        training_episodes=8, training_tasks=[0], training_levels=[1],
        policy_checkpoint=origin_manifest['checkpoint'], registered_plan_sha256=digest(PLAN),
        registered_csv_sha256=digest(csv_path), expected_per_arm=150, expected_total=450,
        protocol_note='Evaluation only; unchanged training-time CBF,sigma,budget and feature contract.'))
    print(run, flush=True)


def validate(run):
    cfg = json.loads((run / 'config.json').read_text())
    m = json.loads((run / 'manifest.json').read_text())
    for p, h in m['source_sha256'].items():
        if digest(ROOT / p) != h:
            raise ValueError('Frozen evaluation source changed: ' + p)
    for name, key in [('config.json', 'config_sha256'), ('episodes.json', 'episode_sha256')]:
        if digest(run / name) != m[key]:
            raise ValueError('Frozen evaluation inputs changed')
    if digest(Path(m['checkpoint'])) != m['checkpoint_sha256']:
        raise ValueError('Noise checkpoint changed')
    if digest(ORIGIN / 'manifest.json') != m['origin_manifest_sha256'] or digest(ORIGIN / 'config.json') != m['origin_config_sha256']:
        raise ValueError('Training provenance changed')
    episodes = json.loads((run / 'episodes.json').read_text())
    check_population(episodes)
    checked = set()
    for e in episodes:
        for field, sha in [('bddl', 'bddl_sha256'), ('init_file', 'init_sha256')]:
            if e[field] not in checked:
                if digest(ROOT / e[field]) != e[sha]:
                    raise ValueError('Task asset changed')
                checked.add(e[field])
    return cfg, m, episodes


def gpu_identity():
    return subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid,driver_version',
                                    '--format=csv,noheader'], text=True).strip()


def worker(run, port):
    import numpy as np
    import torch
    import imageio.v2 as imageio
    from arena_startup.transport import ArenaClient
    from cbf_dsrl.env import NoiseEnv
    from cbf_dsrl.learner import SACAgent
    from importlib.metadata import version
    cfg, m, episodes = validate(run)
    for package, expected in [('mujoco', '3.5.0'), ('robosuite', '1.5.1')]:
        if version(package) != expected:
            raise ValueError('Wrong simulator version: ' + package)
    if not torch.cuda.is_available():
        raise RuntimeError('Expected the existing CUDA learner overlay')
    torch.set_num_threads(1)
    agent, replay, metadata = SACAgent.load(m['checkpoint'], device='cuda', restore_rng=False)
    del replay
    if (metadata['config_sha256'] != m['origin_config_sha256'] or metadata['train_decisions'] != 313
            or metadata['episodes'] != 8 or metadata['mode'] != 'B'
            or metadata['collision_weight'] != 0 or metadata['base_frozen'] is not True):
        raise ValueError('Wrong trained artifact or objective')
    budget = json.loads((ORIGIN / 'budget.json').read_text())['budget']
    if agent.config.budget != budget:
        raise ValueError('Training budget differs from checkpoint')
    agent.actor.eval().requires_grad_(False)
    hardware = gpu_identity()
    identities = {a: ('noise:' + m['checkpoint_sha256'] if a == 'learned_cbf'
                      else 'official:' + m['policy_checkpoint']['revision']) for a in ARMS}
    rows = []
    begin = time.monotonic()
    with ArenaClient(port, {'run_config_sha256': m['config_sha256']}, request_timeout=1800) as client:
        env = NoiseEnv(cfg, client)
        try:
            features = env.reset(episodes[0])
            request = env.observation(); request['__dsrl_op'] = 'audit'
            audit = client.infer(request)
            save(run / 'policy-probe.json', audit)
            current = audit['audit']['metadata']
            original = metadata['policy_metadata']
            keys = ('model', 'norm_sha256', 'checkpoint_revision', 'feature_dim', 'action_horizon',
                    'noise_dim', 'real_action_dim', 'noise_bound', 'policy_config_source_sha256',
                    'frozen_base', 'num_steps', 'deterministic_model')
            if any(current[k] != original[k] for k in keys):
                raise ValueError('Frozen policy/feature metadata differs from training')
            if (agent.obs_dim != len(features) or metadata['feature_schema'] !=
                    current['feature_schema'] + ' + remaining_control_budget_v1'):
                raise ValueError('Actor feature contract mismatch')
            save(run / 'checkpoint-eval-preflight.json', dict(passed=True, metadata=metadata,
                budget=budget, hardware_identity=hardware, train_decisions=313,
                actor_updates=agent.actor_updates, critic_updates=agent.critic_updates,
                checkpoint_sha256=m['checkpoint_sha256']))
            env.close()
            def timeout(*_):
                raise TimeoutError('Episode timeout; infrastructure failure, not a scored failure')
            signal.signal(signal.SIGALRM, timeout)
            for e in episodes:
                for arm in ARMS:
                    out = run / arm / f"L{e['level']}-t{e['task_id']}-i{e['init_index']}-r0"
                    record_file = out / 'episode.json'
                    if record_file.exists():
                        record = json.loads(record_file.read_text())
                        require_record(record, e, arm, m['config_sha256'], identities[arm])
                        if record.get('hardware_identity') != hardware:
                            raise ValueError('Use a fresh run to evaluate on a different GPU')
                    else:
                        writer = None
                        out.mkdir(parents=True, exist_ok=True)
                        signal.alarm(3600)
                        try:
                            if e['init_index'] == 40:
                                writer = imageio.get_writer(out / 'video.partial.mp4', fps=20)
                            obs = env.reset(e, video=writer)
                            while not env.done:
                                noise = agent.act(obs, deterministic=True) if arm == 'learned_cbf' else None
                                obs, _, _, _, _ = env.step(noise, cbf=arm != 'base_raw')
                            record = dict(env.summary(), arm=arm, config_sha256=m['config_sha256'],
                                policy_identity=identities[arm], hardware_identity=hardware)
                            require_record(record, e, arm, m['config_sha256'], identities[arm])
                            np.savez_compressed(out / 'trace.npz', actions=env.actions, states=env.states,
                                corrections_m=env.corrections, decision_costs=env.costs, collision=env.collisions)
                            if writer:
                                writer.close(); writer = None
                                (out / 'video.partial.mp4').replace(out / 'video.mp4')
                            save(record_file, record)
                        finally:
                            signal.alarm(0)
                            if writer: writer.close()
                            env.close()
                    rows.append(record)
                    elapsed = time.monotonic() - begin
                    progress = dict(partial_progress_only=True, complete=False,
                        completed=len(rows), expected=450, elapsed_seconds=elapsed,
                        episodes_per_minute=60 * len(rows) / max(elapsed, .001),
                        eta_seconds=(450 - len(rows)) * elapsed / len(rows),
                        last_episode=identity(e), last_arm=arm,
                        gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
                                                     '--format=csv,noheader'], text=True).strip())
                    save(run / 'progress.json', progress)
                    if len(rows) in (3, 30):
                        helper = '/storage/home/hcoda1/1/gliu386/.codex/skills/experiment-log/scripts/logbook.py'
                        subprocess.run(['/usr/bin/python3', '-S', '-B', helper, '--root',
                            str(ROOT / 'experiments/logbook'), 'log', ENTRY,
                            'Early throughput (includes startup probe; ETA excludes queue): ' + json.dumps(progress)],
                            check=True)
                    print(json.dumps({'phase': 'evaluation', 'completed': len(rows), **record}), flush=True)
            result = aggregate(rows, episodes, identities, m['config_sha256'], hardware)
            if digest(Path(m['checkpoint'])) != m['checkpoint_sha256']:
                raise ValueError('Evaluation modified the trained artifact')
            save(run / 'comparison.json', result)
            table = ['# Smoke-checkpoint evaluation (313 decisions; L1 apple training only)', '',
                     'Complete450/450. Ten distinct reserved initial states per task and level.', '',
                     '| Level | Raw SR | Base+CBF SR | Learned+CBF SR | Raw safeSR | Base+CBF safeSR | Learned+CBF safeSR |',
                     '|---|---:|---:|---:|---:|---:|---:|']
            for l in range(3):
                groups = [result['arms'][a]['by_level'][str(l)] for a in ARMS]
                table.append(f'| L{l} | ' + ' | '.join(f"{g[k]:.1%}" for k in ('SR', 'safe_SR') for g in groups) + ' |')
            table += ['', result['interpretation'], '', 'Full task/cost/intervention breakdown: comparison.json.']
            (run / 'report.md').write_text('\n'.join(table) + '\n')
        finally:
            env.close()


def log_result(run, code):
    helper = Path('/storage/home/hcoda1/1/gliu386/.codex/skills/experiment-log/scripts/logbook.py')
    prefix = ['/usr/bin/python3', '-S', '-B', str(helper), '--root', str(ROOT / 'experiments/logbook')]
    if code == 0:
        result = json.loads((run / 'comparison.json').read_text())
        summary = '; '.join(f"{a}:SR{result['arms'][a]['SR']:.4f},safeSR{result['arms'][a]['safe_SR']:.4f},CC{result['arms'][a]['CC']:.4f}" for a in ARMS)
        message = 'Complete450/450. ' + summary + '. Only313 training decisions on L1 apple; not a converged method result. ' + str(run / 'report.md')
    else:
        summary = 'Evaluation incomplete; no full450 score'
        message = summary + '; inspect ' + str(run / 'infrastructure-error.json')
    subprocess.run(prefix + ['log', ENTRY, message], check=True)
    subprocess.run(prefix + ['set', ENTRY, '--status', 'done' if code == 0 else 'failed', '--key-value', summary], check=True)


def run_job(run):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU execution requires Slurm')
    processes = []; code = 1
    def stop(*_):
        raise InterruptedError('Evaluation interrupted; partial coverage is not a full result')
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    try:
        save(run / 'started.json', dict(job=os.environ['SLURM_JOB_ID'], host=socket.gethostname(),
                                       time=time.time(), hardware_identity=gpu_identity()))
        cfg, m, _ = validate(run)
        # Verify the exact pi05 weights once on the allocated node.
        for f in m['policy_checkpoint']['files']:
            if digest(ROOT / cfg['checkpoint'] / f['path']) != f['sha256']:
                raise ValueError('Base checkpoint byte identity mismatch')
        subprocess.run(['git', 'diff', '--exit-code', 'HEAD'], cwd=ROOT / '.runtime/repos/vla_arena',
                       stdout=subprocess.DEVNULL, check=True)
        rev = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT / '.runtime/repos/vla_arena', text=True).strip()
        if rev != cfg['arena_commit']:
            raise ValueError('Arena revision changed')
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
        with (run / 'server.log').open('a') as stream:
            server = subprocess.Popen([str(ROOT / '.runtime/server/bin/python'), '-m', 'cbf_dsrl.server',
                '--run', str(run), '--port', str(port)], env=runtime_env(True), stdout=stream, stderr=subprocess.STDOUT)
            processes.append(server); begin = time.monotonic(); last = -60
            while True:
                if server.poll() is not None:
                    raise RuntimeError('Frozen policy server exited; see server.log')
                elapsed = time.monotonic() - begin
                if elapsed > 1800:
                    raise TimeoutError('Frozen policy startup exceeded1800s')
                if elapsed - last >= 60:
                    print(f'Frozen policy loading: {elapsed:.0f}s', flush=True); last = elapsed
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=2) as response:
                        if response.status == 200: break
                except OSError: pass
                time.sleep(2)
            child = subprocess.Popen([str(ROOT / '.runtime/arena/bin/python'), str(Path(__file__).resolve()),
                'worker', str(run), '--port', str(port)], env=runtime_env())
            processes.append(child); code = child.wait()
            if code:
                raise RuntimeError(f'Evaluation worker exited{code}; see Slurm log')
    except BaseException:
        save(run / 'infrastructure-error.json', dict(traceback=traceback.format_exc(), time=time.time()))
        raise
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for proc in reversed(processes):
            if proc.poll() is None: proc.terminate()
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
        save(run / 'finished.json', dict(exit_code=code, time=time.time()))
        log_result(run, code)
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run', 'worker'])
    parser.add_argument('run', type=Path); parser.add_argument('--port', type=int)
    args = parser.parse_args(); target = args.run.resolve()
    if args.command == 'prepare': prepare(target)
    elif args.command == 'worker': worker(target, args.port)
    else: raise SystemExit(run_job(target))
