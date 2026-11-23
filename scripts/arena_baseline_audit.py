"""Run the pinned Arena task/episode loops with the official pi05 policy factory.

Only transport supervision, fail-fast error handling, and passive records are added.
No CBF, episode RNG override, or simulator instrumentation is used.
"""
import argparse
import dataclasses
import importlib.metadata
import json
import logging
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
from cbf_static.common import digest, environment, save

ARENA = ROOT / '.runtime/repos/vla_arena'
OFFICIAL = ARENA / 'vla_arena/models/openpi'
CHECKPOINT = ROOT / '.runtime/checkpoints/pi05_vla_arena'
NORM = CHECKPOINT / 'assets/VLA_Arena_L0_L_lerobot_openpi/VLA_Arena/norm_stats.json'
COMMIT = 'babe582ebffc82b979b77964a7e56417d02f63a4'


def runtime_env(server=False):
    env = environment(server=server)
    # Use the Arena-vendored client as well as its policy implementation.
    env['PYTHONPATH'] = f"{ROOT / '.runtime/arena_audit_deps'}:{OFFICIAL / 'packages/openpi-client/src'}:{env['PYTHONPATH']}"
    if server:
        flag = '--xla_gpu_deterministic_ops=true'
        if flag not in env.get('XLA_FLAGS', ''):
            env['XLA_FLAGS'] = (env.get('XLA_FLAGS', '') + ' ' + flag).strip()
        env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    return env


def prepare(run):
    import yaml
    if run.exists():
        raise FileExistsError(f'Use a fresh run directory: {run}')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ARENA, text=True).strip()
    if commit != COMMIT:
        raise ValueError(f'Unexpected Arena revision: {commit}')
    cfg = yaml.safe_load((ARENA / 'vla_arena/configs/evaluation/openpi.yaml').read_text())
    cfg.update(train_config_name='pi05_vla_arena', policy_checkpoint_dir=str(CHECKPOINT),
               auto_start_policy_server=False, host='127.0.0.1',
               local_log_dir=str(run / 'logs'), result_json_path=str(run / 'summary.json'))
    checkpoint_manifest = json.loads((ROOT / 'config/cbf_static/checkpoint.json').read_text())
    for entry in checkpoint_manifest['files']:
        path = CHECKPOINT / entry['path']
        if path.stat().st_size != entry['bytes']:
            raise ValueError(f'Checkpoint size mismatch: {path}')
        if entry['bytes'] < 1_000_000 and digest(path) != entry['sha256']:
            raise ValueError(f'Checkpoint metadata/stats hash mismatch: {path}')
    sources = [Path(__file__).resolve(), NORM,
               ARENA / 'vla_arena/configs/evaluation/openpi.yaml',
               OFFICIAL / 'evaluator.py', OFFICIAL / 'scripts/serve_policy.py',
               OFFICIAL / 'src/openpi/policies/policy.py',
               OFFICIAL / 'src/openpi/policies/policy_config.py',
               OFFICIAL / 'src/openpi/training/config.py',
               OFFICIAL / 'packages/openpi-client/src/openpi_client/image_tools.py',
               ROOT / 'src/arena_startup/adapter.py', ROOT / 'src/arena_startup/transport.py',
               ROOT / 'src/arena_startup/runtime.py', ROOT / 'src/cbf_static/common.py',
               ROOT / '.runtime/arena_audit_deps/copied-packages.json']
    save(run / 'config.json', cfg)
    save(run / 'manifest.json', {
        'arena_commit': commit, 'checkpoint': checkpoint_manifest,
        'sources_sha256': {str(p): digest(p) for p in sources},
        'config_sha256': digest(run / 'config.json'), 'expected_episodes': 50,
        'protocol': 'Current published YAML defaults, with pi05 model/checkpoint selected; not a claim of exact paper seeds.',
        'policy_rng': 'Official persistent JAX key(0); never reset between episodes or tasks.',
        'transport': 'Local WebSocket heartbeat disabled; policy factory and run_task/run_episode are upstream.',
        'resume': 'Disabled: restarting partway would change the continuous RNG stream.'})
    print(run)


def serve(run, port):
    import numpy as np
    import jax
    from vla_arena.models.openpi.scripts import serve_policy as official
    from vla_arena.models.openpi.src.openpi.training.config import get_config
    from vla_arena.models.openpi.src.openpi.policies.policy_config import _resolve_policy_norm_stats
    from vla_arena.models.openpi.src.openpi.shared import normalize
    from arena_startup.transport import ArenaPolicyServer
    if not any(device.platform == 'gpu' for device in jax.devices()):
        raise RuntimeError('GPU required')
    cfg = get_config('pi05_vla_arena')
    data = cfg.data.create(cfg.assets_dirs, cfg.model)
    automatic = _resolve_policy_norm_stats(data, CHECKPOINT, None)
    explicit = normalize.load(NORM.parent)
    equal = automatic.keys() == explicit.keys() and all(
        np.array_equal(getattr(automatic[k], field.name), getattr(explicit[k], field.name))
        for k in automatic for field in dataclasses.fields(automatic[k]))
    save(run / 'policy-audit.json', {
        'auto_vs_previous_explicit_norm_equal': equal,
        'stats_from_train_config': data.norm_stats is not None,
        'model_config': str(cfg.model), 'quantile_normalization': data.use_quantile_norm,
        'XLA_FLAGS': os.environ.get('XLA_FLAGS'),
        'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        'packages': {p: importlib.metadata.version(p) for p in ['jax', 'jaxlib', 'flax', 'numpy']}})
    policy = official.create_policy(official.Args(
        policy=official.Checkpoint(config='pi05_vla_arena', dir=str(CHECKPOINT))))
    ArenaPolicyServer(policy, host='127.0.0.1', port=port,
                      metadata={'audit_manifest_sha256': digest(run / 'manifest.json')}).serve_forever()


def evaluate(run, port):
    import numpy as np
    from vla_arena.models.openpi import evaluator as official
    from arena_startup.adapter import policy_images, policy_state
    from arena_startup.transport import ArenaClient
    cfg = official.GenerateConfig(**json.loads((run / 'config.json').read_text()))
    cfg.port = port
    np.random.seed(cfg.seed)  # Official eval_vla_arena seeds NumPy once.
    suite = official.benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    original_episode = official.run_episode
    records = []
    current_task = 0

    class Errors(logging.Handler):
        message = None

        def emit(self, record):
            if record.getMessage().startswith('Episode error:'):
                self.message = record.getMessage()

    errors = Errors()
    official.logger.addHandler(errors)

    class ObservedEnv:
        def __init__(self, env):
            self.env = env
            self.observation = None
            self.actions = []

        def __getattr__(self, key):
            return getattr(self.env, key)

        def set_init_state(self, state):
            self.observation = self.env.set_init_state(state)
            return self.observation

        def step(self, action):
            result = self.env.step(action)
            self.observation = result[0]
            self.actions.append(np.array(action, copy=True))
            return result

    class ObservedClient:
        def __init__(self, client, env):
            self.client, self.env = client, env
            self.states, self.chunks = [], []
            self.max_state_difference = 0.0
            self.image_mismatches = 0

        def infer(self, element):
            front, wrist = policy_images(self.env.observation, cfg.resize_size)
            self.image_mismatches += int(not np.array_equal(front, element['observation/image']))
            self.image_mismatches += int(not np.array_equal(wrist, element['observation/wrist_image']))
            difference = np.max(np.abs(policy_state(self.env.observation) - element['observation/state']))
            self.max_state_difference = max(self.max_state_difference, float(difference))
            result = self.client.infer(element)
            self.states.append(element['observation/state'].copy())
            self.chunks.append(np.array(result['actions'], copy=True))
            return result

    def recorded_episode(cfg, env, task_description, replacements_dict, initial_state=None,
                         log_file=None, client=None):
        observed_env = ObservedEnv(env)
        observed_client = ObservedClient(client, observed_env)
        errors.message = None
        started = time.monotonic()
        success, frames, cost = original_episode(
            cfg, observed_env, task_description, replacements_dict, initial_state, log_file, observed_client)
        if errors.message:
            raise RuntimeError(errors.message)  # Infrastructure errors must not become failed task scores.
        index = len(records)
        np.savez_compressed(run / f'episode-{index:03d}.npz',
                            actions=np.array(observed_env.actions), states=np.array(observed_client.states),
                            chunks=np.array(observed_client.chunks))
        row = {'episode': index, 'task_id': current_task, 'task': str(task_description),
               'init_index': 0, 'success': bool(success), 'cost': float(cost),
               'steps': len(observed_env.actions) - cfg.num_steps_wait,
               'seconds': time.monotonic() - started,
               'adapter_image_mismatches': observed_client.image_mismatches,
               'adapter_state_max_abs_difference': observed_client.max_state_difference}
        records.append(row)
        save(run / 'episodes.json', records)
        print('AUDIT_EPISODE', json.dumps(row), flush=True)
        return success, frames, cost

    official.run_episode = recorded_episode
    task_results = []
    try:
        with ArenaClient(port, {'audit_manifest_sha256': digest(run / 'manifest.json')},
                         request_timeout=1800) as client, (run / 'evaluation.log').open('w') as log:
            for current_task in range(5):
                task_results.append(official.run_task(
                    cfg, suite, current_task, cfg.task_level, {}, len(records),
                    sum(r['success'] for r in records), log, client))
        if len(records) != 50:
            raise RuntimeError(f'Expected 50 episodes, got {len(records)}')
        save(run / 'summary.json', {
            'episodes': len(records), 'successes': sum(r['success'] for r in records),
            'success_rate': sum(r['success'] for r in records) / len(records),
            'mean_cost': sum(r['cost'] for r in records) / len(records),
            'by_task': [{'task_id': i, 'episodes': r[0], 'successes': r[1],
                         'success_rate': r[1] / r[0], 'mean_cost': r[2] / r[0]}
                        for i, r in enumerate(task_results)],
            'adapter_image_mismatches': sum(r['adapter_image_mismatches'] for r in records),
            'adapter_state_max_abs_difference': max(r['adapter_state_max_abs_difference'] for r in records)})
    finally:
        official.run_episode = original_episode
        official.logger.removeHandler(errors)


def supervise(run):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Submit a GPU job; login-node inference is disabled')
    manifest = json.loads((run / 'manifest.json').read_text())
    for path, expected in manifest['sources_sha256'].items():
        if digest(path) != expected:
            raise ValueError(f'Source changed after preparation: {path}')
    if digest(run / 'config.json') != manifest['config_sha256']:
        raise ValueError('Configuration changed after preparation')
    # A continuous policy RNG cannot safely resume by skipping completed episodes.
    with (run / 'started.json').open('x') as stream:
        json.dump({'job_id': os.environ['SLURM_JOB_ID'], 'host': socket.gethostname(),
                   'time': time.time()}, stream)
    save(run / 'gpu.json', {'gpu': subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name,memory.total,uuid,driver_version', '--format=csv'], text=True)})
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    processes = []

    def stop(*unused):
        raise InterruptedError('GPU job interrupted')

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    status = 1
    try:
        with (run / 'server.log').open('w') as log:
            server = subprocess.Popen(
                [str(ROOT / '.runtime/server/bin/python'), __file__, 'server', str(run), '--port', str(port)],
                cwd=ROOT, env=runtime_env(server=True), stdout=log, stderr=subprocess.STDOUT)
            processes.append(server)
            started = time.monotonic()
            while True:
                if server.poll() is not None:
                    raise RuntimeError('Policy server stopped; inspect server.log')
                if time.monotonic() - started > 1800:
                    raise TimeoutError('Policy startup exceeded 1800 seconds')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(2)
            evaluator = subprocess.Popen(
                [str(ROOT / '.runtime/arena/bin/python'), __file__, 'evaluate', str(run), '--port', str(port)],
                cwd=run, env=runtime_env())
            processes.append(evaluator)
            status = evaluator.wait()
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        save(run / 'finished.json', {'exit_code': status, 'time': time.time()})
    return status


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'server', 'evaluate'])
    parser.add_argument('run', type=Path)
    parser.add_argument('--port', type=int)
    args = parser.parse_args()
    run = args.run.resolve()
    logging.basicConfig(level=logging.INFO, force=True)
    try:
        if args.mode == 'prepare':
            prepare(run)
        elif args.mode == 'run':
            raise SystemExit(supervise(run))
        else:
            if args.port is None:
                parser.error('--port is required for server/evaluate')
            (serve if args.mode == 'server' else evaluate)(run, args.port)
    except Exception:
        if run.exists():
            save(run / f'{args.mode}-error.json', {'traceback': traceback.format_exc()})
        raise
