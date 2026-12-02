#!/usr/bin/env python3
"""Formal CBF evaluation of a previously development-selected repaired noise policy."""
from __future__ import annotations

import argparse
import copy
import ctypes
import json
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
from cbf_dsrl_v2.tracking import LocalTracker


class SelectedCBF:
    """Preserve learned noise and execute the shared clip-first CBF filter."""
    def __init__(self, env):
        self.env = env

    def __getattr__(self, key):
        return getattr(self.env, key)

    def step(self, noise=None, *, cbf=True):
        if noise is None:
            raise ValueError('Learned-policy evaluation requires actor noise')
        result = self.env.step(noise, cbf=True)
        if self.env.applied_cbf is not True:
            raise AssertionError('Evaluation failed to apply CBF')
        return result


def prepare(run, reference):
    if run.exists():
        raise FileExistsError(run)
    original = json.loads((reference / 'manifest.json').read_text())
    if digest(reference / 'config.json') != original['config_sha256']:
        raise ValueError('Reference config changed')
    if digest(reference / 'catalog.json') != original['catalog_sha256']:
        raise ValueError('Reference task catalog changed')
    for file, expected in original['source_sha256'].items():
        if digest(ROOT / file) != expected:
            raise ValueError('Frozen reference source changed: ' + file)
    cfg = json.loads((reference / 'config.json').read_text())
    if cfg['dsrl']['baseline_only'] or cfg['dsrl']['sigma_action'] != .3 or cfg['dsrl']['learner']['lambda_mode'] not in ('auto','off'):
        raise ValueError('Reference must be repaired B/A sigma=.3')
    selected = json.loads((reference / 'selection.json').read_text())['selected']
    if digest(Path(selected['path'])) != selected['sha256']:
        raise ValueError('Selected checkpoint changed')
    if any(cfg['dsrl']['learner'][k] != 'mean' for k in ('reward_target_reduction','cost_target_reduction')):
        raise ValueError('Repaired mean-target policy required')
    cfg['dsrl']['debug_development_only'] = False
    cfg['dsrl']['variant'] = run.name
    cfg['dsrl']['group'] = 'rss-critic-repair-formal-20261202'
    cfg['dsrl']['execution_contract'] = 'clip_xyz_before_cbf_v2'
    cfg['selected_cbf_evaluation'] = {
        'apply_cbf': True, 'learned_noise_policy': True,
        'selected_checkpoint': {k: selected[k] for k in ('path', 'sha256', 'milestone', 'actual_train_decisions')},
        'source_selection_sha256': digest(reference / 'selection.json'),
        'reference_run': str(reference), 'reference_config_sha256': original['config_sha256'],
        'noise': 'unchanged trained actor, unchanged stochastic evaluation and per-episode seed',
        'filter': 'same clip-first CBF and intervention cost as the source run',
    }
    catalog = json.loads((reference / 'catalog.json').read_text())
    grid = [(level, task, init, 0) for level in range(3) for task in range(5) for init in range(10)]
    expected = [(l, t, i, r) for l in cfg['dsrl']['eval_levels'] for t in cfg['dsrl']['tasks']
                for i in cfg['dsrl']['eval_init_indices'] for r in cfg['dsrl']['evaluation_repeats']]
    if expected != grid or len({(int(x['level']), int(x['task_id'])) for x in catalog}) != 15:
        raise ValueError('Reference differs from the requested static150 population')
    manifest = copy.deepcopy(original)
    for file in ('scripts/rss_selected_cbf_eval.py', 'slurm/rss-selected-cbf.sbatch', 'tests/test_rss_selected_cbf.py'):
        manifest['source_sha256'][file] = digest(ROOT / file)
    manifest.update(schema='rss-selected-cbf150-v1', calibration_expected=0,
                    evaluation_code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    reference_manifest_sha256=digest(reference / 'manifest.json'),
                    execution='fixed selected learned noise actor; clip-first CBF; no training or reselection')
    save(run / 'config.json', cfg)
    save(run / 'catalog.json', catalog)
    manifest['config_sha256'] = digest(run / 'config.json')
    manifest['catalog_sha256'] = digest(run / 'catalog.json')
    save(run / 'manifest.json', manifest)
    save(run / 'paired-episodes.json', [dict(level=l, task_id=t, init_index=i, repeat=r,
         seed=episode_seed(l, t, i, r)) for l, t, i, r in grid])
    LocalTracker(run, config=cfg, group=cfg['dsrl']['group'], name=run.name).event(
        'prepared', manifest_sha256=digest(run / 'manifest.json'), expected_episodes=150,
        applied_cbf=True, paired_reference=str(reference))
    print(run, flush=True)


def validate(run):
    from cbf_dsrl_v2.runner import validate as validate_shared
    cfg, manifest = validate_shared(run)
    raw = cfg['selected_cbf_evaluation']
    if raw['apply_cbf'] is not True or raw['learned_noise_policy'] is not True:
        raise ValueError('Selected-CBF execution contract changed')
    reference = Path(raw['reference_run'])
    if digest(reference / 'config.json') != raw['reference_config_sha256']:
        raise ValueError('Paired reference config changed')
    if digest(reference / 'selection.json') != raw['source_selection_sha256']:
        raise ValueError('Development selection changed')
    if digest(Path(raw['selected_checkpoint']['path'])) != raw['selected_checkpoint']['sha256']:
        raise ValueError('Selected learned checkpoint changed')
    ref = json.loads((reference / 'config.json').read_text())
    for key in ('evaluation', 'filter', 'checkpoint', 'arena_commit', 'policy_config', 'norm_stats'):
        if cfg[key] != ref[key]:
            raise ValueError('Paired runtime mismatch: ' + key)
    for key in ('eval_levels', 'tasks', 'eval_init_indices', 'evaluation_repeats', 'evaluation_deterministic', 'seed', 'learner'):
        if cfg['dsrl'][key] != ref['dsrl'][key]:
            raise ValueError('Paired episode population mismatch: ' + key)
    return cfg, manifest


def worker(run, port):
    import numpy as np
    import torch
    import mujoco
    import robosuite
    from arena_startup.transport import ArenaClient
    from cbf_dsrl_v2.env import NoiseEnv
    from cbf_dsrl_v2.runner import eval_group, ep_spec
    cfg, manifest = validate(run)
    if torch.cuda.device_count() != 1 or 'H200' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Exactly one allocated H200 required')
    if mujoco.__version__ != '3.5.0' or robosuite.__version__ != '1.5.1':
        raise RuntimeError('Simulator version changed')
    torch.set_num_threads(1)
    save(run / 'runtime-evaluate.json', dict(job=os.environ['SLURM_JOB_ID'],
         gpu=torch.cuda.get_device_name(0), torch=torch.__version__, torch_file=torch.__file__,
         mujoco=mujoco.__version__, robosuite=robosuite.__version__, applied_cbf=True))
    tracker = LocalTracker(run)
    tracker.event('stage_started', stage='evaluate', job=os.environ['SLURM_JOB_ID'])
    catalog = json.loads((run / 'catalog.json').read_text())
    with ArenaClient(port, {'run_config_sha256': digest(run / 'config.json')}, request_timeout=1800) as client:
        from cbf_dsrl_v2.learner import SACAgent
        selected = cfg['selected_cbf_evaluation']['selected_checkpoint']
        policy_path = Path(selected['path'])
        agent, _, meta = SACAgent.load(policy_path, device=cfg['dsrl']['learner_device'])
        if meta['config_sha256'] != cfg['selected_cbf_evaluation']['reference_config_sha256']:
            raise ValueError('Wrong learned-policy provenance')
        if meta['train_decisions'] != selected['actual_train_decisions']:
            raise ValueError('Wrong checkpoint milestone')
        env = SelectedCBF(NoiseEnv(cfg, client))
        try:
            # Same model liveness probe as the submitted CBF baseline, outside test states.
            first = next(x for x in catalog if int(x['level']) == 1)
            env.reset(ep_spec(first, 10))
            request = env.observation(); request['__dsrl_op'] = 'audit'
            save(run / 'policy-probe-evaluate.json', client.infer(request))
            env.close()
            summary = eval_group(run, 'test', env, catalog, cfg, agent=agent, policy_path=policy_path, tracker=tracker)
            for out in (run / 'test').glob('L*-t*-i*-r*'):
                record = json.loads((out / 'episode.json').read_text())
                if record['policy_identity'] != 'noise:' + selected['sha256']:
                    raise AssertionError('Learned policy was not used')
                if record['applied_cbf'] is not True:
                    raise AssertionError('Mislabelled selected CBF episode')
                with np.load(out / 'trace.npz', allow_pickle=False) as trace:
                    if not np.array_equal(trace['actions'], trace['projected_actions']):
                        raise AssertionError('Executed commands differed from projected CBF actions')
            save(run / 'execution-audit.json', dict(passed=True, episodes=summary['episodes'],
                 projected_commands_equal_executed=True, applied_cbf=True))
            save(run / 'comparison.json', dict(complete=True, test=summary,
                 method='development-selected repaired noise policy with clip-first inference CBF',
                 selected_checkpoint=selected,
                 paired_reference=cfg['selected_cbf_evaluation']['reference_run']))
            tracker.update_summary({'applied_cbf': True, 'execution_audit_passed': True})
            tracker.finish('completed')
        finally:
            env.close()


def run_job(run):
    from cbf_dsrl_v2.runner import runtime_env, gpu_snapshot
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run on a Slurm compute node')
    cfg, manifest = validate(run)
    if (run / 'comparison.json').exists():
        print('Already complete'); return 0
    cuda = ctypes.CDLL('libcuda.so.1')
    if cuda.cuInit(0):
        raise RuntimeError('CUDA driver initialization failed')
    count = ctypes.c_int(); name = ctypes.create_string_buffer(256)
    if cuda.cuDeviceGetCount(ctypes.byref(count)) or count.value != 1:
        raise RuntimeError('Expected one allocated GPU')
    if cuda.cuDeviceGetName(name, len(name), 0) or b'H200' not in name.value:
        raise RuntimeError('Learned selected-CBF evaluation requires H200')
    for shard in manifest['checkpoint']['files']:
        if digest(ROOT / cfg['checkpoint'] / shard['path']) != shard['sha256']:
            raise ValueError('Official checkpoint content changed')
    save(run / 'preflight-evaluate.json', dict(passed=True, gpu_name=name.value.decode(),
         job=os.environ['SLURM_JOB_ID'], full_checkpoint_sha256_verified=True))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
    save(run / 'started-evaluate.json', dict(job=os.environ['SLURM_JOB_ID'],
         host=socket.gethostname(), time=time.time(), gpu=gpu_snapshot()))
    processes = []; code = 1; sidecar = None
    def stop(*unused):
        for p in processes:
            if p.poll() is None: p.terminate()
        raise InterruptedError('Interrupted; completed episodes can be resumed')
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    try:
        tracking_env = runtime_env(True); tracking_env.pop('WANDB_MODE', None)
        with (run / 'tracking-evaluate.log').open('a') as log:
            sidecar = subprocess.Popen([str(ROOT / '.runtime/server/bin/python'), '-m',
                'cbf_dsrl_v2.tracking', 'sync', str(run), '--entity', 'gliu386-georgia-institute-of-technology', '--project', 'cbf-dsrl', '--mode', 'online', '--follow'], env=tracking_env,
                stdout=log, stderr=subprocess.STDOUT)
        processes.append(sidecar)
        with (run / 'server.log').open('a') as log:
            server = subprocess.Popen([str(ROOT / '.runtime/server/bin/python'), '-m',
                'cbf_dsrl.server', '--run', str(run), '--port', str(port)], env=runtime_env(True),
                stdout=log, stderr=subprocess.STDOUT)
            processes.append(server); start = time.monotonic()
            while True:
                if server.poll() is not None: raise RuntimeError('Policy server exited')
                if time.monotonic() - start > 1800: raise TimeoutError('Policy startup >1800s')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=2) as response:
                        if response.status == 200: break
                except OSError:
                    pass
                time.sleep(2)
            proc = subprocess.Popen([str(ROOT / '.runtime/arena/bin/python'), str(Path(__file__).resolve()),
                'worker', str(run), '--port', str(port)], env=runtime_env())
            processes.append(proc); code = proc.wait()
    except BaseException:
        save(run / 'infrastructure-error-evaluate.json', dict(traceback=traceback.format_exc(), time=time.time()))
        raise
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if sidecar and code == 0:
            try: sidecar.wait(timeout=20)
            except subprocess.TimeoutExpired: pass
        for p in reversed(processes):
            if p.poll() is None: p.terminate()
            try: p.wait(timeout=20)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
        save(run / 'finished-evaluate.json', dict(exit_code=code, time=time.time()))
    return code


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'run', 'worker', 'validate'])
    parser.add_argument('run', type=Path)
    parser.add_argument('--reference', type=Path, default=ROOT / 'runs/rss-critic-target-ln-debug-20261202')
    parser.add_argument('--port', type=int)
    args = parser.parse_args(); run = args.run.resolve()
    if args.command == 'prepare': prepare(run, args.reference.resolve())
    elif args.command == 'worker': worker(run, args.port)
    elif args.command == 'validate': validate(run); print('Validated selected learned selected-CBF150 configuration')
    else:
        try: result = run_job(run)
        except BaseException:
            save(run / 'infrastructure-error-evaluate.json', dict(traceback=traceback.format_exc(), time=time.time()))
            save(run / 'finished-evaluate.json', dict(exit_code=1, time=time.time()))
            raise
        raise SystemExit(result)
