"""Paired K=1/K=5 diagnostic using the pinned official Arena episode loop.

Prepare on CPU, then run inside a Slurm GPU allocation. Completed episode records
are atomic and resumable because each episode supplies its own policy RNG. The
summary refuses incomplete coverage, logged evaluator errors, or unequal pairs.
"""
import argparse
import csv
import dataclasses
import hashlib
import importlib.metadata
import inspect
import json
import logging
import math
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from arena_baseline_audit import ARENA, CHECKPOINT, COMMIT, NORM, OFFICIAL, runtime_env
from cbf_static.common import digest, save

SCHEMA = 'rss-baseline-paired-v1'
STATE_COMPARISON_ATOL = 1e-12


def paired_seed(seed, level, task, init):
    text = f'{SCHEMA}/{seed}/L{level}/t{task}/i{init}'
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], 'little')


def make_episodes(levels, tasks, inits, replans, seed):
    for name, values in [('levels', levels), ('tasks', tasks), ('inits', inits), ('replans', replans)]:
        if not values or len(set(values)) != len(values) or any(type(v) is not int for v in values):
            raise ValueError(f'{name} must be a nonempty list of unique integers')
    if set(levels) - {0, 1, 2} or set(tasks) - set(range(5)) or min(inits) < 0:
        raise ValueError('Unsupported level/task/initial state')
    if set(replans) != {1, 5}:
        raise ValueError('This diagnostic requires both K=1 and K=5 exactly once')
    rows = []
    for level in levels:
        for task in tasks:
            for init in inits:
                # Alternate ordering to avoid aligning K with a warm/cold environment.
                order = replans if len(rows) // 2 % 2 == 0 else list(reversed(replans))
                for k in order:
                    rows.append(dict(id=f'L{level}-t{task}-i{init:03d}-K{k}', level=level,
                                     task_id=task, init_index=init, replan_steps=k,
                                     seed=paired_seed(seed, level, task, init)))
    return rows


def prepare(run, args):
    import yaml
    if run.exists():
        raise FileExistsError(f'Use a fresh run directory: {run}')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ARENA, text=True).strip()
    if commit != COMMIT:
        raise ValueError(f'Unexpected Arena revision: {commit}')
    episodes = make_episodes(args.levels, args.task_ids, args.init_state_ids, args.replan_steps, args.seed)
    cfg = yaml.safe_load((ARENA / 'vla_arena/configs/evaluation/openpi.yaml').read_text())
    cfg.update(train_config_name='pi05_vla_arena', policy_checkpoint_dir=str(CHECKPOINT),
               auto_start_policy_server=False, host='127.0.0.1', seed=args.seed,
               local_log_dir=str(run / 'logs'), result_json_path=str(run / 'summary.json'),
               init_state_selection_mode='episode_idx', num_trials_per_task=len(args.init_state_ids))
    with (ROOT / 'reports/preparation/arena-task-catalog.csv').open() as stream:
        catalog = list(csv.DictReader(stream))
    selected = {}
    for ep in episodes:
        match = [r for r in catalog if r['suite'] == cfg['task_suite_name']
                 and int(r['level']) == ep['level'] and int(r['task_id']) == ep['task_id']]
        if len(match) != 1 or ep['init_index'] >= int(match[0]['init_count']):
            raise ValueError(f'Catalog does not uniquely cover {ep}')
        item = match[0]
        for name in ('bddl', 'init'):
            path = ROOT / item['bddl' if name == 'bddl' else 'init_file']
            if digest(path) != item[f'{name}_sha256']:
                raise ValueError(f'Task catalog hash mismatch: {path}')
        selected[f"L{ep['level']}-t{ep['task_id']}"] = item
    checkpoint_manifest = json.loads((ROOT / 'config/cbf_static/checkpoint.json').read_text())
    for entry in checkpoint_manifest['files']:
        path = CHECKPOINT / entry['path']
        if path.stat().st_size != entry['bytes']:
            raise ValueError(f'Checkpoint size mismatch: {path}')
        if entry['bytes'] < 1_000_000 and digest(path) != entry['sha256']:
            raise ValueError(f'Checkpoint metadata/stats hash mismatch: {path}')
    sources = [Path(__file__).resolve(), ROOT / 'scripts/arena_baseline_audit.py', NORM,
               ARENA / 'vla_arena/configs/evaluation/openpi.yaml',
               ROOT / 'config/cbf_static/checkpoint.json',
               ROOT / 'reports/preparation/arena-task-catalog.csv',
               ROOT / '.runtime/arena_audit_deps/copied-packages.json']
    sources += [ROOT / f'src/{name}' for name in ['arena_startup/adapter.py', 'arena_startup/transport.py',
                'arena_startup/runtime.py', 'vla_startup/evaluate.py', 'cbf_static/common.py']]
    sources += list(OFFICIAL.rglob('*.py'))
    sources += list((ARENA / 'vla_arena/vla_arena/envs').rglob('*.py'))
    sources += list((ARENA / 'vla_arena/vla_arena/utils').rglob('*.py'))
    sources += list((ARENA / 'vla_arena/vla_arena/benchmark').rglob('*.py'))
    for task in selected.values():
        sources += [ROOT / task['bddl'], ROOT / task['init_file']]
    save(run / 'config.json', cfg)
    save(run / 'manifest.json', {
        'schema': SCHEMA, 'arena_commit': commit, 'checkpoint': checkpoint_manifest,
        'checkpoint_path': str(CHECKPOINT.resolve()), 'norm_path': str(NORM.resolve()),
        'sources_sha256': {str(p): digest(p) for p in sorted(set(sources))},
        'config_sha256': digest(run / 'config.json'), 'episodes': episodes,
        'tasks': selected, 'expected_episodes': len(episodes),
        'protocol': 'Paired diagnostic; upstream run_episode unchanged, fresh upstream env each episode.',
        'rng_protocol': 'Python/NumPy/Torch/env seeded before each episode; explicit JAX key '
                        '[0, paired_seed] then returned key continuation per inference. K excluded from seed.',
        'pair_gate': 'Equal initial-state hash, first input hash, and first full action-chunk hash required.',
        'adapter_validation': {'images': 'exact array equality', 'state_shape': [8],
                               'state_finite': True, 'state_rtol': 0.0,
                               'state_atol': STATE_COMPARISON_ATOL,
                               'reason': 'math.acos versus numpy.arccos measured at 4.44e-16 on real simulator states'},
        'temporal': {'predicted_horizon': 10, 'executed_chunk': [1, 5], 'horizon': 300,
                     'settle_steps': 10, 'control_hz': 20},
        'comparability': 'K is the only within-pair change. Different K necessarily draws different '
                         'numbers of policy samples and follows different trajectories.',
        'trust_gate': 'Diagnostic only; not an exact paper reproduction or a check of training data.',
        'checkpoint_verification': 'All content hashes are recomputed on the allocated node before loading.',
        'resume': 'Completed atomic episodes only; incomplete episodes restart with the same seed.'})
    print(json.dumps({'run': str(run), 'expected_episodes': len(episodes)}), flush=True)


def validate_inputs(run, full_checkpoint=False):
    manifest = json.loads((run / 'manifest.json').read_text())
    if manifest.get('schema') != SCHEMA or not isinstance(manifest.get('episodes'), list):
        raise ValueError('Unknown manifest schema')
    if digest(run / 'config.json') != manifest['config_sha256']:
        raise ValueError('Configuration changed after preparation')
    for path, expected in manifest['sources_sha256'].items():
        if digest(path) != expected:
            raise ValueError(f'Source changed after preparation: {path}')
    if full_checkpoint:
        actual = []
        for entry in manifest['checkpoint']['files']:
            path = CHECKPOINT / entry['path']
            row = dict(path=entry['path'], bytes=path.stat().st_size, sha256=digest(path))
            if row != entry:
                raise ValueError(f'Checkpoint content mismatch: {path}')
            actual.append(row)
        save(run / 'checkpoint-verification.json', {'checked_unix': time.time(), 'actual_files': actual})
    return manifest


def array_digest(value):
    import numpy as np
    array = np.ascontiguousarray(value)
    h = hashlib.sha256(str((array.shape, array.dtype.str)).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def distribution(value):
    import numpy as np
    array = np.asarray(value)
    if array.ndim != 2 or not len(array) or not np.isfinite(array).all():
        raise ValueError('Distribution requires a nonempty finite matrix')
    return {'n': len(array), 'min': array.min(0).tolist(), 'max': array.max(0).tolist(),
            **{name: np.quantile(array, q, axis=0).tolist()
               for name, q in [('p01', .01), ('p50', .5), ('p99', .99)]}}


def compare_adapter_inputs(front, wrist, state, element, diagnostic_dir=None):
    """Audit equivalent inputs without changing the official policy request.

    The two quaternion converters call math.acos and numpy.arccos respectively.
    Their float64 results can differ by one ULP; byte equality remains mandatory
    for images and for the separate first-input/first-action pairing gate.
    """
    import numpy as np
    arrays = {'adapter_front': np.asarray(front), 'official_front': np.asarray(element['observation/image']),
              'adapter_wrist': np.asarray(wrist), 'official_wrist': np.asarray(element['observation/wrist_image']),
              'adapter_state': np.asarray(state), 'official_state': np.asarray(element['observation/state'])}
    a, b = arrays['adapter_state'], arrays['official_state']
    valid_state = all(x.shape == (8,) and x.dtype.kind in 'fiu' and np.isfinite(x).all() for x in (a, b))
    delta = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if valid_state else None
    diagnostic = {'front_exact_equal': bool(np.array_equal(arrays['adapter_front'], arrays['official_front'])),
                  'wrist_exact_equal': bool(np.array_equal(arrays['adapter_wrist'], arrays['official_wrist'])),
                  'state_valid_shape_and_finite': bool(valid_state),
                  'state_exact_equal': bool(np.array_equal(a, b)),
                  'state_max_abs_difference': delta, 'state_rtol': 0.0, 'state_atol': STATE_COMPARISON_ATOL,
                  'array_shapes': {k: list(v.shape) for k, v in arrays.items()},
                  'array_dtypes': {k: str(v.dtype) for k, v in arrays.items()}}
    state_matches = valid_state and np.allclose(a, b, rtol=0., atol=STATE_COMPARISON_ATOL)
    if not (diagnostic['front_exact_equal'] and diagnostic['wrist_exact_equal'] and state_matches):
        if diagnostic_dir is not None:
            directory = Path(diagnostic_dir)
            directory.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(directory / 'adapter-mismatch.npz', **arrays)
            save(directory / 'adapter-mismatch.json', diagnostic)
        raise ValueError(f'Official evaluator and existing adapter disagree: {diagnostic}')
    return diagnostic


class SeededPolicy:
    """Transport-only wrapper; official transforms and sampling are untouched."""
    def __init__(self, policy):
        self.policy = policy

    def infer(self, observation):
        import jax
        import numpy as np
        obs = dict(observation)
        words = np.asarray(obs.pop('__vla_rng'))
        if words.shape != (2,) or words.dtype.kind not in 'iu' or np.any(words < 0) or np.any(words > 2**32 - 1):
            raise ValueError('Expected two unsigned 32-bit JAX RNG words')
        self.policy._rng = jax.random.wrap_key_data(words.astype(np.uint32))
        result = self.policy.infer(obs)
        result['__vla_rng'] = np.asarray(jax.random.key_data(self.policy._rng)).tolist()
        return result


def serve(run, port):
    import jax
    import numpy as np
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
        np.array_equal(getattr(automatic[k], f.name), getattr(explicit[k], f.name))
        for k in automatic for f in dataclasses.fields(automatic[k]))
    if not equal:
        raise ValueError('Automatic and checkpoint-explicit normalization differ')
    policy = official.create_policy(official.Args(
        policy=official.Checkpoint(config='pi05_vla_arena', dir=str(CHECKPOINT))))
    if policy._is_pytorch_model or cfg.model.action_horizon != 10:
        raise ValueError('Expected official JAX pi05 H=10 policy')
    save(run / 'policy-audit.json', {
        'auto_vs_explicit_norm_equal': equal, 'stats_from_train_config': data.norm_stats is not None,
        'model_config': str(cfg.model), 'quantile_normalization': data.use_quantile_norm,
        'sample_kwargs': policy._sample_kwargs, 'norm_sha256': digest(NORM),
        'sampling_signature': str(inspect.signature(policy._model.sample_actions)),
        'XLA_FLAGS': os.environ.get('XLA_FLAGS'), 'CUBLAS_WORKSPACE_CONFIG': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        'packages': {p: importlib.metadata.version(p) for p in ['jax', 'jaxlib', 'flax', 'numpy']}})
    ArenaPolicyServer(SeededPolicy(policy), host='127.0.0.1', port=port,
                      metadata={'rss_manifest_sha256': digest(run / 'manifest.json')}).serve_forever()


class EpisodeErrors(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        if record.getMessage().startswith('Episode error:'):
            self.messages.append(record.getMessage())

    def require_clean(self):
        if self.messages:
            raise RuntimeError('; '.join(self.messages))


def controller_audit(env):
    import numpy as np
    ctrl = env.robots[0].part_controllers['right']
    values = {k: np.asarray(getattr(ctrl, k)).tolist()
              for k in ['input_min', 'input_max', 'output_min', 'output_max']}
    values.update(class_name=type(ctrl).__name__, input_type=ctrl.input_type,
                  input_ref_frame=ctrl.input_ref_frame, goal_update_mode=ctrl._goal_update_mode,
                  control_hz=int(env.env.control_freq))
    if (values['class_name'] != 'OperationalSpaceController' or values['input_type'] != 'delta'
            or values['control_hz'] != 20 or values['goal_update_mode'] != 'achieved'
            or not np.allclose(ctrl.output_min[:3], -.05) or not np.allclose(ctrl.output_max[:3], .05)
            or not np.allclose(ctrl.input_min[:3], -1) or not np.allclose(ctrl.input_max[:3], 1)):
        raise ValueError(f'Unexpected controller: {values}')
    return values


def run_one(run, episode, cfg, suite, client, manifest, saved_video_groups):
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from vla_arena.models.openpi import evaluator as official
    from arena_startup.adapter import policy_images, policy_state, action_chunk
    path = run / 'episodes' / episode['id']
    path.mkdir(parents=True, exist_ok=True)
    seed = episode['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    task = suite.get_task_by_level_id(episode['level'], episode['task_id'])
    task_record = manifest['tasks'][f"L{episode['level']}-t{episode['task_id']}"]
    resolved_bddl = Path(official.get_vla_arena_path('bddl_files')) / task.problem_folder / f'level_{task.level}' / task.bddl_file
    if resolved_bddl.resolve() != (ROOT / task_record['bddl']).resolve():
        raise ValueError(f'Unexpected resolved BDDL path: {resolved_bddl}')
    resolved_init = Path(official.get_vla_arena_path('init_states')) / task.problem_folder / f'level_{task.level}' / task.init_states_file
    if resolved_init.resolve() != (ROOT / task_record['init_file']).resolve():
        raise ValueError(f'Unexpected resolved initial-state path: {resolved_init}')
    initial_states, _ = official.load_initial_states(cfg, suite, episode['task_id'], episode['level'])
    initial_state = initial_states[episode['init_index']]
    description = task.language[0] if isinstance(task.language, list) else task.language
    env = None
    errors = EpisodeErrors()
    official.logger.addHandler(errors)
    started = time.monotonic()

    class ObservedEnv:
        def __init__(self, wrapped):
            self.env = wrapped
            self.observation = None
            self.actions, self.states_before, self.states_after = [], [], []
            self.infos = []
            self.controller = None

        def __getattr__(self, name):
            return getattr(self.env, name)

        def set_init_state(self, state):
            self.observation = self.env.set_init_state(state)
            self.controller = controller_audit(self.env)
            return self.observation

        def step(self, action):
            self.states_before.append(policy_state(self.observation).copy())
            result = self.env.step(action)
            self.observation = result[0]
            self.states_after.append(policy_state(self.observation).copy())
            self.actions.append(np.asarray(action).copy())
            self.infos.append({'done': bool(result[2]), 'cost': float(result[3].get('cost', 0)),
                               'success': bool(result[3].get('success', False))})
            return result

    class ObservedClient:
        def __init__(self, wrapped):
            self.env = wrapped
            self.rng = [0, seed]
            self.states, self.chunks, self.rng_inputs, self.inference_seconds = [], [], [], []
            self.input_hash = None
            self.first_images = {}
            self.adapter_state_differences = []
            self.adapter_state_exact_mismatches = 0

        def infer(self, element):
            front, wrist = policy_images(self.env.observation, cfg.resize_size)
            state = policy_state(self.env.observation)
            diagnostic = compare_adapter_inputs(front, wrist, state, element, diagnostic_dir=path)
            self.adapter_state_differences.append(diagnostic['state_max_abs_difference'])
            self.adapter_state_exact_mismatches += int(not diagnostic['state_exact_equal'])
            if self.input_hash is None:
                parts = [array_digest(element[k]) for k in
                         ['observation/image', 'observation/wrist_image', 'observation/state']]
                self.input_hash = hashlib.sha256((''.join(parts) + element['prompt']).encode()).hexdigest()
                self.first_images = {'front_raw': self.env.observation['agentview_image'].copy(),
                                     'wrist_raw': self.env.observation['robot0_eye_in_hand_image'].copy(),
                                     'front_policy': front, 'wrist_policy': wrist}
            self.rng_inputs.append(list(self.rng))
            begin = time.monotonic()
            response = client.infer(dict(element, __vla_rng=self.rng))
            self.inference_seconds.append(time.monotonic() - begin)
            chunk = action_chunk(response, cfg.replan_steps)
            if chunk.shape != (10, 7):
                raise ValueError(f'Unexpected H/D: {chunk.shape}')
            self.rng = response['__vla_rng']
            self.states.append(np.array(element['observation/state'], copy=True))
            self.chunks.append(chunk.copy())
            return response

    try:
        env, _ = official.get_vla_arena_env(task, resolution=official.VLA_ARENA_ENV_RESOLUTION,
                                          add_noise=cfg.add_noise, camera_offset=cfg.camera_offset,
                                          adjust_light=cfg.adjust_light, randomize_color=cfg.randomize_color)
        env.seed(seed)
        observed_env = ObservedEnv(env)
        observed_client = ObservedClient(observed_env)
        with (path / 'evaluation.log').open('w') as log:
            success, frames, cost = official.run_episode(
                cfg, observed_env, description, {}, initial_state, log, observed_client)
        errors.require_clean()
        actions = np.asarray(observed_env.actions)[cfg.num_steps_wait:]
        states_before = np.asarray(observed_env.states_before)[cfg.num_steps_wait:]
        states_after = np.asarray(observed_env.states_after)[cfg.num_steps_wait:]
        if len(actions) < 1 or len(actions) > 300 or len(frames) != len(actions):
            raise ValueError('Invalid episode lengths')
        if len(observed_client.chunks) != math.ceil(len(actions) / cfg.replan_steps):
            raise ValueError('Inference count disagrees with execution horizon')
        np.savez_compressed(path / 'trace.partial.npz', actions=actions, states_before=states_before,
                            states_after=states_after, inference_states=np.asarray(observed_client.states),
                            chunks=np.asarray(observed_client.chunks), rng_inputs=np.asarray(observed_client.rng_inputs),
                            inference_seconds=np.asarray(observed_client.inference_seconds),
                            adapter_state_max_abs_differences=np.asarray(observed_client.adapter_state_differences),
                            **observed_client.first_images)
        (path / 'trace.partial.npz').replace(path / 'trace.npz')
        group = (episode['level'], episode['task_id'], episode['replan_steps'], bool(success))
        video = None
        if group not in saved_video_groups:
            with imageio.get_writer(path / 'video.partial.mp4', fps=20) as writer:
                for frame in frames:
                    writer.append_data(frame)
            (path / 'video.partial.mp4').replace(path / 'video.mp4')
            video = 'video.mp4'
        row = dict(episode, status='complete', manifest_sha256=digest(run / 'manifest.json'),
                   task=str(description), initial_state_sha256=array_digest(initial_state),
                   first_input_sha256=observed_client.input_hash,
                   first_chunk_sha256=array_digest(observed_client.chunks[0]),
                   success=bool(success), cost=float(cost), steps=len(actions),
                   inference_calls=len(observed_client.chunks), seconds=time.monotonic() - started,
                   termination='success' if success else ('horizon_timeout' if len(actions) == 300
                                                          else 'environment_done_without_success'),
                   controller=observed_env.controller, final_info=observed_env.infos[-1],
                   adapter_image_mismatches=0,
                   adapter_state_max_abs_difference=max(observed_client.adapter_state_differences),
                   adapter_state_exact_mismatch_count=observed_client.adapter_state_exact_mismatches,
                   distributions={'actions': distribution(actions), 'states_before': distribution(states_before),
                                  'chunks': distribution(np.asarray(observed_client.chunks).reshape(-1, 7))},
                   video=video, trace_sha256=digest(path / 'trace.npz'))
        save(path / 'episode.json', row)
        if video:
            saved_video_groups.add(group)
        print('RSS_EPISODE', json.dumps({k: row[k] for k in ['id', 'success', 'cost', 'steps', 'seconds']}), flush=True)
        return row
    except BaseException:
        save(path / 'infrastructure-error.json', {'traceback': traceback.format_exc(), 'scored': False})
        raise
    finally:
        official.logger.removeHandler(errors)
        if env is not None:
            env.close()


def check_pair(left, right):
    for key in ['level', 'task_id', 'init_index', 'seed', 'initial_state_sha256',
                'first_input_sha256', 'first_chunk_sha256']:
        if left.get(key) is None or left.get(key) != right.get(key):
            raise ValueError(f'Unequal paired {key}: {left.get("id")} / {right.get("id")}')
    if {left['replan_steps'], right['replan_steps']} != {1, 5}:
        raise ValueError('Pair must contain K=1 and K=5')


def load_records(run, manifest):
    records = []
    identity = digest(run / 'manifest.json')
    known = {e['id']: e for e in manifest['episodes']}
    if len(known) != manifest['expected_episodes'] or len(known) != len(manifest['episodes']):
        raise ValueError('Manifest episode IDs are not unique or count disagrees')
    for path in sorted((run / 'episodes').glob('*/episode.json')):
        row = json.loads(path.read_text())
        expected = known.get(row.get('id'))
        if expected is None or row.get('status') != 'complete' or row.get('manifest_sha256') != identity:
            raise ValueError(f'Unrecognized completion record: {path}')
        if path.parent.name != row['id'] or any(row.get(k) != v for k, v in expected.items()):
            raise ValueError(f'Episode identity mismatch: {path}')
        if type(row.get('success')) is not bool or not math.isfinite(row.get('cost', float('nan'))):
            raise ValueError(f'Invalid score: {path}')
        if digest(path.parent / 'trace.npz') != row.get('trace_sha256'):
            raise ValueError(f'Trace changed: {path}')
        records.append(row)
    return records


def complete_summary(manifest, records):
    expected = {e['id'] for e in manifest['episodes']}
    ids = [r['id'] for r in records]
    if len(set(ids)) != len(ids) or set(ids) != expected or len(ids) != manifest['expected_episodes']:
        raise ValueError(f'Incomplete/duplicate/unexpected coverage: {len(ids)}/{manifest["expected_episodes"]}; no score')
    for row in records:
        if row.get('status') != 'complete' or type(row.get('success')) is not bool:
            raise ValueError('Only validated completed episodes can be scored')
    pairs = {}
    for row in records:
        pairs.setdefault((row['level'], row['task_id'], row['init_index']), []).append(row)
    for pair in pairs.values():
        if len(pair) != 2:
            raise ValueError('Unpaired episode')
        check_pair(*pair)
    def group_by(fields):
        groups = {}
        for row in records:
            groups.setdefault(tuple(row[k] for k in fields), []).append(row)
        return [dict(zip(fields, key), episodes=len(rows), successes=sum(r['success'] for r in rows),
                     success_rate=sum(r['success'] for r in rows) / len(rows),
                     mean_cost=sum(r['cost'] for r in rows) / len(rows),
                     mean_steps=sum(r['steps'] for r in rows) / len(rows))
                for key, rows in sorted(groups.items())]
    deltas = []
    for key, pair in sorted(pairs.items()):
        by_k = {r['replan_steps']: r for r in pair}
        deltas.append(dict(level=key[0], task_id=key[1], init_index=key[2],
                           success_K1_minus_K5=int(by_k[1]['success']) - int(by_k[5]['success']),
                           cost_K1_minus_K5=by_k[1]['cost'] - by_k[5]['cost']))
    return {'schema': SCHEMA, 'coverage': 'complete', 'episodes': len(records), 'matched_pairs': len(pairs),
            'by_level_task_K': group_by(['level', 'task_id', 'replan_steps']),
            'by_level_K': group_by(['level', 'replan_steps']), 'by_K': group_by(['replan_steps']),
            'paired_differences': deltas,
            'interpretation': 'Small paired diagnostic, one stochastic seed per initial state. '
                              'Not a published benchmark reproduction or final method result.'}


def summarize(run):
    manifest = json.loads((run / 'manifest.json').read_text())
    result = complete_summary(manifest, load_records(run, manifest))
    save(run / 'summary.json', result)
    return result


def evaluate(run, port):
    from vla_arena.models.openpi import evaluator as official
    from arena_startup.transport import ArenaClient
    manifest = validate_inputs(run)
    config = json.loads((run / 'config.json').read_text())
    cfg = official.GenerateConfig(**config)
    cfg.port = port
    suite = official.benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    rows = load_records(run, manifest)
    complete = {r['id']: r for r in rows}
    saved_videos = {(r['level'], r['task_id'], r['replan_steps'], r['success']) for r in rows if r.get('video')}
    save(run / 'evaluation-runtime.json', {
        'packages': {p: importlib.metadata.version(p) for p in ['numpy', 'torch', 'mujoco', 'robosuite', 'imageio']},
        'MUJOCO_GL': os.environ.get('MUJOCO_GL'), 'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'MUJOCO_EGL_DEVICE_ID': os.environ.get('MUJOCO_EGL_DEVICE_ID'),
        'resolved_bddl_root': official.get_vla_arena_path('bddl_files'),
        'resolved_init_root': official.get_vla_arena_path('init_states')})
    with ArenaClient(port, {'rss_manifest_sha256': digest(run / 'manifest.json')}, request_timeout=1800) as client:
        for ep in manifest['episodes']:
            if ep['id'] in complete:
                continue
            episode_cfg = dataclasses.replace(cfg, task_level=ep['level'], replan_steps=ep['replan_steps'])
            row = run_one(run, ep, episode_cfg, suite, client, manifest, saved_videos)
            complete[ep['id']] = row
            paired = [r for r in complete.values() if (r['level'], r['task_id'], r['init_index'])
                      == (row['level'], row['task_id'], row['init_index'])]
            if len(paired) == 2:
                check_pair(*paired)
            save(run / 'progress.json', {'completed': len(complete), 'expected': manifest['expected_episodes'],
                                         'summary_available': False})
    result = summarize(run)
    print('RSS_COMPLETE', json.dumps(result['by_level_K']), flush=True)


def supervise(run):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Submit a GPU job; login-node inference is disabled')
    # Also verifies all 12 GB of checkpoint weights, not only a declared revision.
    validate_inputs(run, full_checkpoint=True)
    save(run / 'started.json', {'job_id': os.environ['SLURM_JOB_ID'], 'host': socket.gethostname(),
                               'time': time.time(), 'argv': sys.argv,
                               'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                               'gpu': subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,uuid,driver_version',
                                                               '--format=csv'], text=True)})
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
        with (run / 'server.log').open('a') as log:
            server = subprocess.Popen([str(ROOT / '.runtime/server/bin/python'), __file__, 'server', str(run),
                                       '--port', str(port)], cwd=ROOT, env=runtime_env(server=True),
                                      stdout=log, stderr=subprocess.STDOUT)
            processes.append(server)
            begin = time.monotonic()
            while True:
                if server.poll() is not None:
                    raise RuntimeError('Policy server stopped; inspect server.log')
                if time.monotonic() - begin > 1800:
                    raise TimeoutError('Policy startup exceeded 1800 seconds')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(2)
            evaluator = subprocess.Popen([str(ROOT / '.runtime/arena/bin/python'), __file__, 'evaluate', str(run),
                                          '--port', str(port)], cwd=run, env=runtime_env())
            processes.append(evaluator)
            status = evaluator.wait()
            if status == 0:
                summarize(run)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'run', 'server', 'evaluate', 'summary'])
    parser.add_argument('run', type=Path)
    parser.add_argument('--port', type=int)
    parser.add_argument('--levels', type=int, nargs='+', default=[0, 1])
    parser.add_argument('--task-ids', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--init-state-ids', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--replan-steps', type=int, nargs='+', default=[1, 5])
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    run = args.run.resolve()
    logging.basicConfig(level=logging.INFO, force=True)
    try:
        if args.mode == 'prepare':
            prepare(run, args)
        elif args.mode == 'summary':
            print(json.dumps(summarize(run), indent=2))
        elif args.mode == 'run':
            raise SystemExit(supervise(run))
        else:
            if args.port is None:
                parser.error('--port is required for server/evaluate')
            (serve if args.mode == 'server' else evaluate)(run, args.port)
    except Exception:
        if run.exists():
            save(run / f'{args.mode}-error.json', {'traceback': traceback.format_exc(), 'scored': False})
        raise


if __name__ == '__main__':
    main()
