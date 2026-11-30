"""Full L0 state census with a freshly downloaded official pi05 checkpoint.

The pinned official episode loop and the previously audited observation recorder
are reused without modification. Each episode has an explicit independent RNG.
"""
import argparse
import csv
import dataclasses
import hashlib
import importlib.metadata
import json
import logging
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

import rss_baseline_audit as audit

ROOT = audit.ROOT
SCHEMA = 'rss-expanded-baseline-v1'
NORM_RELATIVE = 'assets/VLA_Arena_L0_L_lerobot_openpi/VLA_Arena/norm_stats.json'
REFERENCE = ROOT / 'runs/rss-baseline-paired-20261123-002/manifest.json'
EPISODE_CSV = ROOT / 'reports/rss-pilot-20261123/full-evaluation-episodes.csv'
FIXTURE = REFERENCE.parent / 'episodes/L0-t0-i000-K5'


def episode_plan(rows):
    expected = {(level, task, init) for level in range(3) for task in range(5) for init in range(50)}
    identities = [(int(r['level']), int(r['task_id']), int(r['init_index'])) for r in rows]
    if len(rows) != 750 or set(identities) != expected or len(set(identities)) != 750:
        raise ValueError('Formal episode CSV must cover exactly all 750 distinct identities')
    if any(int(r['repeat']) != 0 or not 0 <= int(r['seed']) < 2**32 for r in rows):
        raise ValueError('Unexpected repeat or RNG seed')
    selected = [r for r in rows if int(r['level']) == 0]
    # Interleave tasks so progress is representative without changing per-episode seeds.
    selected.sort(key=lambda r: (int(r['init_index']), int(r['task_id'])))
    return [dict(id=f"L0-t{r['task_id']}-i{int(r['init_index']):03d}-K5", level=0,
                 task_id=int(r['task_id']), init_index=int(r['init_index']), replan_steps=5,
                 seed=int(r['seed'])) for r in selected]


def validate_receipt(receipt, checkpoint):
    if receipt.get('passed') is not True:
        raise ValueError('Fresh HF provenance verification has not passed')
    if receipt.get('repo_id') != 'VLA-Arena/pi05-vla-arena-finetuned':
        raise ValueError('Unexpected HF repository')
    if receipt.get('revision') != '31bbab4bcdeee70c99797ef50c083d24f1def528':
        raise ValueError('Unexpected HF revision')
    if Path(receipt.get('fresh_snapshot_path', '')).resolve() != checkpoint.resolve():
        raise ValueError('Provenance receipt names a different checkpoint')
    if type(receipt.get('original_vs_fresh_equal')) is not bool:
        raise ValueError('Original/fresh file comparison must be explicit')
    files = receipt.get('files')
    if not isinstance(files, list) or not files or any(not isinstance(r, dict) or not {'path', 'bytes', 'sha256'} <= set(r) for r in files):
        raise ValueError('Unknown provenance file manifest schema')
    paths = [r['path'] for r in files]
    trusted = json.loads((ROOT / 'config/cbf_static/checkpoint.json').read_text())['files']
    trusted_paths = {r['path'] for r in trusted}
    if len(trusted) != 17 or len(trusted_paths) != 17:
        raise ValueError('Unrecognized trusted inference inventory')
    if len(paths) != 17 or len(set(paths)) != 17 or set(paths) != trusted_paths:
        raise ValueError('Incomplete or duplicate checkpoint manifest')
    remote_paths = receipt.get('remote_inference_paths')
    if remote_paths is not None and (not isinstance(remote_paths, list) or len(remote_paths) != 17 or set(remote_paths) != trusted_paths):
        raise ValueError('Remote inference inventory differs from trusted17-file inventory')
    remote_files = receipt.get('official_files')
    if remote_files is not None:
        if not isinstance(remote_files, list) or len(remote_files) != 17 or {r.get('path') for r in remote_files} != trusted_paths:
            raise ValueError('Official remote inventory differs from trusted17-file inventory')
        by_path = {r['path']: r for r in remote_files}
        for row in files:
            remote = by_path[row['path']]
            if row['bytes'] != remote['bytes']:
                raise ValueError('Fresh and official file sizes differ')
            if remote['digest_kind'] == 'sha256' and row['sha256'] != remote['digest']:
                raise ValueError('Fresh and official SHA256 differ')
            if remote['digest_kind'] == 'git_blob_sha1':
                data = (checkpoint / row['path']).read_bytes()
                blob_digest = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
                if len(data) != row['bytes'] or blob_digest != remote['digest']:
                    raise ValueError('Fresh and official Git blob SHA1 differ')
            if remote['digest_kind'] not in {'sha256', 'git_blob_sha1'}:
                raise ValueError('Unrecognized official digest type')
    for row in files:
        path = Path(row['path'])
        if path.is_absolute() or '..' in path.parts or not isinstance(row['bytes'], int) or row['bytes'] < 0:
            raise ValueError('Invalid checkpoint file identity')
        if len(row['sha256']) != 64 or any(c not in '0123456789abcdef' for c in row['sha256']):
            raise ValueError('Invalid checkpoint digest')
        if 'fresh_matches_official' in row and row['fresh_matches_official'] is not True:
            raise ValueError('A fresh file failed official digest verification')
    return [{k:r[k] for k in ['path','bytes','sha256']} for r in files]


def inspect_states(tasks):
    import numpy as np
    import torch
    result = {}
    for key, task in sorted(tasks.items()):
        path = ROOT / task['init_file']
        states = np.asarray(torch.load(path, map_location='cpu', weights_only=False))
        if states.ndim != 2 or states.shape[0] != 50 or not np.isfinite(states).all():
            raise ValueError(f'Expected 50 finite initial-state vectors: {path}')
        hashes = [audit.array_digest(state) for state in states]
        if len(set(hashes)) != 50:
            raise ValueError(f'Duplicate state payloads: {path}')
        result[key] = {'shape': list(states.shape), 'dtype': str(states.dtype),
                       'unique_states': 50, 'state_sha256': hashes,
                       'init_file_sha256': audit.digest(path)}
    return result


def prepare(run, checkpoint, receipt_path):
    if run.exists():
        raise FileExistsError(f'Use a fresh run directory: {run}')
    checkpoint, receipt_path = checkpoint.resolve(), receipt_path.resolve()
    receipt = json.loads(receipt_path.read_text())
    files = validate_receipt(receipt, checkpoint)
    reference = json.loads(REFERENCE.read_text())
    # All inherited source identities are rechecked; none are silently refreshed.
    for name, expected in reference['sources_sha256'].items():
        if audit.digest(Path(name)) != expected:
            raise ValueError(f'Previously audited source changed: {name}')
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=audit.ARENA, text=True).strip() != audit.COMMIT:
        raise ValueError('Unexpected Arena checkout')
    rows = list(csv.DictReader(EPISODE_CSV.open()))
    episodes = episode_plan(rows)
    tasks = {key: value for key, value in reference['tasks'].items() if key.startswith('L0-')}
    if set(tasks) != {f'L0-t{task}' for task in range(5)}:
        raise ValueError('Missing task catalog coverage')
    for row in rows:
        if int(row['level']) != 0:
            continue
        task = tasks[f"L0-t{row['task_id']}"]
        for key in ['bddl', 'bddl_sha256', 'init_file', 'init_sha256']:
            if row[key] != task[key]:
                raise ValueError(f'Formal plan and task catalog disagree: {key}')
    states = inspect_states(tasks)
    for key, record in states.items():
        if record['init_file_sha256'] != tasks[key]['init_sha256']:
            raise ValueError('Initial-state asset changed')
    cfg = json.loads((REFERENCE.parent / 'config.json').read_text())
    cfg.update(policy_checkpoint_dir=str(checkpoint), task_level=0, replan_steps=5,
               num_trials_per_task=50, init_state_selection_mode='episode_idx',
               local_log_dir=str(run / 'logs'), result_json_path=str(run / 'summary.json'))
    sources = dict(reference['sources_sha256'])
    for path in [Path(__file__).resolve(), ROOT / 'tests/test_rss_expanded_baseline.py', REFERENCE,
                 EPISODE_CSV, receipt_path, checkpoint / NORM_RELATIVE,
                 FIXTURE / 'trace.npz', FIXTURE / 'episode.json']:
        sources[str(path)] = audit.digest(path)
    audit.save(run / 'config.json', cfg)
    audit.save(run / 'manifest.json', {
        'schema': SCHEMA, 'arena_commit': audit.COMMIT, 'sources_sha256': sources,
        'config_sha256': audit.digest(run / 'config.json'), 'checkpoint_path': str(checkpoint),
        'checkpoint': {'repo': receipt['repo_id'], 'revision': receipt['revision'], 'files': files},
        'provenance_receipt': str(receipt_path), 'norm_path': str(checkpoint / NORM_RELATIVE),
        'original_vs_fresh_equal': receipt['original_vs_fresh_equal'],
        'clean_load_fixture': str(FIXTURE),
        'expected_episodes': 250, 'episodes': episodes, 'tasks': tasks, 'states': states,
        'protocol': 'All 50 distinct L0 states of each of 5 tasks once; unchanged official run_episode; fresh env per episode.',
        'rng_protocol': 'Formal 750-episode CSV seeds; Python/NumPy/Torch/env reset per episode; JAX key [0,seed] with explicit continuation.',
        'temporal': {'predicted_horizon': 10, 'executed_chunk': 5, 'control_steps': 300, 'settle_steps': 10, 'control_hz': 20},
        'adapter_validation': reference['adapter_validation'],
        'official_default_difference': 'Unique states 0..49 and per-episode RNG, versus YAML first-state repeated10 and global RNG; not an exact paper reproduction.',
        'resume': 'Atomic completed episodes with exact manifest identity, state payload hash, and trace hash; incomplete episodes restart.',
        'summary_rule': 'Require all250 identities and finite valid outcomes. Infrastructure errors never enter denominator; no success-rate threshold.',
        'videos': 'First success and first failure per task; every episode keeps action/state/inference traces.',
    })
    print(json.dumps({'run': str(run), 'episodes': 250, 'checkpoint': str(checkpoint)}), flush=True)


def validate_inputs(run, full_checkpoint=False):
    manifest = json.loads((run / 'manifest.json').read_text())
    if manifest.get('schema') != SCHEMA or manifest.get('expected_episodes') != 250:
        raise ValueError('Unknown full-state manifest')
    expected = episode_plan(list(csv.DictReader(EPISODE_CSV.open())))
    if manifest['episodes'] != expected:
        raise ValueError('Episode plan changed')
    if audit.digest(run / 'config.json') != manifest['config_sha256']:
        raise ValueError('Configuration changed')
    for name, expected_hash in manifest['sources_sha256'].items():
        if audit.digest(Path(name)) != expected_hash:
            raise ValueError(f'Source changed: {name}')
    checkpoint = Path(manifest['checkpoint_path'])
    receipt = json.loads(Path(manifest['provenance_receipt']).read_text())
    if validate_receipt(receipt, checkpoint) != manifest['checkpoint']['files']:
        raise ValueError('Checkpoint manifest changed')
    if full_checkpoint:
        actual = []
        for row in manifest['checkpoint']['files']:
            path = checkpoint / row['path']
            measured = dict(path=row['path'], bytes=path.stat().st_size, sha256=audit.digest(path))
            if measured != row:
                raise ValueError(f'Fresh checkpoint bytes changed: {path}')
            actual.append(measured)
        if inspect_states(manifest['tasks']) != manifest['states']:
            raise ValueError('Initial-state payload audit changed')
        audit.save(run / 'checkpoint-verification.json', {'checked_unix': time.time(), 'files': actual,
                                                         'all250_initial_state_payloads_verified': True})
    audit.CHECKPOINT = checkpoint
    audit.NORM = checkpoint / NORM_RELATIVE
    return manifest


def load_records(run, manifest):
    rows = audit.load_records(run, manifest)
    for row in rows:
        hashes = manifest['states'][f"L0-t{row['task_id']}"]['state_sha256']
        if row['initial_state_sha256'] != hashes[row['init_index']]:
            raise ValueError('Recorded initial-state payload differs from audited manifest')
        if not 1 <= row['steps'] <= 300 or row['inference_calls'] != math.ceil(row['steps'] / 5):
            raise ValueError('Invalid temporal record')
        if row['adapter_image_mismatches'] != 0 or not math.isfinite(row['adapter_state_max_abs_difference']) or row['adapter_state_max_abs_difference'] > audit.STATE_COMPARISON_ATOL:
            raise ValueError('Adapter validation failed')
    return rows


def wilson(successes, count):
    if not 0 <= successes <= count or count <= 0:
        raise ValueError('Invalid binomial counts')
    z = 1.959963984540054
    p = successes / count
    denominator = 1 + z*z/count
    center = (p + z*z/(2*count))/denominator
    half = z * math.sqrt(p*(1-p)/count + z*z/(4*count*count))/denominator
    return [max(0., center-half), min(1., center+half)]


def complete_summary(manifest, rows):
    expected = {e['id'] for e in manifest['episodes']}
    if len(rows) != 250 or len(expected) != 250 or {r['id'] for r in rows} != expected:
        raise ValueError('Incomplete, duplicate, or unexpected coverage; no benchmark score')
    if any(r.get('status') != 'complete' or type(r.get('success')) is not bool for r in rows):
        raise ValueError('Only validated complete outcomes may be scored')
    def metrics(group):
        n, wins = len(group), sum(r['success'] for r in group)
        return dict(episodes=n, successes=wins, failures=n-wins, success_rate=wins/n,
                    wilson95=wilson(wins, n), mean_cost=sum(r['cost'] for r in group)/n,
                    mean_steps=sum(r['steps'] for r in group)/n,
                    timeout_failures=sum(not r['success'] and r['termination']=='horizon_timeout' for r in group))
    groups = []
    for task in range(5):
        group = [r for r in rows if r['task_id'] == task]
        if len(group) != 50 or {r['init_index'] for r in group} != set(range(50)):
            raise ValueError('Per-task state coverage incomplete')
        groups.append(dict(task_id=task, task=group[0]['task'], **metrics(group)))
    return {'schema': SCHEMA, 'coverage': 'complete', 'overall': metrics(rows), 'by_task': groups,
            'failures': [{k:r[k] for k in ['id','task_id','init_index','seed','termination','steps','cost','final_info','video']} for r in rows if not r['success']],
            'interval_interpretation': 'Descriptive Wilson binomial95% intervals; fixed census of250 released states and one stochastic policy seed per state, not repeated-seed uncertainty.',
            'interpretation': 'Raw official pi05 on fresh verified weights, unique-state protocol. Does not by itself reproduce a paper table with different suites, seeds, or initial-state selection.'}


def summarize(run):
    manifest = validate_inputs(run)
    result = complete_summary(manifest, load_records(run, manifest))
    audit.save(run / 'summary.json', result)
    return result


def record_imports(run, role):
    """Record already imported modules only; never import an alternate implementation."""
    suffixes = ['openpi.models.pi0', 'openpi.models.pi0_config', 'openpi.transforms',
                'openpi.policies.policy', 'openpi.policies.policy_config',
                'openpi.models.tokenizer', 'openpi.training.config',
                'openpi.evaluator', 'openpi.scripts.serve_policy', 'image_tools']
    manifest = json.loads((run / 'manifest.json').read_text())
    entries = []
    for name, module in sorted(list(sys.modules.items())):
        if module is None or not any(name == suffix or name.endswith('.'+suffix) for suffix in suffixes):
            continue
        raw_path = getattr(module, '__file__', None)
        path = Path(raw_path).resolve() if raw_path else None
        digest = audit.digest(path) if path and path.is_file() else None
        expected = manifest['sources_sha256'].get(str(path))
        entries.append({'module': name, '__file__': raw_path, 'resolved_file': str(path) if path else None,
                        'sha256': digest, 'path_in_frozen_sources': expected is not None,
                        'matches_frozen_source': digest == expected if expected is not None else None})
    audit.save(run / f'{role}-import-provenance.json', {'role': role, 'pid': os.getpid(),
                'recorded_unix': time.time(), 'sys_executable': sys.executable,
                'sys_path': sys.path, 'modules': entries,
                'unloaded_suffixes': [s for s in suffixes if not any(e['module']==s or e['module'].endswith('.'+s) for e in entries)]})


def serve(run, port):
    # The existing factory writes policy-audit only after create_policy completes.
    # Observe that metadata write to capture actual imported module objects before
    # serving requests, without replacing or importing any policy implementation.
    original_save = audit.save
    def observed_save(path, value):
        original_save(path, value)
        if Path(path) == run / 'policy-audit.json':
            record_imports(run, 'server')
    audit.save = observed_save
    try:
        audit.serve(run, port)
    finally:
        audit.save = original_save


def clean_load_probe(run, manifest, client):
    import numpy as np
    fixture = Path(manifest['clean_load_fixture'])
    row = json.loads((fixture / 'episode.json').read_text())
    with np.load(fixture / 'trace.npz') as trace:
        request = {'observation/image': trace['front_policy'],
                   'observation/wrist_image': trace['wrist_policy'],
                   'observation/state': trace['inference_states'][0],
                   'prompt': row['task'], '__vla_rng': trace['rng_inputs'][0].tolist()}
        expected = trace['chunks'][0].copy()
        expected_rng = trace['rng_inputs'][1].tolist()
        response = client.infer(request)
    actual = np.asarray(response['actions'])
    same_shape = actual.shape == expected.shape == (10, 7)
    finite = bool(np.isfinite(actual).all())
    exact = bool(same_shape and np.array_equal(actual, expected))
    result = {'fixture': str(fixture), 'fresh_checkpoint': manifest['checkpoint_path'],
              'original_vs_fresh_files_equal': manifest['original_vs_fresh_equal'],
              'actions_exact_equal': exact, 'actual_shape': list(actual.shape),
              'actual_finite': finite, 'rng_equal': response['__vla_rng'] == expected_rng,
              'max_abs_action_difference': float(np.max(np.abs(actual-expected))) if same_shape and finite else None,
              'expected_chunk_sha256': audit.array_digest(expected), 'actual_chunk_sha256': audit.array_digest(actual),
              'scored_episode': False, 'episode_rng_is_reset_after_probe': True}
    audit.save(run / 'fresh-load-probe.json', result)
    if not same_shape or not finite or not result['rng_equal']:
        raise ValueError(f'Invalid clean-load inference: {result}')
    if manifest['original_vs_fresh_equal'] and not exact:
        np.savez_compressed(run / 'fresh-load-difference.npz', original=expected, fresh=actual)
        raise ValueError('Identical checkpoint bytes produced different actions for the captured input/RNG')
    print('RSS_FRESH_LOAD_PROBE', json.dumps(result), flush=True)


def evaluate(run, port):
    from vla_arena.models.openpi import evaluator as official
    from arena_startup.transport import ArenaClient
    manifest = validate_inputs(run)
    record_imports(run, 'evaluator')
    cfg = official.GenerateConfig(**json.loads((run / 'config.json').read_text()))
    cfg.port = port
    suite = official.benchmark.get_benchmark_dict()[cfg.task_suite_name]()
    rows = load_records(run, manifest)
    completed = {r['id'] for r in rows}
    videos = {(r['level'], r['task_id'], r['replan_steps'], r['success']) for r in rows if r.get('video')}
    audit.save(run / 'evaluation-runtime.json', {'packages': {p:importlib.metadata.version(p) for p in ['numpy','torch','mujoco','robosuite']},
               'MUJOCO_GL': os.environ.get('MUJOCO_GL'), 'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
               'checkpoint_path': manifest['checkpoint_path'], 'upstream_loop': str(audit.OFFICIAL / 'evaluator.py')})
    begin, original_count = time.monotonic(), len(rows)
    with ArenaClient(port, {'rss_manifest_sha256': audit.digest(run / 'manifest.json')}, request_timeout=1800) as client:
        clean_load_probe(run, manifest, client)
        for episode in manifest['episodes']:
            if episode['id'] in completed:
                continue
            row = audit.run_one(run, episode, cfg, suite, client, manifest, videos)
            if row['initial_state_sha256'] != manifest['states'][f"L0-t{row['task_id']}"]['state_sha256'][row['init_index']]:
                raise ValueError('Actual initial-state payload differs from manifest')
            rows.append(row)
            elapsed = time.monotonic()-begin
            rate = (len(rows)-original_count)/elapsed
            audit.save(run / 'progress.json', {'completed': len(rows), 'expected': 250, 'summary_available': False,
                       'elapsed_seconds': elapsed, 'episodes_per_minute': rate*60,
                       'eta_seconds': (250-len(rows))/rate, 'latest_episode': row['id'], 'updated_unix': time.time()})
    result = summarize(run)
    print('RSS_EXPANDED_COMPLETE', json.dumps(result['overall']), flush=True)


def supervise(run):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Allocated GPU job required')
    manifest = validate_inputs(run, full_checkpoint=True)
    audit.save(run / 'started.json', {'time': time.time(), 'job_id': os.environ['SLURM_JOB_ID'],
               'step_id': os.environ.get('SLURM_STEP_ID'), 'host': socket.gethostname(), 'argv': sys.argv,
               'checkpoint_path': manifest['checkpoint_path'], 'manifest_sha256': audit.digest(run / 'manifest.json'),
               'gpu': subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,uuid,driver_version','--format=csv'],text=True)})
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
    children, status = [], 1
    def interrupted(*unused):
        raise InterruptedError('Expanded evaluation interrupted')
    signal.signal(signal.SIGTERM, interrupted); signal.signal(signal.SIGINT, interrupted)
    try:
        with (run/'server.log').open('a') as log:
            server=subprocess.Popen([str(ROOT/'.runtime/server/bin/python'), __file__, 'server', str(run), '--port',str(port)],
                                    cwd=ROOT,env=audit.runtime_env(server=True),stdout=log,stderr=subprocess.STDOUT)
            children.append(server)
            begin=time.monotonic()
            while True:
                if server.poll() is not None: raise RuntimeError('Policy server stopped; inspect server.log')
                if time.monotonic()-begin>1800: raise TimeoutError('Policy startup exceeded1800s')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz',timeout=2) as response:
                        if response.status==200: break
                except OSError: pass
                time.sleep(2)
            evaluator=subprocess.Popen([str(ROOT/'.runtime/arena/bin/python'), __file__,'evaluate',str(run),'--port',str(port)],
                                       cwd=run,env=audit.runtime_env())
            children.append(evaluator)
            status=evaluator.wait()
            if status==0: summarize(run)
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        for child in reversed(children):
            if child.poll() is None: child.terminate()
            try: child.wait(timeout=20)
            except subprocess.TimeoutExpired: child.kill(); child.wait()
        audit.save(run/'finished.json',{'time':time.time(),'exit_code':status})
    return status


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','run','server','evaluate','summary'])
    parser.add_argument('run',type=Path)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--provenance',type=Path)
    parser.add_argument('--port',type=int)
    args=parser.parse_args(); run=args.run.resolve()
    logging.basicConfig(level=logging.INFO,force=True)
    try:
        if args.mode=='prepare':
            if args.checkpoint is None or args.provenance is None: parser.error('prepare requires checkpoint/provenance')
            prepare(run,args.checkpoint,args.provenance)
        elif args.mode=='run': raise SystemExit(supervise(run))
        elif args.mode=='summary': print(json.dumps(summarize(run),indent=2))
        else:
            if args.port is None: parser.error('server/evaluate requires port')
            manifest=validate_inputs(run)
            if args.mode=='server':
                audit.save(run/'server-load-target.json',{'checkpoint':str(audit.CHECKPOINT),'norm':str(audit.NORM),
                           'manifest_sha256':audit.digest(run/'manifest.json'),'pid':os.getpid()})
                serve(run,args.port)
            else: evaluate(run,args.port)
    except Exception:
        if run.exists(): audit.save(run/f'{args.mode}-error.json',{'scored':False,'traceback':traceback.format_exc()})
        raise


if __name__=='__main__': main()
