"""Current official default50 reference: native policy, native transport, native evaluator."""
import argparse
import dataclasses
import importlib.metadata
import json
import logging
import math
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.request

import rss_expanded_baseline as expanded
import arena_baseline_audit as audit

ROOT=audit.ROOT
REFERENCE=ROOT/'runs/rss-baseline-l0-fresh250-20261123-001'
PREFLIGHT=ROOT/'reports/rss-official-default-reference-20261123/preflight3.json'
OVERLAY=ROOT/'.runtime/reference_torchvision0201_cpu_20261123'
OVERLAY_RECEIPT=PREFLIGHT.parent/'torchvision-overlay.json'
SCHEMA='rss-official-default-reference-v1'


def require_arena_runtime(record):
    expected={'numpy':'1.26.4','torch':'2.5.1+cpu','mujoco':'3.5.0','robosuite':'1.5.1'}
    site=(ROOT/'.runtime/arena/lib/python3.11/site-packages').resolve()
    for name,version in expected.items():
        if record['packages'].get(name)!=version:raise ValueError('Unexpected evaluator package: '+name)
        path=record['module_files'].get(name)
        if not path or not Path(path).resolve().is_relative_to(site):raise ValueError('Evaluator package shadowed: '+name)


def require_torchvision_runtime(record):
    if record['packages'].get('torchvision')!='0.20.1+cpu':raise ValueError('Unexpected evaluator torchvision')
    path=record['module_files'].get('torchvision')
    if not path or not Path(path).resolve().is_relative_to(OVERLAY.resolve()):raise ValueError('Evaluator torchvision shadowed')


def prepare(run):
    import yaml
    if run.exists(): raise FileExistsError('Use a new immutable run directory')
    source=expanded.validate_inputs(REFERENCE)
    preflight=json.loads(PREFLIGHT.read_text())
    require_arena_runtime(preflight)
    require_torchvision_runtime(preflight)
    overlay=json.loads(OVERLAY_RECEIPT.read_text())
    if overlay["overlay"]!=str(OVERLAY) or overlay["version"]!="0.20.1+cpu":raise ValueError("Invalid overlay receipt")
    if preflight['target_config']!='pi05_vla_arena' or preflight['packages']['mujoco']!='3.5.0' or preflight['packages']['robosuite']!='1.5.1':
        raise ValueError('Native evaluator dependency preflight did not preserve simulation runtime')
    cfg=yaml.safe_load((audit.ARENA/'vla_arena/configs/evaluation/openpi.yaml').read_text())
    overrides=dict(train_config_name='pi05_vla_arena',policy_checkpoint_dir=source['checkpoint_path'],
                   auto_start_policy_server=False,host='127.0.0.1',local_log_dir=str(run/'logs'),
                   result_json_path=str(run/'official-results.json'))
    cfg.update(overrides)
    assert cfg['num_trials_per_task']==10 and cfg['seed']==7 and cfg['init_state_selection_mode']=='first'
    assert cfg['task_level']==0 and cfg['replan_steps']==5 and cfg['num_steps_wait']==10
    sources=dict(source['sources_sha256'])
    for path in [Path(__file__).resolve(),ROOT/'tests/test_rss_official_default_reference.py',
                 audit.ARENA/'envs/openpi/uv.lock',audit.ARENA/'vla_arena/vla_arena/utils/eval_init_state.py',
                 audit.OFFICIAL/'src/openpi/serving/websocket_policy_server.py',
                 audit.OFFICIAL/'packages/openpi-client/src/openpi_client/websocket_client_policy.py',
                 REFERENCE/'manifest.json',PREFLIGHT,PREFLIGHT.parent/'preflight3.py',PREFLIGHT.parent/'preflight3.sh',
                 OVERLAY_RECEIPT,Path(overlay['wheel_path']),PREFLIGHT.parent/'prepare_torchvision_overlay.py',
                 PREFLIGHT.parent/'launch.sh',PREFLIGHT.parent/'prepare.sh',PREFLIGHT.parent/'after250_waiter.py',
                 ROOT/'runs/arena-baseline-official-20261119-001/summary.json',
                 ROOT/'runs/arena-baseline-official-20261119-001/manifest.json',
                 ROOT/'reports/arena-leaderboard-protocol-20261123/lockfile-evidence.json']:
        sources[str(path)]=audit.digest(path)
    for row in overlay['files']:
        path=OVERLAY/row['path']
        if path.stat().st_size!=row['bytes'] or audit.digest(path)!=row['sha256']:raise ValueError('Changed overlay file')
        sources[str(path)]=row['sha256']
    audit.save(run/'config.json',cfg)
    audit.save(run/'manifest.json',dict(schema=SCHEMA,sources_sha256=sources,
        config_sha256=audit.digest(run/'config.json'),checkpoint=source['checkpoint'],
        checkpoint_path=source['checkpoint_path'],provenance_receipt=source['provenance_receipt'],
        tasks=source['tasks'],states=source['states'],expected_episodes=50,arena_commit=audit.COMMIT,
        yaml_overrides=overrides,policy_rng='Native persistent jax.random.key(0), no resets, probes or warmup inferences.',
        runtime_only_overrides='A free local port replaces8000 in effective-config.json; evaluator appends isolated torchvision0.20.1+cpu overlay then server site-packages AFTER existing arena paths for missing config dependencies only, with CPU-only JAX.',
        prior_reference={'run':'runs/arena-baseline-official-20261119-001','successes':41,'episodes':50,
            'per_task_successes':[9,7,10,6,9],'difference':'Prior A100 with custom transport/ObservedEnv/ObservedClient; current H200 native transport and unchanged native evaluator. Differences cannot isolate GPU or wrapper causally.'},
        simulator_rng='Native eval_vla_arena seeds NumPy once with7. No added Python/Torch/env seed calls.',
        ordering='Native task order0..4; ten first-state trials per task; native one env per task.',
        transport='Unmodified official WebsocketPolicyServer and WebsocketClientPolicy, native defaults.',
        instrumentation='Passive official logger capture only; run_task/run_episode/env/client/policy.infer unmodified.',
        resume='Forbidden: continuous RNG requires a new full run after an interruption.',
        interpretation='Current official-default reference. Historical leaderboard counts/seeds/config are unpublished; not an exact historical90% reproduction.',
        known_runtime_difference='Evaluator Torch2.5.1+cpu vs published lock2.7.1; policy server Torch2.7.1. MuJoCo3.5.0, robosuite1.5.1, NumPy1.26.4 and JAX0.5.3 match published lock.'))
    print('OFFICIAL_REFERENCE_PREPARED',str(run),flush=True)


def validate(run,full=False):
    m=json.loads((run/'manifest.json').read_text())
    if m['schema']!=SCHEMA or m['expected_episodes']!=50: raise ValueError('Unexpected manifest')
    for path,sha in m['sources_sha256'].items():
        if audit.digest(path)!=sha: raise ValueError('Changed source: '+path)
    if audit.digest(run/'config.json')!=m['config_sha256']: raise ValueError('Changed configuration')
    cp=Path(m['checkpoint_path']);receipt=json.loads(Path(m['provenance_receipt']).read_text())
    if expanded.validate_receipt(receipt,cp)!=m['checkpoint']['files']: raise ValueError('Changed checkpoint receipt')
    if full:
        for row in m['checkpoint']['files']:
            p=cp/row['path']
            if p.stat().st_size!=row['bytes'] or audit.digest(p)!=row['sha256']: raise ValueError('Changed checkpoint file')
        for task in m['tasks'].values():
            for key,sha in [('bddl','bddl_sha256'),('init_file','init_sha256')]:
                if audit.digest(ROOT/task[key])!=task[sha]: raise ValueError('Changed task asset')
        audit.save(run/'runtime-integrity.json',{'time':time.time(),'all17_checkpoint_files':True,'all5_task_assets':True})
    return m


def imports_and_packages(run,role):
    expanded.record_imports(run,role)
    p=run/f'{role}-import-provenance.json';d=json.loads(p.read_text())
    m=json.loads((run/'manifest.json').read_text())
    for name,module in sorted(list(sys.modules.items())):
        if name.endswith(('websocket_policy_server','websocket_client_policy','eval_init_state')):
            path=Path(module.__file__).resolve();sha=audit.digest(path)
            d['modules'].append(dict(module=name,__file__=module.__file__,resolved_file=str(path),sha256=sha,
                path_in_frozen_sources=str(path) in m['sources_sha256'],matches_frozen_source=m['sources_sha256'].get(str(path))==sha))
    audit.save(p,d)
    names=['numpy','torch','torchvision','mujoco','robosuite','jax','jaxlib','flax','websockets']
    packages={}
    for name in names:
        try:packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:packages[name]=None
    audit.save(run/f'{role}-packages.json',{'packages':packages,'sys_executable':sys.executable,
        'MUJOCO_GL':os.environ.get('MUJOCO_GL'),'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),
        'XLA_FLAGS':os.environ.get('XLA_FLAGS'),'CUBLAS_WORKSPACE_CONFIG':os.environ.get('CUBLAS_WORKSPACE_CONFIG')})


def serve(run,port):
    import jax
    import numpy as np
    from vla_arena.models.openpi.scripts import serve_policy as official
    from vla_arena.models.openpi.src.openpi.serving.websocket_policy_server import WebsocketPolicyServer
    manifest=validate(run)
    if not any(d.platform=='gpu' for d in jax.devices()):raise RuntimeError('GPU required')
    policy=official.create_policy(official.Args(policy=official.Checkpoint(config='pi05_vla_arena',dir=manifest['checkpoint_path'])))
    if policy._is_pytorch_model:raise ValueError('Expected JAX policy')
    key=np.asarray(jax.random.key_data(policy._rng)).tolist()
    if key!=[0,0]:raise ValueError('Native policy must begin with key0')
    audit.save(run/'policy-native-start.json',{'rng_key_data':key,'sample_kwargs':policy._sample_kwargs,
        'checkpoint_path':manifest['checkpoint_path'],'policy_class':type(policy).__module__+'.'+type(policy).__name__,
        'warmup_inferences':0,'rng_overrides':0,'metadata':policy.metadata})
    imports_and_packages(run,'server')
    # Same factory, native policy object, metadata and server class as official.main.
    WebsocketPolicyServer(policy=policy,host='0.0.0.0',port=port,metadata=policy.metadata).serve_forever()


class NativeLogRecords(logging.Handler):
    """Observe native log messages; no simulation or inference interception."""
    def __init__(self,run,manifest):
        super().__init__();self.run=run;self.manifest=manifest;self.rows=[];self.pending={};self.task_summaries=[]
    def consume(self,message):
        message=message.strip()
        if message.startswith('Episode error:'):
            audit.save(self.run/'infrastructure-error.json',{'scored':False,'message':message,'completed_before_error':len(self.rows)})
            raise RuntimeError(message)
        if message.startswith('Task: '):self.pending={'task':message[6:]}
        if message.startswith('Starting episode '):
            self.pending.pop('steps',None);self.pending.pop('cost',None)
            self.pending['episode_in_task']=int(re.fullmatch(r'Starting episode (\d+)\.\.\.',message).group(1))-1
            self.pending['started_monotonic']=time.monotonic()
        match=re.fullmatch(r'Episode finished after (\d+) timesteps with cost (.+)',message)
        if match:self.pending.update(steps=int(match[1])-10+1)
        if message.startswith('Episode finished with cost '):self.pending['cost']=float(message[27:])
        if message.startswith('Success: '):
            if message[9:] not in ['True','False']:raise ValueError('Invalid native success log')
            i=len(self.rows);task=i//10;trial=i%10
            if i>=50 or self.pending.get('episode_in_task')!=trial:raise ValueError('Unexpected native episode order')
            if self.pending.get('task')!=self.manifest['tasks'][f'L0-t{task}']['prompt']:raise ValueError('Unexpected task prompt/order')
            if not 1<=self.pending.get('steps',0)<=300 or not math.isfinite(self.pending.get('cost',float('nan'))):raise ValueError('Incomplete native episode record')
            row=dict(episode=i,task_id=task,trial=trial,task=self.pending['task'],configured_init_index=0,
                configured_initial_state_sha256=self.manifest['states'][f'L0-t{task}']['state_sha256'][0],
                success=message[9:]=='True',cost=self.pending['cost'],steps=self.pending['steps'],
                seconds=time.monotonic()-self.pending['started_monotonic'],status='complete')
            self.rows.append(row);audit.save(self.run/'episodes.json',self.rows)
            print('OFFICIAL_NATIVE_EPISODE',json.dumps(row),flush=True)
        if message.startswith('Current task success rate: '):
            t=len(self.task_summaries);group=self.rows[t*10:(t+1)*10]
            if len(group)!=10 or float(message[27:])!=sum(r['success'] for r in group)/10:raise ValueError('Native task summary disagreement')
            self.task_summaries.append({'task_id':t,'episodes':10,'successes':sum(r['success'] for r in group),
                'success_rate':sum(r['success'] for r in group)/10,'mean_cost':sum(r['cost'] for r in group)/10})
            audit.save(self.run/'task-summaries.json',self.task_summaries)
    def emit(self,record):self.consume(record.getMessage())


def evaluate(run,port):
    # Preserve arena packages first; only missing configuration dependencies use
    # the server environment. No files or existing environments are modified.
    sys.path.extend([str(OVERLAY),str(ROOT/'.runtime/server/lib/python3.11/site-packages')])
    from vla_arena.models.openpi import evaluator as official
    manifest=validate(run);cfg=official.GenerateConfig(**json.loads((run/'config.json').read_text()));cfg.port=port
    target=official._resolve_policy_target(cfg)
    if target[2]!='pi05_vla_arena' or Path(target[1]).resolve()!=Path(manifest['checkpoint_path']):raise ValueError('Unexpected native policy target')
    names=['numpy','torch','mujoco','robosuite','torchvision']
    measured={'packages':{n:importlib.metadata.version(n) for n in names},
              'module_files':{n:getattr(sys.modules.get(n),'__file__',None) for n in names},
              'JAX_PLATFORMS':os.environ.get('JAX_PLATFORMS')}
    require_arena_runtime(measured)
    require_torchvision_runtime(measured)
    if measured['JAX_PLATFORMS']!='cpu':raise ValueError('Evaluator config resolution must use CPU JAX')
    audit.save(run/'evaluator-environment-check.json',measured)
    audit.save(run/'effective-config.json',dataclasses.asdict(cfg));imports_and_packages(run,'evaluator')
    observer=NativeLogRecords(run,manifest);official.logger.addHandler(observer)
    try:official.eval_vla_arena(cfg)
    finally:official.logger.removeHandler(observer)
    if len(observer.rows)!=50 or len(observer.task_summaries)!=5:raise ValueError('No score from incomplete native evaluation')
    payload=json.loads((run/'official-results.json').read_text());result=payload['tasks'][0]
    wins=sum(r['success'] for r in observer.rows);cost=sum(r['cost'] for r in observer.rows)/50
    if result['numEpisodes']!=50 or result['numSuccesses']!=wins or result['data']['sr'][0]!=wins/50 or not math.isclose(result['data']['cc'][0],cost,rel_tol=0,abs_tol=1e-12):raise ValueError('Native aggregate disagrees with native logs')
    audit.save(run/'summary.json',dict(coverage='complete',episodes=50,successes=wins,success_rate=wins/50,
        mean_cost=cost,by_task=observer.task_summaries,protocol='Current official-default reference; not historical leaderboard reproduction'))
    print('OFFICIAL_REFERENCE_COMPLETE',wins,50,cost,flush=True)


def supervise(run):
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Allocated GPU job required')
    validate(run,full=True)
    with (run/'started.json').open('x') as f:json.dump({'time':time.time(),'job_id':os.environ['SLURM_JOB_ID'],'step_id':os.environ.get('SLURM_STEP_ID'),'host':socket.gethostname()},f)
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    children=[];status=1
    def stop(*unused):raise InterruptedError('Native reference interrupted; partial resume prohibited')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        with (run/'server.log').open('w') as log:
            server=subprocess.Popen([str(ROOT/'.runtime/server/bin/python'),__file__,'server',str(run),'--port',str(port)],cwd=ROOT,env=audit.runtime_env(server=True),stdout=log,stderr=subprocess.STDOUT);children.append(server)
            start=time.monotonic()
            while True:
                if server.poll() is not None:raise RuntimeError('Native server stopped')
                if time.monotonic()-start>1800:raise TimeoutError('Native server startup exceeded30min')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz',timeout=2) as response:
                        if response.status==200:break
                except OSError:pass
                time.sleep(2)
            evaluator_env=audit.runtime_env();evaluator_env['JAX_PLATFORMS']='cpu'
            evaluator=subprocess.Popen([str(ROOT/'.runtime/arena/bin/python'),__file__,'evaluate',str(run),'--port',str(port)],cwd=run,env=evaluator_env);children.append(evaluator)
            status=evaluator.wait()
            if status==0 and not (run/'summary.json').exists():raise RuntimeError('Missing complete result')
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        for child in reversed(children):
            if child.poll() is None:child.terminate()
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        audit.save(run/'finished.json',{'time':time.time(),'exit_code':status})
    return status


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=['prepare','run','server','evaluate']);parser.add_argument('run',type=Path);parser.add_argument('--port',type=int)
    args=parser.parse_args();run=args.run.resolve();logging.basicConfig(level=logging.INFO,force=True)
    try:
        if args.mode=='prepare':prepare(run)
        elif args.mode=='run':raise SystemExit(supervise(run))
        else:
            if args.port is None:parser.error('--port is required')
            (serve if args.mode=='server' else evaluate)(run,args.port)
    except Exception:
        if run.exists():audit.save(run/f'{args.mode}-error.json',{'scored':False,'traceback':traceback.format_exc()})
        raise

if __name__=='__main__':main()
