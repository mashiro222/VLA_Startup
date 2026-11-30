"""Immutable, bounded pilot: baseline/control, budget calibration, training, held-out eval."""
import argparse
import csv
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
from cbf_static.common import ROOT,digest,save,episode_seed,environment


def runtime_env(server=False):
    env=environment(server=server)
    if server:
        env['XLA_FLAGS']=(env.get('XLA_FLAGS','')+' --xla_gpu_deterministic_ops=true').strip()
        env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    else:
        env['PYTHONPATH']=str(ROOT/'.runtime/dsrl_gpu_deps')+':'+env['PYTHONPATH']
    env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    # Installed Robosuite maps CUDA_VISIBLE_DEVICES to physical EGL devices.
    # Do not override this with physical GPU zero on a shared node.
    env.pop('MUJOCO_EGL_DEVICE_ID',None)
    return env


def source_manifest():
    paths=list((ROOT/'src/cbf_dsrl').glob('*.py'))+list((ROOT/'src/cbf_static').glob('*.py'))
    paths += [ROOT/x for x in ['src/arena_startup/adapter.py','src/arena_startup/transport.py',
        'src/arena_startup/runtime.py','slurm/rss-dsrl.sbatch']]
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def prepare(run, smoke=False):
    import yaml
    if run.exists():raise FileExistsError('Prepare a fresh immutable run directory')
    cfg=yaml.safe_load((ROOT/'config/cbf_static/experiment.yaml').read_text())
    from cbf_static.plan import upstream_check
    upstream_check(cfg)
    calibration=json.loads((ROOT/'reports/cbf-single-gpu-20261111-001/calibration/calibration.json').read_text())
    assert calibration['passed']
    cfg['filter']['action_scale_m']=calibration['action_scale_m']
    cfg['filter']['scale_source']='held_out_L0_empirical_fit_20261111'
    cfg['dsrl']={'mode':'B','collision_weight':0.,'gamma':.999,'gamma_c':.999,
        'sigma_m':.2*calibration['action_scale_m'],'budget_fraction':.5,
        'train_levels':[1],'train_init_indices':list(range(40)),
        'calibration_init_indices':[0] if smoke else [0,1,2],
        'eval_levels':[0,1,2],'eval_init_indices':[40] if smoke else list(range(40,45)),
        'tasks':[0] if smoke else list(range(5)),'seed':7,
        'train_decisions':300 if smoke else 5000,'warmup_decisions':256,
        'batch_size':256,'utd':20,'replay_capacity':1000 if smoke else 6000,
        'learner_device':'cuda','checkpoint_every_episodes':10,
        'evaluation_repeats':[0],'stage':'smoke' if smoke else 'pilot',
        'timeout_semantics':'finite_horizon_terminal','decision_cost':'mean over actually executed substeps',
        'feature_contract':'server metadata: frozen image features and normalized proprio; no simulator state',
        'sigma_convention':'0.2 x calibrated maximum single-axis displacement in metres'}
    cfg['evaluation']['replan_steps']=5
    cfg['evaluation']['video_first']=1
    catalog=list(csv.DictReader((ROOT/'reports/preparation/arena-task-catalog.csv').open()))
    selected=[r for r in catalog if r['suite']=='safety_static_obstacles' and int(r['task_id']) in cfg['dsrl']['tasks']]
    for r in selected:
        for key,sha in [('bddl','bddl_sha256'),('init_file','init_sha256')]:
            if digest(ROOT/r[key])!=r[sha]:raise ValueError('Task asset mismatch')
    save(run/'config.json',cfg);save(run/'catalog.json',selected)
    save(run/'manifest.json',{'schema':'rss-dsrl-pilot-v1','config_sha256':digest(run/'config.json'),
        'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'catalog_sha256':digest(run/'catalog.json'),'source_sha256':source_manifest(),'checkpoint':json.loads((ROOT/'config/cbf_static/checkpoint.json').read_text()),
        'calibration':calibration,'calibration_expected':len(cfg['dsrl']['tasks'])*len(cfg['dsrl']['calibration_init_indices']),'eval_expected_per_arm':len(cfg['dsrl']['tasks'])*3*len(cfg['dsrl']['eval_init_indices']),
        'claims':'Exploratory pilot; no published reference reproduction or significance claim.',
        'base_training_overlap':'New noise-policy train/eval initial states are disjoint. Official base was trained on L0; its exact training-state overlap is unknown.'})
    print(run,flush=True)


def validate(run):
    cfg=json.loads((run/'config.json').read_text());m=json.loads((run/'manifest.json').read_text())
    if digest(run/'config.json')!=m['config_sha256']:raise ValueError('Config modified')
    if digest(run/'catalog.json')!=m['catalog_sha256']:raise ValueError('Catalog modified')
    for row in json.loads((run/'catalog.json').read_text()):
        for key,sha in [('bddl','bddl_sha256'),('init_file','init_sha256')]:
            if digest(ROOT/row[key])!=row[sha]:raise ValueError('Task asset modified')
    for p,h in m['source_sha256'].items():
        if digest(ROOT/p)!=h:raise ValueError('Source modified after prepare: '+p)
    if set(cfg['dsrl']['train_init_indices']) & set(cfg['dsrl']['eval_init_indices']):raise ValueError('Split leakage')
    if cfg['dsrl']['collision_weight']!=0 or cfg['dsrl']['mode']!='B':raise ValueError('Unexpected objective')
    from cbf_static.plan import upstream_check
    upstream_check(cfg)
    for f in m['checkpoint']['files']:
        p=ROOT/cfg['checkpoint']/f['path']
        if not p.is_file() or p.stat().st_size!=f['bytes']:raise ValueError('Missing checkpoint shard')
    return cfg,m


def ep_spec(row,init,repeat=0):
    level,task=int(row['level']),int(row['task_id'])
    return dict(row,level=level,task_id=task,init_index=int(init),repeat=int(repeat),
        seed=episode_seed(level,task,init,repeat))


def require_record(record,episode,arm,config_hash,policy_identity):
    expected=dict(episode,arm=arm,config_sha256=config_hash,policy_identity=policy_identity)
    if any(record.get(k)!=v for k,v in expected.items()):
        raise ValueError('Stored episode provenance/identity mismatch')
    import math
    if type(record.get('success')) is not bool or record.get('SR')!=int(record['success']):
        raise ValueError('Invalid completion success')
    for key in ['CC','discounted_intervention_cost','wall_seconds']:
        if not math.isfinite(record.get(key,float('nan'))) or record[key]<0:
            raise ValueError('Invalid completion metric '+key)


def eval_group(run,name,env,catalog,cfg,agent=None,calibration=False):
    import numpy as np
    import imageio.v2 as imageio
    d=cfg['dsrl'];result=[]
    manifest=json.loads((run/'manifest.json').read_text())
    config_hash=digest(run/'config.json')
    policy_identity=('official:'+manifest['checkpoint']['revision'] if agent is None else
        'noise:'+digest(run/'checkpoints/latest.pt'))
    levels=d['train_levels'] if calibration else d['eval_levels']
    inits=d['calibration_init_indices'] if calibration else d['eval_init_indices']
    repeats=[0] if calibration else d['evaluation_repeats']
    for row in catalog:
        if int(row['level']) not in levels:continue
        for init in inits:
            for repeat in repeats:
                ep=ep_spec(row,init,repeat);out=run/name/f"L{ep['level']}-t{ep['task_id']}-i{init}-r{repeat}"
                if (out/'episode.json').exists():
                    record=json.loads((out/'episode.json').read_text())
                    require_record(record,ep,name,config_hash,policy_identity)
                    result.append(record);continue
                out.mkdir(parents=True,exist_ok=True)
                writer=imageio.get_writer(out/'video.mp4',fps=cfg['evaluation']['hz']) if init==inits[0] else None
                try:
                    obs=env.reset(ep,video=writer)
                    while not env.done:
                        noise=None if agent is None else agent.act(obs,deterministic=True)
                        obs,_,_,_,_=env.step(noise,cbf=name!='base_raw')
                    record=dict(env.summary(),arm=name,config_sha256=config_hash,policy_identity=policy_identity)
                    np.savez_compressed(out/'trace.npz',actions=env.actions,states=env.states,
                        corrections_m=env.corrections,decision_costs=env.costs,collision=env.collisions)
                    if writer:writer.close();writer=None
                    save(out/'episode.json',record);result.append(record)
                    print(json.dumps({'phase':name,**record}),flush=True)
                finally:
                    if writer:writer.close()
                    env.close()
    expected=len([r for r in catalog if int(r['level']) in levels])*len(inits)*len(repeats)
    required=manifest['calibration_expected' if calibration else 'eval_expected_per_arm']
    if expected!=required or len(result)!=required:raise RuntimeError('Incomplete coverage')
    summary={'complete':True,'episodes':len(result),'SR':float(np.mean([x['SR'] for x in result])),
        'CC':float(np.mean([x['CC'] for x in result])),
        'discounted_intervention_cost':float(np.mean([x['discounted_intervention_cost'] for x in result])),
        'by_level':{str(l):{'episodes':sum(x['level']==l for x in result),
            'SR':float(np.mean([x['SR'] for x in result if x['level']==l])),
            'CC':float(np.mean([x['CC'] for x in result if x['level']==l]))} for l in levels}}
    save(run/name/'summary.json',summary);return summary


def evaluate_train(run,port):
    import numpy as np
    import torch
    from arena_startup.transport import ArenaClient
    from .env import NoiseEnv
    from .learner import SACAgent,SACConfig,ReplayBuffer
    cfg,m=validate(run);d=cfg['dsrl'];catalog=json.loads((run/'catalog.json').read_text())
    if not torch.cuda.is_available():raise RuntimeError('CUDA learner required; inspect isolated torch overlay')
    torch.set_num_threads(1)
    with ArenaClient(port,{'run_config_sha256':digest(run/'config.json')},request_timeout=1800) as client:
        env=NoiseEnv(cfg,client)
        try:
            first=next(r for r in catalog if int(r['level'])==1)
            features=env.reset(ep_spec(first,0));request=env.observation();request['__dsrl_op']='audit'
            audit=client.infer(request);save(run/'policy-probe.json',audit)
            feature_metadata=dict(audit['audit']['metadata'])
            feature_metadata['server_feature_schema']=feature_metadata['feature_schema']
            feature_metadata['feature_schema']+=' + remaining_control_budget_v1'
            feature_metadata['learner_feature_dim']=len(features)
            env.close()
            calibration=eval_group(run,'budget_calibration',env,catalog,cfg,calibration=True)
            budget=d['budget_fraction']*calibration['discounted_intervention_cost']
            if not np.isfinite(budget) or budget<=0:
                raise RuntimeError('Zero/nonfinite intervention budget: benchmark is not suitable for this constraint')
            save(run/'budget.json',{'budget':budget,'calibration':calibration,'fraction':d['budget_fraction']})
            raw=eval_group(run,'base_raw',env,catalog,cfg)
            control=eval_group(run,'base_cbf',env,catalog,cfg)
            checkpoint=run/'checkpoints/latest.pt';train_rows=[r for r in catalog if int(r['level']) in d['train_levels']]
            rng=np.random.default_rng(d['seed']);train_n=0;episode_n=0;update_count=0
            if checkpoint.exists():
                agent,replay,meta=SACAgent.load(checkpoint,device=d['learner_device'])
                if meta['config_sha256']!=m['config_sha256']:raise ValueError('Checkpoint config mismatch')
                if agent.obs_dim!=len(features) or agent.config.budget!=budget or replay is None:
                    raise ValueError('Checkpoint learner/feature/budget/replay mismatch')
                if meta.get('feature_schema')!=feature_metadata['feature_schema']:
                    raise ValueError('Checkpoint feature schema mismatch')
                train_n=meta['train_decisions'];episode_n=meta['episodes'];rng.bit_generator.state=meta['driver_rng']
            else:
                agent=SACAgent(len(features),SACConfig(budget=budget),device=d['learner_device'],seed=d['seed'])
                replay=ReplayBuffer(d['replay_capacity'],len(features),seed=d['seed'])
            begin=time.monotonic();initial_n=train_n;metrics={}
            while train_n<d['train_decisions']:
                row=train_rows[episode_n%len(train_rows)]
                init=int(rng.choice(d['train_init_indices']));ep=ep_spec(row,init,episode_n+100)
                obs=env.reset(ep)
                while not env.done:
                    noise=rng.uniform(-1,1,32).astype(np.float32) if train_n<d['warmup_decisions'] else agent.act(obs)
                    next_obs,reward,cost,done,_=env.step(noise,cbf=True)
                    replay.add(obs,noise,reward,cost,np.zeros_like(obs) if done else next_obs,done)
                    train_n+=1;obs=next_obs
                    if train_n>=d['warmup_decisions']:
                        metrics=agent.update(replay,batch_size=d['batch_size'],utd=d['utd']);update_count+=1
                    if train_n%50==0:
                        elapsed=time.monotonic()-begin;rate=(train_n-initial_n)/max(elapsed,1e-9)
                        progress={'phase':'training','decisions':train_n,'episodes':episode_n,
                            'decisions_per_second':rate,'eta_seconds':max(0,d['train_decisions']-train_n)/max(rate,1e-9),
                            'elapsed_seconds':elapsed,'metrics':metrics,'gpu':gpu_snapshot()}
                        save(run/'training-progress.json',progress);print(json.dumps(progress),flush=True)
                record=env.summary();dual=agent.finish_episode(record['discounted_intervention_cost']);episode_n+=1
                save(run/'training'/f'episode-{episode_n:05d}.json',dict(record,train_decisions=train_n,dual=dual,metrics=metrics))
                env.close()
                # Episode-boundary saves support exact resume without serializing simulator state.
                if episode_n%d['checkpoint_every_episodes']==0 or train_n>=d['train_decisions']:
                    agent.save(checkpoint,replay=replay,metadata={'config_sha256':m['config_sha256'],
                        'train_decisions':train_n,'episodes':episode_n,'driver_rng':rng.bit_generator.state,
                        'feature_dim':len(features),'feature_schema':feature_metadata['feature_schema'],
                        'policy_metadata':feature_metadata,'mode':'B','collision_weight':0.,'base_frozen':True})
            # Verify the serialized artifact, then evaluate that reloaded actor.
            probe=features;before=agent.act(probe,deterministic=True)
            loaded,_,meta=SACAgent.load(checkpoint,device=d['learner_device'])
            after=loaded.act(probe,deterministic=True)
            if not np.array_equal(before,after):raise RuntimeError('Checkpoint reload changed deterministic action')
            save(run/'reload-check.json',{'passed':True,'max_abs_noise_difference':float(np.max(np.abs(before-after))),
                'train_decisions':train_n,'checkpoint':str(checkpoint),'checkpoint_sha256':digest(checkpoint)})
            del agent,replay
            learned=eval_group(run,'learned_cbf',env,catalog,cfg,agent=loaded)
            save(run/'comparison.json',{'complete':True,'base_raw':raw,'base_cbf':control,'learned_cbf':learned,
                'gain_vs_raw':learned['SR']-raw['SR'],'gain_vs_cbf_control':learned['SR']-control['SR'],
                'training_decisions':train_n,'training_episodes':episode_n,'budget':budget,
                'note':'Single training seed, five held-out states/task; exploratory and not a publication significance claim.'})
        finally:env.close()


def gpu_snapshot():
    p=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True)
    return p.stdout.strip()


def run_job(run):
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('GPU execution requires Slurm')
    cfg,m=validate(run)
    if (run/'comparison.json').exists():print('Already complete');return 0
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    save(run/'started.json',{'job':os.environ['SLURM_JOB_ID'],'host':socket.gethostname(),'time':time.time(),'gpu':gpu_snapshot()})
    processes=[]
    def stop(*unused):
        for proc in processes:
            if proc.poll() is None:proc.terminate()
        raise InterruptedError('Interrupted; restart at latest saved episode checkpoint')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    code=1
    try:
        with (run/'server.log').open('a') as log:
            server=subprocess.Popen([str(ROOT/'.runtime/server/bin/python'),'-m','cbf_dsrl.server',
                '--run',str(run),'--port',str(port)],env=runtime_env(True),stdout=log,stderr=subprocess.STDOUT)
            processes.append(server);start=time.monotonic()
            while True:
                if server.poll() is not None:raise RuntimeError('Policy server exited; inspect server.log')
                if time.monotonic()-start>1800:raise TimeoutError('Policy startup >1800s')
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz',timeout=2) as r:
                        if r.status==200:break
                except OSError:pass
                time.sleep(2)
            client=subprocess.Popen([str(ROOT/'.runtime/arena/bin/python'),'-m','cbf_dsrl.runner','worker',str(run),
                '--port',str(port)],env=runtime_env())
            processes.append(client);code=client.wait()
    except BaseException:
        save(run/'infrastructure-error.json',{'traceback':traceback.format_exc(),'time':time.time()});raise
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        for p in reversed(processes):
            if p.poll() is None:p.terminate()
            try:p.wait(timeout=20)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        save(run/'finished.json',{'exit_code':code,'time':time.time()})
    return code


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run','worker']);p.add_argument('run',type=Path)
    p.add_argument('--smoke',action='store_true');p.add_argument('--port',type=int);a=p.parse_args();run=a.run.resolve()
    if a.command=='prepare':prepare(run,a.smoke)
    elif a.command=='run':raise SystemExit(run_job(run))
    else:evaluate_train(run,a.port)


if __name__=='__main__':main()
