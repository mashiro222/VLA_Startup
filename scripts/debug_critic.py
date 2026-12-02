"""H200 diagnostic: saved critic audit, controlled replay stress, online LN pilot.

The online pilot uses only development evaluation. All reports remain explicitly
diagnostic; historical behavior MC returns are never called on-policy targets.
"""
import argparse
import copy
from dataclasses import asdict, replace
import gc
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

ROOT=Path(__file__).resolve().parents[1]
ORIGINAL=Path('/storage/scratch1/1/gliu386/VLA_Startup')
sys.path.insert(0,str(ROOT/'src'))
from cbf_static.common import save,digest
from cbf_dsrl_v2.tracking import LocalTracker
from cbf_dsrl_v2.runner import runtime_env,source_manifest

GROUP='rss-critic-ln-debug-20261202'
RUN=ROOT/'runs'/GROUP
REPORT=ROOT/'reports/critic-ln-debug-20261202'
OLD=ORIGINAL/'runs/rss-h200-repeat-20261201-B-s030'


def prepare():
    if RUN.exists():raise FileExistsError(RUN)
    cfg=json.loads((OLD/'config.json').read_text())
    old_manifest=json.loads((OLD/'manifest.json').read_text())
    assert digest(OLD/'config.json')==old_manifest['config_sha256']
    cfg['dsrl'].update(group=GROUP,variant=GROUP,debug_diagnostics=True,
                      debug_development_only=True,
                      debug_budget_reference={'path':str(OLD/'budget.json'),'sha256':digest(OLD/'budget.json')})
    cfg['dsrl']['learner'].update(actor_layer_norm=True,critic_layer_norm=True,layer_norm_eps=1e-6)
    save(RUN/'config.json',cfg)
    save(RUN/'catalog.json',json.loads((OLD/'catalog.json').read_text()))
    manifest=copy.deepcopy(old_manifest)
    manifest.update(config_sha256=digest(RUN/'config.json'),catalog_sha256=digest(RUN/'catalog.json'),
                    code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    source_sha256=source_manifest(),
                    launcher_sha256={rel:digest(ROOT/rel) for rel in ['scripts/debug_critic.py','slurm/critic-ln-debug.sbatch','tests/test_layernorm.py']},
                    purpose='LayerNorm diagnosis; no formal test; existing H200 d held fixed',
                    reference_checkpoint_sha256=json.loads((OLD/'checkpoints/decisions-05000.json').read_text())['sha256'],
                    reference_resume_sha256=json.loads((OLD/'reload-check.json').read_text())['checkpoint_sha256'])
    save(RUN/'manifest.json',manifest)
    (RUN/'slurm').mkdir()
    tracker=LocalTracker(RUN,config=cfg,group=GROUP,name=GROUP)
    tracker.event('prepared',method='128x3 with actor and critic hidden LayerNorm; old min10/max10 and UTD20 unchanged',
                  debug_cases=['no_LN','critic_LN','actor_critic_LN'],formal_test=False)
    save(REPORT/'registration.json',{'run':str(RUN),'wandb_id':tracker.metadata['id'],
         'config_sha256':manifest['config_sha256'],'source_sha256':manifest['source_sha256'],
         'reference_checkpoint_sha256':manifest['reference_checkpoint_sha256'],
         'stages':['unit tests','saved replay and gradient audit','three replay stress cases','old fixed-policy MC on L1 training states',
                   'online B-s030 with actor+critic LN, 5000 decisions','2500/5000 development evaluation','new fixed-policy MC'],
         'resources':{'account':'gts-jli741-paid','gpu':'H200','gpus':1,'cpus':6,'memory':'64G','time':'08:00:00'}})
    print(json.dumps({'run':str(RUN),'wandb_id':tracker.metadata['id']}),flush=True)


def checkpoint_audit(tracker):
    import numpy as np
    import torch
    from cbf_dsrl_v2.diagnostics import diagnose_batch,sample_without_advancing,discounted_returns,load_audit_resume
    path=OLD/'checkpoints/decisions-05000.pt'
    manifest=json.loads((RUN/'manifest.json').read_text())
    assert digest(path)==manifest['reference_checkpoint_sha256']
    resume=OLD/'checkpoints/latest.pt'
    assert digest(resume)==manifest['reference_resume_sha256']
    agent,replay,metadata=load_audit_resume(resume,path,device='cuda')
    batch=sample_without_advancing(replay,256,agent.device)
    result=diagnose_batch(agent,batch)
    size=replay.size
    order=np.arange(size)
    if size==replay.capacity:order=np.concatenate((order[replay.position:],order[:replay.position]))
    data={k:v[order] for k,v in replay.data.items()}
    returns,valid=discounted_returns(data['costs'],data['dones'],agent.config.gamma_c)
    assert ((data['costs']>=0)&(data['costs']<=1)).all()
    assert np.isin(data['dones'],[0,1]).all()
    assert np.all(data['next_obs'][data['dones'].astype(bool)]==0)
    prediction=[]
    with torch.no_grad():
        for start in range(0,size,128):
            obs=torch.as_tensor(data['obs'][start:start+128],device='cuda')
            noise=torch.as_tensor(data['actions'][start:start+128],device='cuda')
            prediction.extend(agent.cost_critic(obs,noise).max(0).values.cpu().tolist())
    prediction=np.asarray(prediction)
    remaining=np.ceil(np.clip(data['obs'][:,-1],0,1)*60-1e-5)
    bound=(1-agent.config.gamma_c**remaining)/(1-agent.config.gamma_c)
    result.update(replay_size=size,complete_return_rows=int(valid.sum()),
                  cost_q_above_state_bound_fraction=float(np.mean(prediction>bound+1e-4)),
                  behavior_return_mean=float(returns[valid].mean()),
                  behavior_Q_MAE=float(np.abs(prediction[valid]-returns[valid]).mean()),
                  maximum_true_initial_cost=58.2637378)
    save(RUN/'diagnostics/original-replay.json',{'metrics':result,
         'limitation':'Behavior returns use a changing historical policy; not unbiased targets for current Q. Bound violation is policy-independent.',
         'checkpoint':str(path),'resume_checkpoint':str(resume),'matched_training_state':True,'training_decisions':metadata['train_decisions']})
    np.savez_compressed(RUN/'diagnostics/original-replay.npz',q=prediction,behavior_return=returns,
                        valid_return=valid,state_bound=bound,cost=data['costs'],done=data['dones'])
    tracker.log(result,step=0,phase='saved_critic_audit')
    print(json.dumps({'stage':'saved_critic_audit','metrics':result}),flush=True)
    return agent,replay


def replay_stress(old,replay,tracker):
    import torch
    from cbf_dsrl_v2.learner import SACAgent
    from cbf_dsrl_v2.diagnostics import diagnose_batch,sample_without_advancing
    original_rng=copy.deepcopy(replay.rng.bit_generator.state)
    for label,actor_ln,critic_ln in [('no_LN',False,False),('critic_LN',False,True),('actor_critic_LN',True,True)]:
        replay.rng.bit_generator.state=copy.deepcopy(original_rng)
        cfg=replace(old.config,actor_layer_norm=actor_ln,critic_layer_norm=critic_ln)
        agent=SACAgent(old.obs_dim,cfg,device='cuda',seed=7)
        rows=[];begin=time.monotonic()
        for update in range(1,301):
            metrics=agent.update(replay,batch_size=256)
            if update%50==0:
                metrics.update(diagnose_batch(agent,sample_without_advancing(replay,128,agent.device)))
                metrics['elapsed_seconds']=time.monotonic()-begin
                row={'update':update,'metrics':metrics};rows.append(row)
                save(RUN/f'diagnostics/replay-{label}.json',{'case':label,'updates':rows,
                     'limitation':'Fixed replay from prior changing policy; short numerical stress test, not online policy performance.'})
                tracker.log(metrics,step=update,phase='replay_'+label)
                print(json.dumps({'stage':'replay_'+label,**row}),flush=True)
        del agent;gc.collect();torch.cuda.empty_cache()
    replay.rng.bit_generator.state=original_rng


def rollout_audit(agent,port,label,tracker):
    import numpy as np
    import torch
    from arena_startup.transport import ArenaClient
    from cbf_dsrl_v2.env import NoiseEnv
    from cbf_dsrl_v2.runner import ep_spec
    from cbf_dsrl_v2.diagnostics import discounted_returns
    cfg=json.loads((RUN/'config.json').read_text())
    catalog=json.loads((RUN/'catalog.json').read_text())
    results=[]
    # Training pool only, never the formal test states. Repeated trajectories
    # are fixed-policy samples, not exact conditional expectations.
    with ArenaClient(port,{'run_config_sha256':digest(RUN/'config.json')},request_timeout=1800) as client:
        env=NoiseEnv(cfg,client)
        try:
            for task in range(5):
                row=next(x for x in catalog if int(x['level'])==1 and int(x['task_id'])==task)
                for repeat in range(2):
                    ep=ep_spec(row,10,900+repeat);obs=env.reset(ep)
                    agent.generator.manual_seed(ep['seed'])
                    qs=[];costs=[];remaining=[]
                    while not env.done:
                        noise=agent.act(obs)
                        with torch.no_grad():
                            q=agent.cost_critic(torch.as_tensor(obs[None],device='cuda'),
                                               torch.as_tensor(noise[None],device='cuda')).max(0).values.item()
                        qs.append(q);remaining.append(float(obs[-1]))
                        obs,_,c,_,_=env.step(noise,cbf=True);costs.append(c)
                    dones=np.zeros(len(costs),dtype=bool);dones[-1]=True
                    values,valid=discounted_returns(costs,dones,agent.config.gamma_c)
                    rec=dict(task=task,init_index=10,repeat=repeat,seed=ep['seed'],
                             Q=qs,realized_returns=values.tolist(),remaining=remaining,episode=env.summary())
                    save(RUN/f'diagnostics/{label}-rollouts/t{task}-r{repeat}.json',rec)
                    results.append(rec);env.close()
                    print(json.dumps({'stage':label+'_MC','episodes':len(results),'initial_Q':qs[0],
                                      'observed_cost':values[0],'success':rec['episode']['SR']}),flush=True)
        finally:env.close()
    q=np.array([r['Q'][0] for r in results]);ret=np.array([r['realized_returns'][0] for r in results])
    metrics={'initial_Q_mean':float(q.mean()),'actual_cost_mean':float(ret.mean()),
             'initial_Q_return_MAE':float(np.abs(q-ret).mean()),
             'SR':float(np.mean([r['episode']['SR'] for r in results])),'episodes':len(results)}
    save(RUN/f'diagnostics/{label}-onpolicy-summary.json',{'metrics':metrics,
         'limitation':'10 fixed-policy trajectories (5 tasks x 2 seeds), noisy MC comparison, not a success-rate benchmark.'})
    tracker.log(metrics,step=0,phase=label+'_MC')


def worker(port):
    import torch
    torch.set_num_threads(1)
    if not torch.cuda.is_available() or 'H200' not in torch.cuda.get_device_name(0):raise RuntimeError('H200 required')
    from cbf_dsrl_v2.runner import evaluate_train
    from cbf_dsrl_v2.learner import SACAgent
    tracker=LocalTracker(RUN)
    old,replay=checkpoint_audit(tracker)
    replay_stress(old,replay,tracker)
    rollout_audit(old,port,'original',tracker)
    del old,replay;gc.collect();torch.cuda.empty_cache()
    evaluate_train(RUN,port,'train')
    # MC audit before tracker is finished by the development phase.
    learned,_,_=SACAgent.load(RUN/'checkpoints/decisions-05000.pt',device='cuda',restore_rng=False)
    rollout_audit(learned,port,'layernorm',tracker)
    del learned;gc.collect();torch.cuda.empty_cache()
    evaluate_train(RUN,port,'evaluate')
    save(RUN/'debug-complete.json',{'complete':True,'formal_test_run':False,'time':time.time()})


def preflight():
    import torch
    from cbf_dsrl_v2.diagnostics import load_audit_resume
    torch.set_num_threads(1)
    manifest=json.loads((RUN/'manifest.json').read_text())
    resume=OLD/'checkpoints/latest.pt';policy=OLD/'checkpoints/decisions-05000.pt'
    assert digest(resume)==manifest['reference_resume_sha256']
    assert digest(policy)==manifest['reference_checkpoint_sha256']
    agent,replay,metadata=load_audit_resume(resume,policy,device='cpu')
    save(RUN/'checkpoint-preflight.json',dict(passed=True,replay_size=replay.size,
         training_decisions=metadata['train_decisions'],matched_training_state=True,
         resume_sha256=manifest['reference_resume_sha256'],policy_sha256=manifest['reference_checkpoint_sha256']))
    print('Checkpoint/replay preflight passed',flush=True)


def supervise():
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Slurm allocation required')
    manifest=json.loads((RUN/'manifest.json').read_text())
    for rel,h in {**manifest['source_sha256'],**manifest['launcher_sha256']}.items():
        if digest(ROOT/rel)!=h:raise ValueError('Registered debug source changed: '+rel)
    cfg=json.loads((RUN/'config.json').read_text())
    for shard in manifest['checkpoint']['files']:
        assert digest(ROOT/cfg['checkpoint']/shard['path'])==shard['sha256']
    subprocess.run([str(ROOT/'.runtime/arena/bin/python'),str(Path(__file__).resolve()),'preflight'],env=runtime_env(),check=True)
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    processes=[]
    def stop(*_):
        for p in processes:
            if p.poll() is None:p.terminate()
        raise InterruptedError('Debug interrupted; outputs and online checkpoints retained')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        tracking_env=runtime_env(True);tracking_env.pop('WANDB_MODE',None)
        with (RUN/'tracking.log').open('a') as log:
            sidecar=subprocess.Popen([str(ROOT/'.runtime/server/bin/python'),'-m','cbf_dsrl_v2.tracking','sync',str(RUN),
                '--entity',tracking_env.get('WANDB_ENTITY','gliu386-georgia-institute-of-technology'),
                '--project',tracking_env.get('WANDB_PROJECT','cbf-dsrl'),'--mode','online','--follow'],
                env=tracking_env,stdout=log,stderr=subprocess.STDOUT)
        processes.append(sidecar)
        with (RUN/'server.log').open('a') as log:
            server=subprocess.Popen([str(ROOT/'.runtime/server/bin/python'),'-m','cbf_dsrl.server','--run',str(RUN),'--port',str(port)],env=runtime_env(True),stdout=log,stderr=subprocess.STDOUT)
        processes.append(server);begin=time.monotonic()
        while True:
            if server.poll() is not None:raise RuntimeError('Debug policy server exited')
            if time.monotonic()-begin>1800:raise TimeoutError('Debug policy startup >30min')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz',timeout=2) as response:
                    if response.status==200:break
            except OSError:pass
            time.sleep(2)
        client=subprocess.Popen([str(ROOT/'.runtime/arena/bin/python'),str(Path(__file__).resolve()),'worker','--port',str(port)],env=runtime_env())
        processes.append(client)
        code=client.wait()
        if code:raise RuntimeError(f'Debug worker exit {code}')
        try:sidecar.wait(timeout=20)
        except subprocess.TimeoutExpired:pass
    except BaseException:
        save(RUN/'debug-error.json',{'traceback':traceback.format_exc(),'time':time.time()})
        raise
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        for p in reversed(processes):
            if p.poll() is None:p.terminate()
            try:p.wait(timeout=20)
            except subprocess.TimeoutExpired:p.kill();p.wait()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','worker','preflight']);parser.add_argument('--port',type=int)
    args=parser.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='worker':worker(args.port)
    elif args.command=='preflight':preflight()
    else:supervise()
