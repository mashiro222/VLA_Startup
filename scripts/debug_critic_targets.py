"""H200 mean-TD-target plus critic-only LayerNorm repair candidate: online training and development only.

The online pilot uses only development evaluation. All reports remain explicitly
diagnostic; historical behavior MC returns are never called on-policy targets.
"""
import argparse
import copy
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

GROUP='rss-critic-target-ln-debug-20261202'
RUN=ROOT/'runs'/GROUP
REPORT=ROOT/'reports/critic-target-debug-20261202'
OLD=ORIGINAL/'runs/rss-h200-repeat-20261201-B-s030'


def prepare():
    if RUN.exists():raise FileExistsError(RUN)
    cfg=json.loads((OLD/'config.json').read_text())
    old_manifest=json.loads((OLD/'manifest.json').read_text())
    assert digest(OLD/'config.json')==old_manifest['config_sha256']
    cfg['dsrl'].update(group=GROUP,variant=GROUP,debug_diagnostics=True,
                      debug_development_only=True,
                      debug_budget_reference={'path':str(OLD/'budget.json'),'sha256':digest(OLD/'budget.json')})
    cfg['dsrl']['learner'].update(actor_layer_norm=False,critic_layer_norm=True,layer_norm_eps=1e-6,
        reward_target_reduction='mean',cost_target_reduction='mean')
    save(RUN/'config.json',cfg)
    save(RUN/'catalog.json',json.loads((OLD/'catalog.json').read_text()))
    manifest=copy.deepcopy(old_manifest)
    manifest.update(config_sha256=digest(RUN/'config.json'),catalog_sha256=digest(RUN/'catalog.json'),
                    code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    source_sha256=source_manifest(),
                    launcher_sha256={rel:digest(ROOT/rel) for rel in ['scripts/debug_critic_targets.py','slurm/critic-target-debug.sbatch','tests/test_target_reduction.py']},
                    purpose='Mean TD targets plus critic-only LayerNorm; original actor and actor min/max unchanged; no formal test; original H200 d fixed',
                    reference_checkpoint_sha256=json.loads((OLD/'checkpoints/decisions-05000.json').read_text())['sha256'],
                    reference_resume_sha256=json.loads((OLD/'reload-check.json').read_text())['checkpoint_sha256'])
    save(RUN/'manifest.json',manifest)
    (RUN/'slurm').mkdir()
    tracker=LocalTracker(RUN,config=cfg,group=GROUP,name=GROUP)
    tracker.event('prepared',method='128x3, critic-only LayerNorm; reward/cost mean TD targets; actor reward-min10/cost-max10, soft entropy and UTD20 unchanged',
                  changed_fields=['critic_layer_norm','reward_target_reduction','cost_target_reduction'],formal_test=False)
    save(REPORT/'registration.json',{'run':str(RUN),'wandb_id':tracker.metadata['id'],
         'config_sha256':manifest['config_sha256'],'source_sha256':manifest['source_sha256'],
         'reference_checkpoint_sha256':manifest['reference_checkpoint_sha256'],
         'stages':['unit tests','actual resume/config/asset preflight','online B-s030 critic LN plus mean TD targets, 5000 decisions',
                   'fixed final-policy cost and soft-reward MC on 10 L1 training trajectories','2500/5000 development evaluation'],
         'resources':{'account':'gts-jli741-paid','gpu':'H200','gpus':1,'cpus':6,'memory':'64G','time':'03:00:00'}})
    print(json.dumps({'run':str(RUN),'wandb_id':tracker.metadata['id']}),flush=True)


def rollout_audit(agent,port,label,tracker):
    import numpy as np
    import torch
    from arena_startup.transport import ArenaClient
    from cbf_dsrl_v2.env import NoiseEnv
    from cbf_dsrl_v2.runner import ep_spec
    from cbf_dsrl_v2.diagnostics import discounted_returns,soft_trajectory_returns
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
                    qs=[];costs=[];remaining=[];rewards=[];log_probs=[];reward_qs=[]
                    while not env.done:
                        with torch.no_grad():
                            tensor=torch.as_tensor(obs[None],device='cuda')
                            action,lp=agent.actor.sample(tensor,agent.generator)
                            noise=action.cpu().numpy()[0]
                            q=agent.cost_critic(tensor,action).max(0).values.item()
                            qr=agent.reward_critic(tensor,action).min(0).values.item()
                        qs.append(q);remaining.append(float(obs[-1]));log_probs.append(float(lp.item()));reward_qs.append(qr)
                        obs,r,c,_,_=env.step(noise,cbf=True);costs.append(c);rewards.append(r)
                    dones=np.zeros(len(costs),dtype=bool);dones[-1]=True
                    values,valid=discounted_returns(costs,dones,agent.config.gamma_c)
                    # Q(s_t,a_t) includes entropy of future actions only.
                    alpha=float(agent.alpha.detach())
                    soft_returns=soft_trajectory_returns(rewards,log_probs,alpha,agent.config.gamma)
                    rec=dict(task=task,init_index=10,repeat=repeat,seed=ep['seed'],
                             Q=qs,realized_returns=values.tolist(),remaining=remaining,episode=env.summary(),
                             reward_Q=reward_qs,soft_reward_returns=soft_returns.tolist(),rewards=rewards,
                             noise_log_prob=log_probs,alpha=alpha)
                    save(RUN/f'diagnostics/{label}-rollouts/t{task}-r{repeat}.json',rec)
                    results.append(rec);env.close()
                    print(json.dumps({'stage':label+'_MC','episodes':len(results),'initial_Q':qs[0],
                                      'observed_cost':values[0],'success':rec['episode']['SR']}),flush=True)
        finally:env.close()
    q=np.array([r['Q'][0] for r in results]);ret=np.array([r['realized_returns'][0] for r in results])
    metrics={'initial_Q_mean':float(q.mean()),'actual_cost_mean':float(ret.mean()),
             'initial_Q_return_MAE':float(np.abs(q-ret).mean()),
             'SR':float(np.mean([r['episode']['SR'] for r in results])),'episodes':len(results),
             'initial_reward_Q_mean':float(np.mean([r['reward_Q'][0] for r in results])),
             'actual_soft_reward_return_mean':float(np.mean([r['soft_reward_returns'][0] for r in results])),
             'initial_reward_Q_return_MAE':float(np.mean([abs(r['reward_Q'][0]-r['soft_reward_returns'][0]) for r in results]))}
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
    evaluate_train(RUN,port,'train')
    # MC audit before tracker is finished by the development phase.
    learned,_,_=SACAgent.load(RUN/'checkpoints/decisions-05000.pt',device='cuda',restore_rng=False)
    rollout_audit(learned,port,'mean_targets_final5000',tracker)
    del learned;gc.collect();torch.cuda.empty_cache()
    evaluate_train(RUN,port,'evaluate')
    save(RUN/'debug-complete.json',{'complete':True,'formal_test_run':False,'time':time.time()})


def preflight():
    import torch
    from cbf_dsrl_v2.diagnostics import load_audit_resume
    torch.set_num_threads(1)
    from cbf_dsrl_v2.runner import validate
    from cbf_dsrl_v2.config import learner_config
    cfg,manifest=validate(RUN)
    effective=learner_config(cfg['dsrl'],json.loads((OLD/'budget.json').read_text())['budget'])
    assert effective.reward_target_reduction==effective.cost_target_reduction=='mean'
    assert not effective.actor_layer_norm and effective.critic_layer_norm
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
