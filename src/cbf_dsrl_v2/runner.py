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
import ctypes
import urllib.request
from cbf_static.common import ROOT,digest,save,episode_seed,environment
from .config import learner_config,configure_branch,validate_settings
from dataclasses import asdict
from .tracking import LocalTracker
from .protocol import discounted_cost, select_checkpoint, evaluation_grid
from .checkpointing import ensure_candidates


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
    paths=list((ROOT/'src/cbf_dsrl_v2').glob('*.py'))+list((ROOT/'src/cbf_dsrl').glob('*.py'))+list((ROOT/'src/cbf_static').glob('*.py'))
    paths += [ROOT/x for x in ['src/arena_startup/adapter.py','src/arena_startup/transport.py',
        'src/arena_startup/runtime.py','config/cbf_static/checkpoint.json','slurm/rss-dsrl-v2.sbatch','scripts/rss_method_sweep.py']]
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def prepare(run, smoke=False, branch="B", fixed_lambda=1.0, sigma=.5, calibration_source=None, group="rss-method-20261129"):
    if not os.environ.get("SLURM_JOB_ID"): raise RuntimeError("Prepare on a CPU allocation; learner imports torch")
    if smoke: raise ValueError("Use the separate unit tests; this protocol has no reduced-task smoke mode")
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
        'sigma_m':sigma*calibration['action_scale_m'],'sigma_action':sigma,'budget_fraction':.5,
        'intervention_epsilon_action':.01,'evaluation_deterministic':False,
        'train_levels':[1],'train_init_indices':list(range(10,40)),'dev_init_indices':list(range(40,50)),
        'calibration_init_indices':list(range(10,15)),'calibration_repeats':[0,1],
        'eval_levels':[0,1,2],'eval_init_indices':list(range(10)),
        'tasks':[0] if smoke else list(range(5)),'seed':7,
        'train_decisions':300 if smoke else 5000,'warmup_decisions':1000,
        'batch_size':256,'utd':20,'replay_capacity':20000,
        'learner_device':'cuda','checkpoint_every_episodes':10,
        'evaluation_repeats':[0],'stage':'smoke' if smoke else 'pilot',
        'timeout_semantics':'finite_horizon_terminal','decision_cost':'mean over actually executed substeps',
        'feature_contract':'server metadata: frozen image features and normalized proprio; no simulator state',
        'sigma_convention':'normalized xyz action L2 difference; metric conversion is empirical',
        'execution_contract':'clip_xyz_before_cbf_v2',
        'selection':'L0/L1 development safe_SR, SR, lower CC, lower intervention; earlier milestone tie break',
        'checkpoint_milestones':[2500,5000],'reporting_sigma_action':.5,
        'baseline_only':branch=='baseline','group':group,'variant':run.name,
        'calibration_source':str(Path(calibration_source).resolve()) if calibration_source else str(run.resolve()),
        'evaluation_hardware':'H200','training_hardware':'first available supported NVIDIA GPU'}
    configure_branch(cfg['dsrl'],'A' if branch=='baseline' else branch,fixed_lambda)
    validate_settings(cfg['dsrl'])
    cfg['evaluation']['replan_steps']=5
    cfg['evaluation']['video_first']=1
    catalog=list(csv.DictReader((ROOT/'reports/preparation/arena-task-catalog.csv').open()))
    selected=[r for r in catalog if r['suite']=='safety_static_obstacles' and int(r['task_id']) in cfg['dsrl']['tasks']]
    for r in selected:
        for key,sha in [('bddl','bddl_sha256'),('init_file','init_sha256')]:
            if digest(ROOT/r[key])!=r[sha]:raise ValueError('Task asset mismatch')
    save(run/'config.json',cfg);save(run/'catalog.json',selected)
    save(run/'manifest.json',{'schema':'rss-dsrl-clip-nominal-v2','config_sha256':digest(run/'config.json'),
        'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'catalog_sha256':digest(run/'catalog.json'),'source_sha256':source_manifest(),'checkpoint':json.loads((ROOT/'config/cbf_static/checkpoint.json').read_text()),
        'calibration':calibration,'calibration_expected':len(cfg['dsrl']['tasks'])*len(cfg['dsrl']['calibration_init_indices'])*len(cfg['dsrl']['calibration_repeats']),'eval_expected_per_arm':len(cfg['dsrl']['tasks'])*3*len(cfg['dsrl']['eval_init_indices']),
        'claims':'Exploratory pilot; no published reference reproduction or significance claim.',
        'base_training_overlap':'New noise-policy train/eval initial states are disjoint. Official base was trained on L0; its exact training-state overlap is unknown.'})
    LocalTracker(run, config=cfg, group=group, name=run.name).event('prepared', manifest_sha256=digest(run/'manifest.json'))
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
    validate_settings(cfg['dsrl'])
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


def eval_group(run,name,env,catalog,cfg,agent=None,policy_path=None,tracker=None):
    import numpy as np
    import imageio.v2 as imageio
    d=cfg['dsrl'];result=[]
    manifest=json.loads((run/'manifest.json').read_text())
    config_hash=digest(run/'config.json')
    policy_identity=('official:'+manifest['checkpoint']['revision'] if agent is None else
        'noise:'+digest(policy_path))
    planned=evaluation_grid(d,name)
    levels=sorted({x[0] for x in planned});inits=sorted({x[2] for x in planned});repeats=sorted({x[3] for x in planned})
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
                    if agent is not None: agent.generator.manual_seed(ep['seed'])
                    while not env.done:
                        noise=None if agent is None else agent.act(obs,deterministic=d['evaluation_deterministic'])
                        obs,_,_,_,_=env.step(noise,cbf=True)
                    record=dict(env.summary(),arm=name,config_sha256=config_hash,policy_identity=policy_identity)
                    record['common_sigma_action']=d['reporting_sigma_action']
                    record['common_discounted_intervention_cost']=discounted_cost(env.corrections,d['reporting_sigma_action'],cfg['evaluation']['replan_steps'],d['gamma_c'])
                    record['job_id']=os.environ.get('SLURM_JOB_ID')
                    record['gpu_name']=__import__('torch').cuda.get_device_name(0)
                    np.savez_compressed(out/'trace.npz',actions=env.actions,states=env.states,
                        corrections_action=env.corrections,decision_costs=env.costs,collision=env.collisions,
                        raw_actions=env.raw_actions,nominal_actions=env.nominal_actions,projected_actions=env.projected_actions,
                        control_costs=env.step_costs,clipping_action=env.clipping,
                        counterfactual_corrections_action=env.shadow_corrections,qp_statuses=env.qp_statuses)
                    if writer:writer.close();writer=None
                    save(out/'episode.json',record);result.append(record)
                    save(run/f'evaluation-progress-{name}.json',{'phase':name,'completed_episodes':len(result),'expected_episodes':len(planned),'partial':len(result)<len(planned)})
                    print(json.dumps({'phase':name,**record}),flush=True)
                finally:
                    if writer:writer.close()
                    env.close()
    expected=len([r for r in catalog if int(r['level']) in levels])*len(inits)*len(repeats)
    required=len(planned)
    if expected!=required or len(result)!=required:raise RuntimeError('Incomplete coverage')
    summary={'complete':True,'episodes':len(result),'SR':float(np.mean([x['SR'] for x in result])),
        'CC':float(np.mean([x['CC'] for x in result])),
        'discounted_intervention_cost':float(np.mean([x['discounted_intervention_cost'] for x in result])),
        'by_level':{str(l):{'episodes':sum(x['level']==l for x in result),
            'SR':float(np.mean([x['SR'] for x in result if x['level']==l])),
            'CC':float(np.mean([x['CC'] for x in result if x['level']==l]))} for l in levels}}
    metrics=['common_discounted_intervention_cost','safe_SR','intervention_steps','intervention_frequency','intervention_events',
        'mean_intervention_action','cumulative_intervention_action','mean_control_intervention_cost',
        'clipping_frequency','solver_failures','collision_episode','steps','control_seconds']
    summary.update({key:float(np.mean([r[key] for r in result])) for key in metrics})
    summary['timeout_rate']=float(np.mean([r['termination']=='horizon_timeout' for r in result]))
    success_rows=[r for r in result if r['success']]
    summary['success_conditioned']={'count':len(success_rows),**{key:float(np.mean([r[key] for r in success_rows])) if success_rows else None for key in metrics}}
    summary['by_task_level']={f'L{l}-t{t}':{key:float(np.mean([r[key] for r in result if r['level']==l and r['task_id']==t])) for key in ['SR','CC',*metrics]} for l in levels for t in d['tasks']}
    save(run/name/'summary.json',summary)
    if tracker: tracker.evaluation(result,summary,expected_count=len(planned),phase=name,expected_keys=planned)
    return summary


def calibrated_budget(run,cfg):
    """All B sigmas reuse identical H200 base+CBF trajectories; rescale costs exactly."""
    import numpy as np
    d=cfg['dsrl']
    if d.get('debug_budget_reference'):
        # A frozen base+CBF calibration is independent of learned MLP LayerNorm.
        # Recompute from the registered original traces, rather than silently
        # changing d in a purported LN-only comparison.
        ref=d['debug_budget_reference'];path=Path(ref['path'])
        if digest(path)!=ref['sha256']:raise ValueError('Debug calibration reference changed')
        old=json.loads(path.read_text());source=Path(old['source'])
        if digest(source/'config.json')!=old['source_config_sha256']:raise ValueError('Calibration config changed')
        sc=json.loads((source/'config.json').read_text())
        for key in ('filter','evaluation','checkpoint','upstream'):
            if sc.get(key)!=cfg.get(key):raise ValueError('Debug calibration mismatch: '+key)
        for key in ('tasks','calibration_init_indices','calibration_repeats','gamma_c','execution_contract'):
            if sc['dsrl'][key]!=d[key]:raise ValueError('Debug calibration protocol mismatch: '+key)
        if len(old['traces'])!=len(evaluation_grid(d,'budget_calibration')):raise ValueError('Incomplete calibration')
        values=[]
        for trace in old['traces']:
            if digest(trace['path'])!=trace['sha256']:raise ValueError('Calibration trace changed')
            with np.load(trace['path'],allow_pickle=False) as data:
                values.append(discounted_cost(data['corrections_action'],d['sigma_action'],cfg['evaluation']['replan_steps'],d['gamma_c']))
        budget=float(np.mean(values))*d['budget_fraction']
        if old['sigma_action']!=d['sigma_action'] or not np.isclose(budget,old['budget'],rtol=1e-12):
            raise ValueError('Debug budget not identical to registered original')
        save(run/'budget.json',{**old,'debug_reused_reference':ref})
        return budget
    if d['learner']['lambda_mode']!='auto':
        result={'budget':1.0,'active':False,'reason':'Budget is unused by off/fixed lambda'}
        save(run/'budget.json',result);return result['budget']
    source=Path(d['calibration_source']);sc,sm=validate(source)
    for key in ('filter','evaluation','checkpoint','upstream'):
        if sc.get(key)!=cfg.get(key):raise ValueError('Calibration reference configuration mismatch: '+key)
    for key in ('train_levels','calibration_init_indices','calibration_repeats','tasks','gamma_c','execution_contract'):
        if sc['dsrl'][key]!=d[key]:raise ValueError('Calibration protocol mismatch: '+key)
    summary=json.loads((source/'budget_calibration/summary.json').read_text())
    planned=evaluation_grid(d,'budget_calibration')
    if not summary['complete'] or summary['episodes']!=len(planned):raise ValueError('Incomplete reference calibration')
    costs=[];traces=[]
    source_catalog=json.loads((source/'catalog.json').read_text())
    for level,task,init,repeat in planned:
        out=source/'budget_calibration'/f'L{level}-t{task}-i{init}-r{repeat}'
        record=json.loads((out/'episode.json').read_text())
        row=next(r for r in source_catalog if int(r['level'])==level and int(r['task_id'])==task)
        require_record(record,ep_spec(row,init,repeat),'budget_calibration',sm['config_sha256'],'official:'+sm['checkpoint']['revision'])
        if record['config_sha256']!=sm['config_sha256'] or 'H200' not in record['gpu_name']:
            raise ValueError('Calibration must be the registered H200 reference')
        with np.load(out/'trace.npz',allow_pickle=False) as trace:
            corrections=trace['corrections_action']
            original=discounted_cost(corrections,sc['dsrl']['sigma_action'],cfg['evaluation']['replan_steps'],d['gamma_c'])
            if not np.isclose(original,record['discounted_intervention_cost'],rtol=1e-8,atol=1e-9):
                raise ValueError('Trace-derived cost disagrees with recorded MDP cost')
            costs.append(discounted_cost(corrections,d['sigma_action'],cfg['evaluation']['replan_steps'],d['gamma_c']))
        traces.append({'path':str(out/'trace.npz'),'sha256':digest(out/'trace.npz')})
    mean=float(np.mean(costs));budget=d['budget_fraction']*mean
    if not np.isfinite(budget) or budget<=0:raise ValueError('Zero/nonfinite intervention calibration budget')
    save(run/'budget.json',{'budget':budget,'active':True,'fraction':d['budget_fraction'],
        'sigma_action':d['sigma_action'],'mean_discounted_cost':mean,'episode_costs':costs,
        'source':str(source),'source_config_sha256':sm['config_sha256'],'traces':traces})
    return budget


def evaluate_train(run,port,phase):
    import numpy as np
    import torch
    import mujoco
    import robosuite
    from arena_startup.transport import ArenaClient
    from .env import NoiseEnv
    from .learner import SACAgent,ReplayBuffer
    cfg,m=validate(run);d=cfg['dsrl'];catalog=json.loads((run/'catalog.json').read_text())
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Exactly one CUDA learner GPU required')
    require_registered_gpu(torch.cuda.get_device_name(0),d,phase)
    if mujoco.__version__!='3.5.0' or robosuite.__version__!='1.5.1':raise RuntimeError('Simulator versions changed')
    torch.set_num_threads(1)
    save(run/f'runtime-{phase}.json',{'job':os.environ['SLURM_JOB_ID'],'torch':torch.__version__,
        'torch_file':torch.__file__,'gpu':torch.cuda.get_device_name(0),'mujoco':mujoco.__version__,'robosuite':robosuite.__version__})
    tracker=LocalTracker(run);tracker.event('stage_started',stage=phase,job=os.environ['SLURM_JOB_ID'])
    with ArenaClient(port,{'run_config_sha256':digest(run/'config.json')},request_timeout=1800) as client:
        env=NoiseEnv(cfg,client)
        try:
            first=next(r for r in catalog if int(r['level'])==1)
            features=env.reset(ep_spec(first,d['train_init_indices'][0]));request=env.observation();request['__dsrl_op']='audit'
            audit=client.infer(request);save(run/f'policy-probe-{phase}.json',audit)
            feature_metadata=dict(audit['audit']['metadata'])
            feature_metadata['server_feature_schema']=feature_metadata['feature_schema']
            feature_metadata['feature_schema']+=' + remaining_control_budget_v1'
            feature_metadata['learner_feature_dim']=len(features)
            env.close()
            if phase=='calibrate':
                summary=eval_group(run,'budget_calibration',env,catalog,cfg,tracker=tracker)
                tracker.event('stage_completed',stage=phase,episodes=summary['episodes'])
                return
            if phase=='evaluate' and d['baseline_only']:
                summary=eval_group(run,'test',env,catalog,cfg,tracker=tracker)
                save(run/'comparison.json',{'complete':True,'test':summary,'method':'frozen base plus clip-first CBF'})
                tracker.finish('completed');return
            budget=calibrated_budget(run,cfg)
            effective=learner_config(d,budget)
            save(run/'effective-learner-config.json',asdict(effective))
            tracker.update_summary({'budget':budget,'budget_active':effective.lambda_mode=='auto','sigma_action':d['sigma_action']})
            checkpoint=run/'checkpoints/latest.pt'
            if phase=='evaluate':
                candidates=[]
                for milestone in d['checkpoint_milestones']:
                    path=run/'checkpoints'/f'decisions-{milestone:05d}.pt'
                    receipt=json.loads(path.with_suffix('.json').read_text())
                    if digest(path)!=receipt['sha256']:raise ValueError('Candidate checkpoint changed')
                    agent,_,meta=SACAgent.load(path,device=d['learner_device'])
                    if meta['config_sha256']!=m['config_sha256'] or agent.config!=effective:raise ValueError('Wrong checkpoint configuration')
                    summary=eval_group(run,f'dev-{milestone:05d}',env,catalog,cfg,agent=agent,policy_path=path,tracker=tracker)
                    candidates.append({'milestone':milestone,'path':str(path),'sha256':receipt['sha256'],
                        'actual_train_decisions':meta['train_decisions'],'summary':summary})
                    del agent
                selected=select_checkpoint(candidates)
                save(run/'selection.json',{'rule':d['selection'],'candidates':candidates,'selected':selected})
                selected_path=Path(selected['path'])
                if d.get('debug_development_only',False):
                    save(run/'development-complete.json',{'complete':True,'selected':selected,'formal_test_run':False})
                    tracker.update_summary({'selected_checkpoint':str(selected_path),'selected_milestone':selected['milestone'],
                                            'debug_only':True,'formal_test_run':False})
                    tracker.finish('completed');return
                agent,_,_=SACAgent.load(selected_path,device=d['learner_device'])
                learned=eval_group(run,'test',env,catalog,cfg,agent=agent,policy_path=selected_path,tracker=tracker)
                save(run/'comparison.json',{'complete':True,'test':learned,'selected_checkpoint':selected,
                    'budget':budget,'note':'One training seed; disjoint development/test states; exploratory.'})
                tracker.update_summary({'selected_checkpoint':str(selected_path),'selected_milestone':selected['milestone']})
                tracker.finish('completed');return
            train_rows=[r for r in catalog if int(r['level']) in d['train_levels']]
            rng=np.random.default_rng(d['seed']);train_n=0;episode_n=0
            if checkpoint.exists():
                agent,replay,meta=SACAgent.load(checkpoint,device=d['learner_device'])
                if meta['config_sha256']!=m['config_sha256']:raise ValueError('Checkpoint config mismatch')
                if agent.obs_dim!=len(features) or agent.config!=effective or replay is None:raise ValueError('Checkpoint learner/feature/budget/replay mismatch')
                if meta.get('feature_schema')!=feature_metadata['feature_schema']:raise ValueError('Checkpoint feature schema mismatch')
                train_n=meta['train_decisions'];episode_n=meta['episodes'];rng.bit_generator.state=meta['driver_rng']
                ensure_candidates(run,agent,meta,d['checkpoint_milestones'],(cfg['evaluation']['horizon']+4)//5)
            else:
                agent=SACAgent(len(features),effective,device=d['learner_device'],seed=d['seed'])
                replay=ReplayBuffer(d['replay_capacity'],len(features),seed=d['seed'])
            begin=time.monotonic();initial_n=train_n;metrics={}
            while train_n<d['train_decisions']:
                row=train_rows[episode_n%len(train_rows)]
                init=int(rng.choice(d['train_init_indices']));ep=ep_spec(row,init,episode_n+100)
                eligible_dual=train_n>=d['warmup_decisions']
                obs=env.reset(ep)
                while not env.done:
                    noise=rng.uniform(-effective.action_bound,effective.action_bound,effective.action_dim).astype(np.float32) if train_n<d['warmup_decisions'] else agent.act(obs)
                    next_obs,reward,cost,done,_=env.step(noise,cbf=True)
                    replay.add(obs,noise,reward,cost,np.zeros_like(obs) if done else next_obs,done)
                    train_n+=1;obs=next_obs
                    if train_n>=d['warmup_decisions']:metrics=agent.update(replay,batch_size=d['batch_size'],utd=d['utd'])
                    if train_n%50==0:
                        if d.get('debug_diagnostics',False) and train_n>=d['warmup_decisions'] and train_n%250==0:
                            from .diagnostics import diagnose_batch,sample_without_advancing
                            diagnostic=diagnose_batch(agent,sample_without_advancing(replay,128,agent.device))
                            tracker.log(diagnostic,step=train_n,phase='diagnostics')
                            save(run/'diagnostics'/f'decisions-{train_n:05d}.json',diagnostic)
                        elapsed=time.monotonic()-begin;rate=(train_n-initial_n)/max(elapsed,1e-9)
                        progress={'phase':'training','decisions':train_n,'episodes':episode_n,
                            'decisions_per_second':rate,'eta_seconds':max(0,d['train_decisions']-train_n)/max(rate,1e-9),
                            'elapsed_seconds':elapsed,'metrics':metrics,'gpu':gpu_snapshot()}
                        save(run/'training-progress.json',progress);print(json.dumps(progress),flush=True)
                        tracker.log({**metrics,'decisions_per_second':rate,'episodes':episode_n},step=train_n)
                record=env.summary();dual=agent.finish_episode(record['discounted_intervention_cost'],eligible=eligible_dual);episode_n+=1
                save(run/'training'/f'episode-{episode_n:05d}.json',dict(record,train_decisions=train_n,dual=dual,metrics=metrics))
                tracker.log({'episode_return':record['reward'],'episode_cost':record['discounted_intervention_cost'],
                    'episode_success':record['SR'],'lambda':agent.lagrange_multiplier,'eligible_dual':eligible_dual},step=train_n)
                env.close()
                milestones=[v for v in d['checkpoint_milestones'] if train_n>=v and not (run/'checkpoints'/f'decisions-{v:05d}.json').exists()]
                metadata={'config_sha256':m['config_sha256'],'train_decisions':train_n,'episodes':episode_n,
                    'driver_rng':rng.bit_generator.state,'feature_dim':len(features),'feature_schema':feature_metadata['feature_schema'],
                    'policy_metadata':feature_metadata,'mode':'B','collision_weight':0.,'base_frozen':True}
                if episode_n%d['checkpoint_every_episodes']==0 or milestones or train_n>=d['train_decisions']:
                    agent.save(checkpoint,replay=replay,metadata=metadata)
                if milestones:
                    created=ensure_candidates(run,agent,metadata,d['checkpoint_milestones'],(cfg['evaluation']['horizon']+4)//5)
                    for milestone in created:
                        tracker.event('checkpoint_saved',milestone=milestone,actual_decisions=train_n,
                                      path=str(run/'checkpoints'/f'decisions-{milestone:05d}.pt'))
            before=agent.act(features,deterministic=True)
            loaded,_,_=SACAgent.load(checkpoint,device=d['learner_device'])
            after=loaded.act(features,deterministic=True)
            if not np.array_equal(before,after):raise RuntimeError('Checkpoint reload changed deterministic action')
            save(run/'reload-check.json',{'passed':True,'train_decisions':train_n,'checkpoint':str(checkpoint),'checkpoint_sha256':digest(checkpoint)})
            save(run/'training-complete.json',{'complete':True,'decisions':train_n,'episodes':episode_n,
                'actor_updates':agent.actor_updates,'critic_updates':agent.critic_updates})
            tracker.event('stage_completed',stage='train',decisions=train_n,episodes=episode_n)
        finally:env.close()


def gpu_snapshot():
    p=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True)
    return p.stdout.strip()


def require_registered_gpu(name, dsrl, phase):
    """Explicit hardware-controlled follow-ups; historical default stays H200."""
    key = 'training_hardware' if phase == 'train' else 'evaluation_hardware'
    expected = dsrl.get(key, 'H200')
    if expected not in ('H200', 'A100') or expected not in name:
        raise RuntimeError(f'{phase} requires registered {expected}; got {name}')


def run_job(run,phase):
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('GPU execution requires Slurm')
    cfg,m=validate(run)
    done_file={'calibrate':'budget_calibration/summary.json','train':'training-complete.json','evaluate':'comparison.json'}[phase]
    if (run/done_file).exists():print('Already complete');return 0
    # Driver-level allocation guard before loading the 12 GB policy.
    cuda=ctypes.CDLL('libcuda.so.1')
    if cuda.cuInit(0):raise RuntimeError('CUDA driver initialization failed')
    count=ctypes.c_int()
    if cuda.cuDeviceGetCount(ctypes.byref(count)) or count.value!=1:raise RuntimeError('Expected exactly one allocated GPU')
    name=ctypes.create_string_buffer(256)
    if cuda.cuDeviceGetName(name,len(name),0):raise RuntimeError('Cannot inspect allocated GPU')
    require_registered_gpu(name.value.decode(),cfg['dsrl'],phase)
    for shard in m['checkpoint']['files']:
        if digest(ROOT/cfg['checkpoint']/shard['path'])!=shard['sha256']:raise ValueError('Official checkpoint content changed')
    save(run/f'preflight-{phase}.json',{'passed':True,'gpu_name':name.value.decode(),'job':os.environ['SLURM_JOB_ID'],'full_checkpoint_sha256_verified':True})
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    save(run/f'started-{phase}.json',{'job':os.environ['SLURM_JOB_ID'],'host':socket.gethostname(),'time':time.time(),'gpu':gpu_snapshot()})
    processes=[]
    sidecar=None
    def stop(*unused):
        for proc in processes:
            if proc.poll() is None:proc.terminate()
        raise InterruptedError('Interrupted; restart at latest saved episode checkpoint')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    code=1
    try:
        tracking_env=runtime_env(True);tracking_env.pop('WANDB_MODE',None)
        with (run/f'tracking-{phase}.log').open('a') as tracking_log:
            sidecar=subprocess.Popen([str(ROOT/'.runtime/server/bin/python'),'-m','cbf_dsrl_v2.tracking','sync',str(run),'--follow'],env=tracking_env,stdout=tracking_log,stderr=subprocess.STDOUT)
            processes.append(sidecar)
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
            client=subprocess.Popen([str(ROOT/'.runtime/arena/bin/python'),'-m','cbf_dsrl_v2.runner','worker',str(run),
                '--port',str(port),'--phase',phase],env=runtime_env())
            processes.append(client);code=client.wait()
    except BaseException:
        save(run/f'infrastructure-error-{phase}.json',{'traceback':traceback.format_exc(),'time':time.time()});raise
    finally:
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        if sidecar and phase=='evaluate' and code==0:
            try:sidecar.wait(timeout=20)
            except subprocess.TimeoutExpired:pass
        for p in reversed(processes):
            if p.poll() is None:p.terminate()
            try:p.wait(timeout=20)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        save(run/f'finished-{phase}.json',{'exit_code':code,'time':time.time()})
        subprocess.run([sys.executable,str(ROOT/'scripts/rss_method_sweep.py'),'index'],check=False)
    return code


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run','worker']);p.add_argument('run',type=Path)
    p.add_argument('--smoke',action='store_true');p.add_argument('--branch',choices=['A','B','C','baseline'],default='B')
    p.add_argument('--fixed-lambda',type=float,default=1.0);p.add_argument('--port',type=int)
    p.add_argument('--sigma',type=float,default=.5);p.add_argument('--calibration-source',type=Path)
    p.add_argument('--group',default='rss-method-20261129');p.add_argument('--phase',choices=['calibrate','train','evaluate'],default='train')
    a=p.parse_args();run=a.run.resolve()
    if a.command=='prepare':prepare(run,a.smoke,a.branch,a.fixed_lambda,a.sigma,a.calibration_source,a.group)
    elif a.command=='run':
        try:code=run_job(run,a.phase)
        except BaseException:
            save(run/f'infrastructure-error-{a.phase}.json',{'traceback':traceback.format_exc(),'time':time.time()})
            save(run/f'finished-{a.phase}.json',{'exit_code':1,'time':time.time()})
            subprocess.run([sys.executable,str(ROOT/'scripts/rss_method_sweep.py'),'index'],check=False)
            raise
        raise SystemExit(code)
    else:evaluate_train(run,a.port,a.phase)


if __name__=='__main__':main()
