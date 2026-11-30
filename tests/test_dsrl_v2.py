"""Behavioral regression tests; run on a Slurm CPU allocation, no policy/simulator."""
from dataclasses import asdict,replace
import json
import numpy as np
import pytest
import torch
from cbf_dsrl_v2.env import legal_nominal,project_nominal,bounded_intervention
from cbf_dsrl_v2.learner import SACConfig,SACAgent,ReplayBuffer
from cbf_dsrl_v2.config import learner_config,configure_branch,validate_settings
from cbf_dsrl_v2.metrics import intervention_metrics

torch.set_num_threads(1)


def settings(branch='B'):
    result=dict(gamma=.999,gamma_c=.999,utd=20,train_init_indices=list(range(10,40)),
        dev_init_indices=list(range(40,50)),eval_init_indices=list(range(10)),
        calibration_init_indices=list(range(10,15)),train_levels=[1],tasks=list(range(5)),
        mode='B',collision_weight=0,sigma_action=.5,warmup_decisions=1000,
        batch_size=256,replay_capacity=20000)
    return configure_branch(result,branch)


def tiny(**kw):
    return SACConfig(budget=1,action_dim=3,hidden_dim=8,hidden_layers=1,ensemble_size=2,
                     lambda_window=2,lambda_min_episodes=2,utd=1,**kw)


def test_clipping_is_not_intervention_when_barrier_inactive():
    raw=np.array([1.1,0,0,2,-3,.5,-1.])
    nominal,projected,diag=project_nominal(raw,np.zeros(3),np.empty((0,3)),np.empty((0,3,3)),[],{'action_scale_m':1})
    assert nominal[0]==projected[0]==1
    np.testing.assert_array_equal(nominal[3:],raw[3:])
    assert raw[0]==1.1
    assert bounded_intervention(nominal,projected,1,.5)==0
    assert bounded_intervention(raw,projected,1,.5)>0


def test_clip_before_qp_changes_oblique_projection(monkeypatch):
    import cbf_static.filter as original
    monkeypatch.setattr(original,'barrier',lambda *a:(np.array([.5]),np.array([[-1.,-1.,0.]])))
    cfg=dict(action_scale_m=1,gamma=1,qp_tolerance=1e-10,active_tolerance=1e-7)
    raw=np.array([2.,0,0,0,0,0,-1])
    args=(np.zeros(3),np.zeros((1,3)),np.zeros((1,3,3)),[0],cfg)
    old,_=original.filter_action(raw,*args)
    nominal,new,diag=project_nominal(raw,*args)
    np.testing.assert_allclose(old[:2],[1,-.5],atol=1e-6)
    np.testing.assert_allclose(new[:2],[.75,-.25],atol=1e-6)
    assert not diag['solver_failed']
    assert new[0]+new[1]<=.5+1e-7


@pytest.mark.parametrize('branch,mode,value',[('A','off',0),('B','auto',.01),('C','fixed',1)])
def test_branch_configuration_reaches_learner(branch,mode,value):
    d=settings(branch);validate_settings(d)
    d['learner']['actor_lr']=7e-5;d['learner']['lambda_lr']=.003
    cfg=learner_config(d,2)
    assert cfg.actor_lr==7e-5 and cfg.lambda_lr==.003
    assert cfg.lambda_mode==mode and cfg.initial_lambda==value
    del d['learner']['critic_lr']
    with pytest.raises(ValueError,match='Missing'):learner_config(d,2)


def test_invalid_splits_and_different_discounts_rejected():
    d=settings();d['eval_init_indices']=[10]
    with pytest.raises(ValueError,match='disjoint'):validate_settings(d)
    d=settings();d['learner']['gamma_c']=.9
    with pytest.raises(ValueError,match='mismatch'):learner_config(d,1)


@pytest.mark.parametrize('mode,value',[('off',0),('fixed',1.0)])
def test_fixed_and_disabled_lambda_do_not_drift(mode,value):
    a=SACAgent(4,tiny(lambda_mode=mode,initial_lambda=value))
    for cost in [100,0,50,90,0,0]:a.finish_episode(cost)
    assert a.lagrange_multiplier==value


def test_dual_ignores_warmup_waits_for_window_then_updates():
    a=SACAgent(4,tiny(lambda_lr=.1))
    a.finish_episode(999,eligible=False)
    assert not a.episode_costs and a.lagrange_multiplier==.01
    assert not a.finish_episode(3)['dual_updated']
    assert a.finish_episode(3)['dual_updated']
    assert a.lagrange_multiplier==pytest.approx(.21)
    a.finish_episode(0);a.finish_episode(0)
    assert a.lagrange_multiplier==pytest.approx(.16)


def test_metrics_separate_magnitude_duration_and_clipping():
    m=intervention_metrics([0,.02,.03,0,.04],[0,.1,.2,0,.3],[.1,0,0,0,0],
                           np.zeros((5,8)),.01,.01,window=3)
    assert m['intervention_steps']==3 and m['intervention_events']==2
    assert m['intervention_frequency']==.6 and m['clipping_steps']==1
    assert m['cumulative_intervention_action']==pytest.approx(.09)
    assert m['mean_intervention_m']==pytest.approx(.00018)
    assert m['low_motion_window_fraction']==1


def test_new_checkpoint_preserves_dual_config_and_exact_resume(tmp_path):
    a=SACAgent(4,tiny(),seed=7);replay=ReplayBuffer(8,4,3,seed=4)
    for i in range(8):replay.add(np.ones(4)*i,np.zeros(3),-1,.2,np.ones(4)*(i+1),i==7)
    a.update(replay,batch_size=4);a.finish_episode(2)
    p=tmp_path/'agent.pt';a.save(p,replay,{'version':'v2'})
    expected=a.act(np.ones(4));expected_update=a.update(replay,batch_size=4)
    b,buffer,meta=SACAgent.load(p)
    assert b.config==a.config and list(b.episode_costs)==[2]
    np.testing.assert_array_equal(expected,b.act(np.ones(4)))
    assert b.update(buffer,batch_size=4)==expected_update


def test_frozen_historical_sources_unchanged():
    from pathlib import Path
    import hashlib
    root=Path(__file__).resolve().parents[1]
    files=json.loads((root/'reports/method-implementation-20261129/historical-source-hashes.json').read_text())
    for path,expected in files.items():assert hashlib.sha256((root/path).read_bytes()).hexdigest()==expected


@pytest.mark.parametrize('cbf',[True,False])
def test_env_records_executed_cost_separately_from_shadow_and_clipping(monkeypatch,cbf):
    import sys,time,types
    from cbf_dsrl_v2.env import NoiseEnv
    adapter=types.ModuleType('arena_startup.adapter')
    adapter.action_chunk=lambda response,k:response['actions']
    adapter.policy_state=lambda obs:np.zeros(8)
    eval_cost=types.ModuleType('vla_arena.vla_arena.utils.eval_cost')
    eval_cost.is_success_done=lambda done,info:bool(info.get('success',done))
    eval_cost.get_timeout_final_cost=lambda env:0
    monkeypatch.setitem(sys.modules,'arena_startup.adapter',adapter)
    monkeypatch.setitem(sys.modules,'vla_arena.vla_arena.utils.eval_cost',eval_cost)
    import cbf_static.filter as original
    monkeypatch.setattr(original,'barrier',lambda *a:(np.array([.5]),np.array([[-1.,-1.,0.]])))
    raw=np.array([2.,0,0,0,0,0,-1.])
    client=types.SimpleNamespace(infer=lambda request:{'actions':[raw],'__vla_rng':[0,2]})
    cfg={'evaluation':{'replan_steps':1,'horizon':1,'hz':20},
         'filter':{'action_scale_m':1,'gamma':1,'qp_tolerance':1e-10,'active_tolerance':1e-7},
         'dsrl':{'sigma_action':.5,'gamma_c':.999,'intervention_epsilon_action':.01}}
    env=NoiseEnv(cfg,client)
    env.env=types.SimpleNamespace(step=lambda action:({},0,True,{'cost':0,'success':True}))
    env.scene=types.SimpleNamespace(ellipsoids=lambda:(np.zeros((1,3)),np.zeros((1,3,3))),
        eef=lambda:np.zeros(3),rotation=np.eye(3),begin_step=lambda:None)
    env.observation=lambda:{};env.obs={};env.rng=[0,1];env.episode={}
    for key in ('raw_actions','nominal_actions','projected_actions','step_costs','clipping',
                'shadow_corrections','qp_statuses','states','actions','collisions','corrections','costs'):
        setattr(env,key,[])
    for key in ('filter_seconds','inference_seconds','solver_failures','counterfactual_solver_failures',
                'steps','decisions','cc','discounted_cost','reward'):setattr(env,key,0)
    env.done=False;env.success=False;env.applied_cbf=None;env.video=None;env.started=time.monotonic()
    _,reward,cost,done,_=env.step(cbf=cbf)
    assert done and reward==0 and env.clipping==[1.]
    np.testing.assert_allclose(env.projected_actions[0][:2],[.75,-.25],atol=1e-6)
    assert cost==pytest.approx(1-np.exp(-.5) if cbf else 0,abs=1e-6)
    np.testing.assert_allclose(env.actions[0],env.projected_actions[0] if cbf else raw)
    summary=env.summary()
    assert summary['intervention_steps']==int(cbf) and summary['safe_SR']==1
    assert env.shadow_corrections[0]>0 and summary['clipping_steps']==1
