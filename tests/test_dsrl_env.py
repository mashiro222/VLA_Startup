import copy
import numpy as np
import pytest
from cbf_dsrl.env import bounded_intervention,NoiseEnv


def test_intervention_units_and_bounds():
    a=np.zeros(7);b=np.zeros(7);b[0]=.2
    # Physical correction=.002m, sigma=.002m => 1-exp(-1).
    assert bounded_intervention(a,b,.01,.002)==pytest.approx(1-np.exp(-1))
    assert bounded_intervention(a,a,.01,.002)==0
    assert bounded_intervention(a,b,.01,.002)==bounded_intervention(a,b,.02,.004)
    b[0]=100
    assert 0<=bounded_intervention(a,b,.01,.002)<=1
    with pytest.raises(ValueError):bounded_intervention(a,b,.01,0)


def test_cost_ignores_rotation_and_gripper():
    a=np.zeros(7);b=a.copy();b[3:]=100
    assert bounded_intervention(a,b,.01,.002)==0


def test_partial_episode_refuses_score():
    env=NoiseEnv({},None);env.done=False
    with pytest.raises(RuntimeError,match='Partial'):env.summary()


def test_feature_rng_drift_rejected():
    class Client:
        def infer(self,r):return {'features':np.ones(4),'__vla_rng':[0,99]}
    env=NoiseEnv({},Client());env.rng=[0,1];env.observation=lambda:{}
    with pytest.raises(RuntimeError,match='advanced'):env.features()


def test_runtime_preserves_allocated_egl_selection(monkeypatch):
    from cbf_dsrl.runner import runtime_env
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','3')
    monkeypatch.setenv('MUJOCO_EGL_DEVICE_ID','0')
    env=runtime_env()
    assert env['CUDA_VISIBLE_DEVICES']=='3'
    assert 'MUJOCO_EGL_DEVICE_ID' not in env


def test_cached_episode_cannot_change_population_or_checkpoint():
    from cbf_dsrl.runner import require_record
    ep={'level':1,'task_id':0,'init_index':40,'seed':1}
    row=dict(ep,arm='learned_cbf',config_sha256='cfg',policy_identity='noise:a',
             success=True,SR=1,CC=0.,discounted_intervention_cost=.1,wall_seconds=3.)
    require_record(row,ep,'learned_cbf','cfg','noise:a')
    with pytest.raises(ValueError):require_record(row,ep,'learned_cbf','cfg','noise:b')
    with pytest.raises(ValueError):require_record(row,dict(ep,task_id=1),'learned_cbf','cfg','noise:a')


def test_remaining_horizon_is_observed():
    class Client:
        def infer(self,r):return {'features':np.ones(4),'__vla_rng':[0,1]}
    env=NoiseEnv({'evaluation':{'horizon':300}},Client());env.rng=[0,1];env.observation=lambda:{}
    env.steps=0;assert env.features()[-1]==1.
    env.steps=150;assert env.features()[-1]==.5
