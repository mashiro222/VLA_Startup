"""Continuation preserves learning state and rejects silent scientific changes."""
import copy
from dataclasses import asdict
import json
from pathlib import Path
import sys
import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from extend_critic_training import config_for, assert_schedule_only, rebind_checkpoint, assert_identical
from cbf_static.common import digest
from cbf_dsrl_v2.learner import SACAgent, SACConfig, ReplayBuffer

torch.set_num_threads(1)


def fixture_config():
    return {'filter':{'gamma':.3},'dsrl':{'group':'old','variant':'old','branch':'B',
        'train_decisions':5000,'checkpoint_milestones':[2500,5000],
        'debug_development_only':True,'sigma_action':.3,'train_init_indices':list(range(10,40)),
        'learner':{'lambda_mode':'auto','initial_lambda':.01,'actor_layer_norm':False,'critic_layer_norm':True}}}


def test_only_registered_changes_and_matched_controls():
    old=fixture_config();new=config_for(old,'B');assert_schedule_only(old,new)
    both=config_for(old,'B-actorLN');both['dsrl']['learner']['actor_layer_norm']=False
    both['dsrl']['variant']='B'
    assert both==new
    fixed=config_for(old,'C-l001')
    assert fixed['dsrl']['learner']['lambda_mode']=='fixed'
    assert fixed['dsrl']['learner']['initial_lambda']==.01
    assert fixed['dsrl']['learner']['actor_layer_norm'] is False
    assert old==fixture_config()


@pytest.mark.parametrize('mutation',['sigma','lambda','split'])
def test_unsafe_continuation_is_rejected(mutation):
    old=fixture_config();new=config_for(old,'B')
    if mutation=='sigma':new['dsrl']['sigma_action']=.5
    if mutation=='lambda':new['dsrl']['learner']['lambda_mode']='fixed'
    if mutation=='split':new['dsrl']['train_init_indices'].append(0)
    with pytest.raises(ValueError,match='more than'): assert_schedule_only(old,new)


def test_full_state_transplant_and_next_updates_are_exact(tmp_path):
    cfg=SACConfig(budget=.2,action_dim=2,hidden_dim=8,hidden_layers=2,ensemble_size=3,
        critic_layer_norm=True,reward_target_reduction='mean',cost_target_reduction='mean',
        lambda_min_episodes=2,lambda_window=2)
    agent=SACAgent(3,cfg,seed=7);replay=ReplayBuffer(16,3,2,seed=11)
    for i in range(16):replay.add(np.ones(3)*i,np.ones(2)*.1,-1.,.5,np.ones(3)*(i+1),i%4==0)
    for _ in range(3):agent.update(replay,4,utd=2)
    agent.finish_episode(.8);agent.finish_episode(.7)
    source=tmp_path/'source.pt';dest=tmp_path/'destination.pt'
    agent.save(source,replay=replay,metadata={'config_sha256':'old','train_decisions':16,'episodes':2,
        'driver_rng':np.random.default_rng(17).bit_generator.state})
    sha=digest(source)
    result=rebind_checkpoint(source,dest,'old','new',sha)
    assert digest(source)==sha and result['exact_training_state_verified']
    original=torch.load(source,weights_only=False);restored=torch.load(dest,weights_only=False)
    restored['metadata']['config_sha256']='old';assert_identical(original,restored)
    left,lb,_=SACAgent.load(source);right,rb,meta=SACAgent.load(dest)
    assert meta['config_sha256']=='new' and left.lagrange_multiplier==right.lagrange_multiplier
    assert left.update(lb,4,utd=2)==right.update(rb,4,utd=2)
    assert left.finish_episode(.4)==right.finish_episode(.4)
    with pytest.raises(FileExistsError):rebind_checkpoint(source,dest,'old','new',sha)
    with pytest.raises(ValueError,match='Parent checkpoint'):rebind_checkpoint(source,tmp_path/'bad.pt','old','new','wrong')


def test_fixed_point_zero_one_dual_never_updates():
    a=SACAgent(3,SACConfig(budget=.2,action_dim=2,hidden_dim=4,hidden_layers=1,
        ensemble_size=2,lambda_mode='fixed',initial_lambda=.01,lambda_min_episodes=2,lambda_window=2))
    for _ in range(20):
        a.finish_episode(25.)
        assert a.lagrange_multiplier==.01
