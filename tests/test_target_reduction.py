"""Known-value target oracles and actual optimizer/configuration wiring."""
import numpy as np
import pytest
import torch
from cbf_dsrl_v2.learner import SACAgent, SACConfig, ReplayBuffer, bellman_targets

torch.set_num_threads(1)


def test_terminal_mask_and_soft_reward_are_preserved():
    rewards=torch.tensor([-1., 3.]);costs=torch.tensor([.25,.75]);dones=torch.tensor([0.,1.])
    qr=torch.tensor([[1.,1e5],[3.,-1e5],[5.,100.]])
    qc=torch.tensor([[2.,1e5],[4.,-1e5],[9.,100.]])
    logp=torch.tensor([-2.,1000.])
    legacy=bellman_targets(rewards,costs,dones,qr,qc,logp,.2,.5,.5)
    mean=bellman_targets(rewards,costs,dones,qr,qc,logp,.2,.5,.5,
                         reward_reduction='mean',cost_reduction='mean')
    torch.testing.assert_close(legacy[0],torch.tensor([-.3,3.]))
    torch.testing.assert_close(legacy[1],torch.tensor([4.75,.75]))
    torch.testing.assert_close(mean[0],torch.tensor([.7,3.]))
    torch.testing.assert_close(mean[1],torch.tensor([2.75,.75]))


@pytest.mark.parametrize('reduction', ['legacy','mean','mean_critic_ln'])
def test_actual_update_uses_registered_target_rules_and_resume(tmp_path,reduction):
    kwargs={} if reduction=='legacy' else dict(reward_target_reduction='mean',cost_target_reduction='mean')
    cfg=SACConfig(budget=1.,action_dim=2,hidden_dim=4,hidden_layers=1,ensemble_size=3,
                  gamma=.5,gamma_c=.5,utd=1,critic_layer_norm=(reduction=='mean_critic_ln'),**kwargs)
    agent=SACAgent(3,cfg,seed=7)
    with torch.no_grad():
        for name,values in [('reward_critic',[1.,3.,5.]),('target_reward_critic',[1.,3.,5.]),
                            ('cost_critic',[2.,4.,9.]),('target_cost_critic',[2.,4.,9.])]:
            net=getattr(agent,name)
            for p in net.parameters():p.zero_()
            net.net[-1].bias.copy_(torch.tensor(values).reshape(3,1,1))
    replay=ReplayBuffer(4,3,2,seed=3)
    for _ in range(4):replay.add(np.zeros(3),np.zeros(2),-1.,.25,np.zeros(3),False)
    original=agent.actor.sample
    calls=0
    def controlled_first_draw(obs,*args,**kw):
        nonlocal calls
        calls+=1
        if calls==1:return torch.zeros(len(obs),2),torch.zeros(len(obs))
        return original(obs,*args,**kw)
    agent.actor.sample=controlled_first_draw
    metrics=agent.update(replay,4)
    reward_target=-.5 if reduction=='legacy' else .5
    cost_target=4.75 if reduction=='legacy' else 2.75
    assert metrics['reward_critic_loss']==pytest.approx(np.mean((np.array([1,3,5])-reward_target)**2))
    assert metrics['cost_critic_loss']==pytest.approx(np.mean((np.array([2,4,9])-cost_target)**2))
    agent.actor.sample=original
    checkpoint=tmp_path/'resume.pt';agent.save(checkpoint,replay=replay)
    restored,buffer,_=SACAgent.load(checkpoint)
    assert restored.config==cfg
    assert agent.update(replay,4)==restored.update(buffer,4)


def test_old_checkpoint_defaults_keep_original_target_rules(tmp_path):
    agent=SACAgent(3,SACConfig(budget=1.,action_dim=2,hidden_dim=4,hidden_layers=1,ensemble_size=2))
    checkpoint=tmp_path/'legacy.pt';agent.save(checkpoint)
    saved=torch.load(checkpoint,weights_only=False)
    del saved['config']['reward_target_reduction'];del saved['config']['cost_target_reduction']
    torch.save(saved,checkpoint)
    restored,_,_=SACAgent.load(checkpoint)
    assert restored.config.reward_target_reduction=='min'
    assert restored.config.cost_target_reduction=='max'
    np.testing.assert_array_equal(agent.act(np.zeros(3),True),restored.act(np.zeros(3),True))


@pytest.mark.parametrize('kwargs',[{'reward_target_reduction':'max'},{'cost_target_reduction':'min'}])
def test_unsupported_reductions_rejected(kwargs):
    with pytest.raises(ValueError):SACConfig(budget=1.,**kwargs)


def test_soft_return_excludes_current_action_entropy_and_ends_at_terminal():
    from cbf_dsrl_v2.diagnostics import soft_trajectory_returns
    values=soft_trajectory_returns([1.,2.,3.],[-999.,-2.,-4.],.2,.5)
    np.testing.assert_allclose(values,[3.15,3.9,3.])
    assert soft_trajectory_returns([3.],[999.],100.,.999).tolist()==[3.]
    np.testing.assert_allclose(soft_trajectory_returns([1,2,3],[50,60,70],0.,.5),[2.75,3.5,3.])
