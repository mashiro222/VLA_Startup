"""LayerNorm regression: independent ensembles, exact resume and old schemas."""
from dataclasses import replace
import numpy as np
import pytest
import torch
from cbf_dsrl_v2.learner import SACAgent, SACConfig, ReplayBuffer, _EnsembleLayerNorm

torch.set_num_threads(1)


def config(**kwargs):
    return SACConfig(budget=1., action_dim=3, hidden_dim=8, hidden_layers=2,
                     ensemble_size=2, utd=1, **kwargs)


def test_ensemble_norm_matches_independent_torch_modules_and_gradients():
    torch.manual_seed(4)
    x=torch.randn(2,5,8,requires_grad=True)
    layer=_EnsembleLayerNorm(2,8,eps=1e-6)
    with torch.no_grad():
        layer.weight.uniform_(.5,1.5);layer.bias.uniform_(-.2,.2)
    ys=[]
    for i in range(2):
        norm=torch.nn.LayerNorm(8,eps=1e-6)
        with torch.no_grad():
            norm.weight.copy_(layer.weight[i,0]);norm.bias.copy_(layer.bias[i,0])
        ys.append(norm(x[i]))
    expected=torch.stack(ys)
    actual=layer(x)
    torch.testing.assert_close(actual,expected)
    grad=torch.autograd.grad(actual[0].square().sum(),x)[0]
    assert torch.count_nonzero(grad[1])==0
    altered=x.detach().clone();altered[1]*=100
    torch.testing.assert_close(layer(altered)[0],actual.detach()[0])
    with torch.no_grad():layer.weight[1]*=10
    torch.testing.assert_close(layer(x)[0],actual.detach()[0])


def test_layernorm_exact_resume_and_finite_updates(tmp_path):
    cfg=config(actor_layer_norm=True,critic_layer_norm=True)
    a=SACAgent(6,cfg,seed=7);r=ReplayBuffer(32,6,3,seed=8)
    rng=np.random.default_rng(2)
    for i in range(32):
        done=(i%4)==3
        r.add(rng.normal(size=6),rng.uniform(-1,1,3),-1.,.2,
              np.zeros(6) if done else rng.normal(size=6),done)
    for _ in range(3):a.update(r,8)
    path=tmp_path/'ln.pt';a.save(path,replay=r)
    b,r2,_=SACAgent.load(path)
    ma=a.update(r,8);mb=b.update(r2,8)
    assert ma==mb
    for p,q in zip(a.actor.parameters(),b.actor.parameters()):assert torch.equal(p,q)
    assert sum(isinstance(m,torch.nn.LayerNorm) for m in a.actor.modules())==2
    assert sum(isinstance(m,_EnsembleLayerNorm) for m in a.cost_critic.modules())==2


def test_legacy_checkpoint_without_ln_fields_loads_without_behavior_change(tmp_path):
    a=SACAgent(6,config(),seed=7);path=tmp_path/'old.pt';a.save(path)
    payload=torch.load(path,weights_only=False)
    for k in ['actor_layer_norm','critic_layer_norm','layer_norm_eps']:del payload['config'][k]
    torch.save(payload,path)
    b,_,_=SACAgent.load(path)
    assert not b.config.actor_layer_norm and not b.config.critic_layer_norm
    np.testing.assert_array_equal(a.act(np.zeros(6),True),b.act(np.zeros(6),True))


def test_layernorm_does_not_mix_batch_examples():
    a=SACAgent(6,config(actor_layer_norm=True,critic_layer_norm=True),seed=7)
    obs=torch.randn(3,6);z=torch.randn(3,3)
    first=a.cost_critic(obs[:1],z[:1]);all_rows=a.cost_critic(obs,z)
    torch.testing.assert_close(first,all_rows[:,:1])


@pytest.mark.parametrize('value',[0.,-1.,float('nan')])
def test_invalid_epsilon(value):
    with pytest.raises(ValueError):config(layer_norm_eps=value)


def test_diagnostics_preserve_rng_parameters_and_next_update():
    from cbf_dsrl_v2.diagnostics import diagnose_batch,sample_without_advancing
    a=SACAgent(6,config(actor_layer_norm=True,critic_layer_norm=True),seed=7)
    b=SACAgent(6,a.config,seed=7)
    r=ReplayBuffer(16,6,3,seed=8);s=ReplayBuffer(16,6,3,seed=8)
    rng=np.random.default_rng(3)
    for i in range(16):
        args=(rng.normal(size=6),rng.uniform(-1,1,3),-1.,.1,np.zeros(6),i%3==2)
        r.add(*args);s.add(*args)
    report=diagnose_batch(a,sample_without_advancing(r,8,a.device))
    assert report['terminal_cost_target_error_max']==0
    assert report['terminal_reward_target_error_max']==0
    assert a.update(r,8)==b.update(s,8)


def test_discounted_returns_excludes_incomplete_tail():
    from cbf_dsrl_v2.diagnostics import discounted_returns
    values,valid=discounted_returns([.1,.2,.3,.4],[False,True,False,False],.9)
    np.testing.assert_allclose(values[:2],[.28,.2])
    assert valid.tolist()==[True,True,False,False]


def test_audit_requires_replay_and_exact_matching_policy(tmp_path):
    from cbf_dsrl_v2.diagnostics import load_audit_resume,sample_without_advancing
    a=SACAgent(6,config(),seed=7);r=ReplayBuffer(16,6,3,seed=8)
    r.add(np.zeros(6),np.zeros(3),0.,.1,np.zeros(6),True)
    policy=tmp_path/'policy.pt';resume=tmp_path/'resume.pt'
    a.save(policy,metadata={'train_decisions':1})
    a.save(resume,replay=r,metadata={'train_decisions':1})
    _,restored,metadata=load_audit_resume(resume,policy)
    assert restored.size==1 and metadata['train_decisions']==1
    with pytest.raises(ValueError,match='full resume'):load_audit_resume(policy,policy)
    with pytest.raises(ValueError,match='nonempty replay'):sample_without_advancing(None,8,'cpu')
    with torch.no_grad():next(a.actor.parameters()).add_(1.)
    a.save(resume,replay=r,metadata={'train_decisions':1})
    with pytest.raises(ValueError,match='network mismatch'):load_audit_resume(resume,policy)
