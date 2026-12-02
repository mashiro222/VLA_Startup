"""Read-only return, TD-target and actor-gradient diagnostics.

No optimizer steps, shared random draws or replay sampling state are changed.
Behavior-trajectory returns are not treated as on-policy Q ground truth.
"""
import copy
import numpy as np
import torch
from .learner import bellman_targets


def soft_trajectory_returns(rewards, log_probs, alpha, gamma):
    """Realized soft Q returns for one complete fixed-policy trajectory.

    Q(s_t,a_t) excludes the entropy of a_t and includes future action entropy.
    This is a sampled return, not the exact conditional expectation.
    """
    rewards=np.asarray(rewards,dtype=np.float64)
    log_probs=np.asarray(log_probs,dtype=np.float64)
    if rewards.ndim!=1 or rewards.size==0 or log_probs.shape!=rewards.shape:
        raise ValueError('Need aligned nonempty one-dimensional trajectory arrays')
    if not np.isfinite(rewards).all() or not np.isfinite(log_probs).all():
        raise ValueError('Trajectory values must be finite')
    if not np.isfinite(alpha) or alpha<0 or not 0<gamma<=1:
        raise ValueError('Invalid entropy coefficient or discount')
    values=np.empty_like(rewards);values[-1]=rewards[-1]
    for t in range(len(rewards)-2,-1,-1):
        values[t]=rewards[t]+gamma*(values[t+1]-alpha*log_probs[t+1])
    return values


def discounted_returns(costs, dones, gamma):
    """Return-to-go and valid mask; exclude unfinished tail trajectories."""
    costs=np.asarray(costs,dtype=np.float64)
    dones=np.asarray(dones,dtype=bool)
    if costs.shape!=dones.shape or costs.ndim!=1:
        raise ValueError('Costs and dones must be equal one-dimensional sequences')
    values=np.zeros(len(costs));valid=np.zeros(len(costs),dtype=bool)
    future=0.;complete=False
    for i in reversed(range(len(costs))):
        if dones[i]:future=0.;complete=True
        future=float(costs[i])+gamma*future
        values[i]=future;valid[i]=complete
    return values,valid


def sample_without_advancing(replay, batch_size, device):
    if replay is None or replay.size == 0:
        raise ValueError("Diagnostic requires a nonempty replay from a full resume checkpoint")
    state=copy.deepcopy(replay.rng.bit_generator.state)
    try:return replay.sample(batch_size,device)
    finally:replay.rng.bit_generator.state=state


def diagnose_batch(agent, batch, seed=2718):
    """Inspect fixed samples, including decomposed actor-parameter gradients."""
    generator=torch.Generator(device=agent.device).manual_seed(seed)
    obs=batch['obs'];cfg=agent.config
    result={}
    def stats(name,x):
        x=x.detach().float()
        if not torch.isfinite(x).all():raise FloatingPointError(name)
        result[name+'_mean']=float(x.mean())
        result[name+'_min']=float(x.min());result[name+'_max']=float(x.max())
        result[name+'_std']=float(x.std(unbiased=False))
    with torch.no_grad():
        na,nlp=agent.actor.sample(batch['next_obs'],generator)
        nr=agent.target_reward_critic(batch['next_obs'],na)
        nc=agent.target_cost_critic(batch['next_obs'],na)
        yr,yc=bellman_targets(batch['rewards'],batch['costs'],batch['dones'],nr,nc,nlp,
                              agent.alpha,cfg.gamma,cfg.gamma_c,
                              reward_reduction=cfg.reward_target_reduction,
                              cost_reduction=cfg.cost_target_reduction)
        cr=agent.cost_critic(obs,batch['actions']);rr=agent.reward_critic(obs,batch['actions'])
        stats('cost_target',yc);stats('reward_target',yr)
        stats('cost_q_replay',cr.max(0).values);stats('reward_q_replay',rr.min(0).values)
        stats('cost_ensemble_spread',cr.max(0).values-cr.min(0).values)
        stats('reward_ensemble_spread',rr.max(0).values-rr.min(0).values)
        stats('cost_td_residual',cr-yc.unsqueeze(0))
        done=batch['dones'].bool()
        result['terminal_fraction']=float(done.float().mean())
        result['terminal_cost_target_error_max']=float((yc[done]-batch['costs'][done]).abs().max()) if done.any() else 0.
        result['terminal_reward_target_error_max']=float((yr[done]-batch['rewards'][done]).abs().max()) if done.any() else 0.
        result['terminal_next_obs_abs_max']=float(batch['next_obs'][done].abs().max()) if done.any() else 0.
    action,lp=agent.actor.sample(obs,generator)
    qr=agent.reward_critic(obs,action).min(0).values
    qc=agent.cost_critic(obs,action).max(0).values
    stats('cost_q_actor',qc);stats('reward_q_actor',qr)
    result['noise_saturated_fraction']=float((action.detach().abs()>.99*cfg.action_bound).float().mean())
    parameters=list(agent.actor.parameters())
    vectors={}
    for name,loss in [('reward',-qr.mean()),('cost',qc.mean()),('entropy',agent.alpha.detach()*lp.mean())]:
        gs=torch.autograd.grad(loss,parameters,retain_graph=True)
        vector=torch.cat([g.reshape(-1) for g in gs]);vectors[name]=vector
        result['actor_grad_'+name+'_norm']=float(vector.norm())
        if not torch.isfinite(vector).all():raise FloatingPointError('actor '+name+' gradient')
    weighted=vectors['cost']*agent.lagrange_multiplier
    result['actor_grad_weighted_cost_norm']=float(weighted.norm())
    result['actor_grad_total_norm']=float((vectors['reward']+weighted+vectors['entropy']).norm())
    denom=vectors['reward'].norm()*vectors['cost'].norm()
    result['actor_grad_reward_cost_cosine']=float(torch.dot(vectors['reward'],vectors['cost'])/denom) if denom>0 else 0.
    action_grad=torch.autograd.grad(qc.sum(),action)[0]
    stats('cost_noise_gradient_norm',action_grad.norm(dim=-1))
    return result


def load_audit_resume(resume_path, policy_path, device='cpu'):
    """Require replay and exact equality with the selected policy training state."""
    from .learner import SACAgent
    agent, replay, metadata = SACAgent.load(resume_path, device=device, restore_rng=False)
    if replay is None or replay.size == 0:
        raise ValueError('Audit requires a full resume checkpoint with nonempty replay')
    policy = torch.load(policy_path, map_location='cpu', weights_only=False)
    if metadata != policy['metadata']:
        raise ValueError('Resume and policy checkpoint metadata differ')
    for name, expected in policy['networks'].items():
        actual = getattr(agent, name).state_dict()
        if actual.keys() != expected.keys() or any(not torch.equal(actual[k].cpu(), expected[k]) for k in expected):
            raise ValueError('Resume and policy network mismatch: ' + name)
    for key in ('critic_updates', 'actor_updates', 'episodes', 'lagrange_multiplier'):
        if getattr(agent, key) != policy[key]:
            raise ValueError('Resume and policy training state mismatch: ' + key)
    if not torch.equal(agent.log_alpha.detach().cpu(), policy['log_alpha']):
        raise ValueError('Resume and policy entropy state mismatch')
    return agent, replay, metadata
