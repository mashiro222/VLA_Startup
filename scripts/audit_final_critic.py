"""Read-only final-checkpoint gradients and physical cost bounds, inside Slurm."""
import argparse
import json
import os
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cbf_static.common import digest, save


def audit(run, output, milestone=5000):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run this ML diagnostic inside a Slurm allocation')
    import numpy as np
    import torch
    from cbf_dsrl_v2.diagnostics import load_audit_resume, diagnose_batch
    from cbf_dsrl_v2.learner import bellman_targets

    torch.set_num_threads(1)
    config = json.loads((run/'config.json').read_text())
    from cbf_dsrl_v2.runner import require_registered_gpu
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    require_registered_gpu(torch.cuda.get_device_name(0),config['dsrl'],'train')
    resume, policy = run/'checkpoints/latest.pt', run/'checkpoints'/f'decisions-{milestone:05d}.pt'
    before = {str(p): digest(p) for p in (resume, policy)}
    expected = json.loads(policy.with_suffix('.json').read_text())['sha256']
    if before[str(policy)] != expected:
        raise ValueError('Policy checkpoint hash mismatch')
    agent, replay, metadata = load_audit_resume(resume, policy, device='cuda')
    indices = np.random.default_rng(2718).integers(replay.size, size=256)
    batch = {k:torch.as_tensor(v[indices], device='cuda') for k,v in replay.data.items()}
    results = diagnose_batch(agent, batch)
    generator = torch.Generator(device='cuda').manual_seed(2718)
    with torch.no_grad():
        action, lp = agent.actor.sample(batch['next_obs'], generator)
        yr, yc = bellman_targets(batch['rewards'], batch['costs'], batch['dones'],
            agent.target_reward_critic(batch['next_obs'],action),
            agent.target_cost_critic(batch['next_obs'],action), lp, agent.alpha,
            agent.config.gamma, agent.config.gamma_c,
            reward_reduction=agent.config.reward_target_reduction,
            cost_reduction=agent.config.cost_target_reduction)
    for name, target in [('reward',yr),('cost',yc)]:
        critic = getattr(agent, name+'_critic')
        loss = (critic(batch['obs'],batch['actions'])-target.unsqueeze(0)).square().mean()
        grads = torch.autograd.grad(loss, list(critic.parameters()))
        vector = torch.cat([g.flatten() for g in grads])
        if not torch.isfinite(vector).all():
            raise FloatingPointError(name+' critic gradient')
        results[name+'_critic_gradient_norm'] = float(vector.norm())
        results[name+'_critic_gradient_abs_max'] = float(vector.abs().max())
        results[name+'_critic_audit_loss'] = float(loss)
    # Evaluate every saved replay transition; this is a physical-bound check,
    # not an on-policy calibration estimate for changing behavior policies.
    values, bounds = [], []
    horizon = config['evaluation']['horizon']
    chunk = config['evaluation']['replan_steps']
    with torch.no_grad():
        for start in range(0, replay.size, 256):
            end=min(start+256,replay.size)
            obs=torch.as_tensor(replay.data['obs'][start:end],device='cuda')
            noise=torch.as_tensor(replay.data['actions'][start:end],device='cuda')
            q=agent.cost_critic(obs,noise).max(0).values.cpu().numpy()
            controls=np.rint(obs[:,-1].cpu().numpy().astype(np.float64)*horizon)
            count=np.ceil(controls/chunk)
            bound=(1-agent.config.gamma_c**count)/(1-agent.config.gamma_c)
            values.extend(q.tolist());bounds.extend(bound.tolist())
    values,bounds=np.asarray(values),np.asarray(bounds)
    if len(values)!=replay.size or not np.isfinite(values).all() or not np.isfinite(bounds).all():
        raise ValueError('Invalid full-replay bound audit')
    results.update(replay_size=replay.size,cost_q_full_replay_mean=float(values.mean()),
        cost_q_full_replay_max=float(values.max()),cost_q_full_replay_min=float(values.min()),
        cost_q_finite_horizon_violation_fraction=float(np.mean(values>bounds+1e-3)),
        cost_q_negative_fraction=float(np.mean(values < -1e-3)),
        cost_q_finite_horizon_max_excess=float(np.maximum(values-bounds,0).max()))
    violation_indices=np.flatnonzero(values>bounds+1e-3)
    examples=[dict(replay_index=int(i),cost_Q=float(values[i]),upper_bound=float(bounds[i]),
                   excess=float(values[i]-bounds[i])) for i in violation_indices[:30]]
    arrays=output.with_suffix('.npz')
    np.savez_compressed(arrays,cost_q=values,finite_horizon_bound=bounds)
    after={str(p):digest(p) for p in (resume,policy)}
    if before!=after:raise RuntimeError('Source checkpoints changed during read-only audit')
    save(output, dict(metrics=results, metadata=metadata, source_sha256=before,
        script_sha256=digest(Path(__file__)), job=os.environ['SLURM_JOB_ID'],
        host=socket.gethostname(),gpu=torch.cuda.get_device_name(0),read_only=True,
        violation_examples=examples,full_replay_arrays=dict(path=str(arrays),sha256=digest(arrays)),
        limitation='Fixed replay minibatch gradients and full-replay physical bounds; no optimizer step; not policy evaluation.'))
    print(json.dumps(results),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--milestone',type=int,default=5000);args=parser.parse_args()
    audit(args.run,args.out,args.milestone)
