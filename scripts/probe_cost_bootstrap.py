"""Causal numerical probe: fixed actor/replay, max-vs-mean cost bootstrapping.

This does not train or select a policy and never reads formal-test episodes.
Only the cost critic and its target are updated, with paired initialization,
minibatches and actor noise draws. Production learner code is unchanged.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cbf_static.common import digest, save
from cbf_dsrl_v2.tracking import LocalTracker

RUN = ROOT / 'runs/rss-cost-bootstrap-probe-20261202'
SOURCE = ROOT.parent / 'VLA_Startup/runs/rss-h200-repeat-20261201-B-s030'
REPORT = ROOT / 'reports/critic-ln-debug-20261202/cost-bootstrap-probe'


def prepare(updates=10000):
    if updates <= 0:
        raise ValueError('Positive critic update count required')
    if RUN.exists():
        raise FileExistsError(RUN)
    policy = SOURCE / 'checkpoints/decisions-05000.pt'
    resume = SOURCE / 'checkpoints/latest.pt'
    cfg = dict(
        purpose='Fixed-actor, fixed-replay numerical cost-critic probe; no policy training/evaluation',
        source_run=str(SOURCE), policy=str(policy), resume=str(resume),
        policy_sha256=digest(policy), resume_sha256=digest(resume),
        cases=['max', 'mean'], critic_updates_per_case=updates, batch_size=256,
        initialization_seed=7, replay_seed=161803, actor_draw_seed=314159,
        diagnostic_seed=2718, device='H200', online_environment_steps=0,
        actor_updates=0, reward_critic_updates=0, lambda_updates=0,
        source_sha256={rel: digest(ROOT / rel) for rel in [
            'scripts/probe_cost_bootstrap.py', 'src/cbf_dsrl_v2/learner.py',
            'src/cbf_dsrl_v2/diagnostics.py', 'src/cbf_dsrl_v2/tracking.py']},
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        limitations='Off-policy fixed dataset; examines numerical feedback, not task performance or unbiased Q calibration.')
    save(RUN / 'config.json', cfg)
    (RUN / 'slurm').mkdir()
    tracker = LocalTracker(RUN, config=cfg, group='critic-bootstrap-diagnosis',
                           name=RUN.name)
    tracker.event('registered', hypothesis='Maximum reduction can amplify approximation error even with actor held fixed.',
                  controls='Same initial critic, replay indices, fixed actor, sampling RNG, optimizer and tau; only target reduction differs.')
    save(REPORT / 'registration.json', dict(config=cfg, wandb_id=tracker.metadata['id']))
    print(json.dumps({'run':str(RUN),'wandb_id':tracker.metadata['id']}),flush=True)


def run():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Slurm allocation required')
    cfg = json.loads((RUN / 'config.json').read_text())
    for rel, expected in cfg['source_sha256'].items():
        if digest(ROOT / rel) != expected:
            raise ValueError('Registered source changed: ' + rel)
    if (RUN / 'completed.json').exists():
        raise FileExistsError('Probe already completed; do not duplicate')
    import numpy as np
    import torch
    from cbf_dsrl_v2.learner import SACAgent, bellman_targets
    from cbf_dsrl_v2.diagnostics import load_audit_resume

    torch.set_num_threads(1)
    if not torch.cuda.is_available() or 'H200' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Probe requires H200')
    assert digest(Path(cfg['policy'])) == cfg['policy_sha256']
    assert digest(Path(cfg['resume'])) == cfg['resume_sha256']
    old, replay, _ = load_audit_resume(cfg['resume'], cfg['policy'], device='cuda')
    assert not old.config.actor_layer_norm and not old.config.critic_layer_norm
    tracker = LocalTracker(RUN)
    tracker.event('started', job=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(0))
    save(RUN / 'runtime.json', dict(job=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(0),
                                   torch=torch.__version__, replay_size=replay.size,
                                   learner_config=old.config.__dict__))
    # Diagnostics use a fixed, separate minibatch and never advance training RNGs.
    diagnostic_indices = np.random.default_rng(cfg['diagnostic_seed']).integers(replay.size, size=256)
    diagnostic = {k:torch.as_tensor(v[diagnostic_indices], device='cuda') for k,v in replay.data.items()}
    initial_state = None
    first_target = {}
    rng_reference = None
    paired_draws = {}
    for reduction in cfg['cases']:
        agent = SACAgent(old.obs_dim, old.config, device='cuda', seed=cfg['initialization_seed'])
        if initial_state is None:
            initial_state = {k:v.detach().cpu().clone() for k,v in agent.cost_critic.state_dict().items()}
        else:
            assert all(torch.equal(v.detach().cpu(),initial_state[k]) for k,v in agent.cost_critic.state_dict().items())
        agent.actor.load_state_dict(old.actor.state_dict())
        agent.actor.requires_grad_(False)
        generator = torch.Generator(device='cuda').manual_seed(cfg['actor_draw_seed'])
        replay.rng = np.random.default_rng(cfg['replay_seed'])
        parameters = list(agent.cost_critic.parameters())
        records = []
        begin = time.monotonic()
        for step in range(1, cfg['critic_updates_per_case'] + 1):
            batch = replay.sample(cfg['batch_size'], 'cuda')
            with torch.no_grad():
                action, _ = agent.actor.sample(batch['next_obs'], generator)
                next_values = agent.target_cost_critic(batch['next_obs'], action)
                value = next_values.max(0).values if reduction == 'max' else next_values.mean(0)
                target = batch['costs'] + old.config.gamma_c * (1-batch['dones']) * value
                terminal = batch['dones'].bool()
                assert torch.equal(target[terminal], batch['costs'][terminal])
                if step in (1, cfg['critic_updates_per_case']):
                    fingerprint = hashlib.sha256()
                    for key in sorted(batch):fingerprint.update(batch[key].cpu().numpy().tobytes())
                    fingerprint.update(action.cpu().numpy().tobytes())
                    if reduction == 'max':paired_draws[step] = fingerprint.hexdigest()
                    else:assert paired_draws[step] == fingerprint.hexdigest()
                if step == 1:
                    first_target[reduction] = target.detach().cpu()
                    if reduction == 'max':
                        _, reference = bellman_targets(batch['rewards'],batch['costs'],batch['dones'],
                            next_values,next_values,torch.zeros_like(target),agent.alpha,
                            old.config.gamma,old.config.gamma_c)
                        assert torch.equal(target,reference)
                    if reduction == 'mean':
                        # Same initial tensors and random draws: max target cannot be below mean.
                        assert torch.all(first_target['max'] + 1e-6 >= first_target['mean'])
            prediction = agent.cost_critic(batch['obs'], batch['actions'])
            loss = (prediction - target.unsqueeze(0)).square().mean()
            SACAgent._step(loss, agent.cost_optimizer, parameters, 'probe_cost_critic')
            with torch.no_grad():
                for target_p, source_p in zip(agent.target_cost_critic.parameters(), parameters):
                    target_p.lerp_(source_p, old.config.tau)
            if step in (1, 25, 100, cfg['critic_updates_per_case']) or step % 500 == 0:
                with torch.no_grad():
                    q = agent.cost_critic(diagnostic['obs'], diagnostic['actions'])
                    dg = torch.Generator(device='cuda').manual_seed(cfg['diagnostic_seed'])
                    da, _ = agent.actor.sample(diagnostic['next_obs'], dg)
                    nq = agent.target_cost_critic(diagnostic['next_obs'], da)
                    premium = old.config.gamma_c * (1-diagnostic['dones']) * (nq.max(0).values-nq.mean(0))
                    remaining = torch.round(diagnostic['obs'][:,-1].double() * 60)
                    bound = (1-old.config.gamma_c**remaining)/(1-old.config.gamma_c)
                    maxq = q.max(0).values
                    grad_norm = torch.sqrt(sum(p.grad.detach().square().sum() for p in parameters if p.grad is not None))
                    metrics = dict(cost_loss=float(loss), q_max_mean=float(maxq.mean()),
                        q_ensemble_mean=float(q.mean()), q_max_max=float(maxq.max()),
                        q_above_horizon_fraction=float((maxq > bound+0.05).float().mean()),
                        ensemble_spread_mean=float((q.max(0).values-q.min(0).values).mean()),
                        max_selection_premium_mean=float(premium.mean()),
                        last_target_mean=float(target.mean()), gradient_norm=float(grad_norm),
                        elapsed_seconds=time.monotonic()-begin)
                metrics['updates_per_second']=step/metrics['elapsed_seconds']
                records.append({'critic_updates':step,**metrics})
                save(RUN / f'{reduction}-progress.json', records)
                tracker.log(metrics, step=step, phase='cost_target_'+reduction)
                print(json.dumps({'case':reduction,'critic_updates':step,**metrics}),flush=True)
        assert all(torch.equal(v,old.actor.state_dict()[k]) for k,v in agent.actor.state_dict().items())
        current_rng = (generator.get_state().cpu(),copy.deepcopy(replay.rng.bit_generator.state))
        if rng_reference is None:rng_reference = current_rng
        else:
            assert torch.equal(current_rng[0],rng_reference[0])
            assert current_rng[1] == rng_reference[1]
        save(REPORT / f'{reduction}.json', dict(case=reduction, records=records, actor_unchanged=True,
            paired_draws=paired_draws, paired_rng_end_verified=(reduction=='mean'),
            policy_sha256=cfg['policy_sha256'], job=os.environ['SLURM_JOB_ID']))
        del agent
        torch.cuda.empty_cache()
    save(RUN / 'completed.json', dict(complete=True,job=os.environ['SLURM_JOB_ID'],policy_training=False))
    tracker.finish('completed',policy_training=False,formal_test=False)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run'])
    parser.add_argument('--label',choices=['probe','long'],default='probe')
    parser.add_argument('--updates',type=int,default=10000)
    args=parser.parse_args()
    RUN = ROOT / f'runs/rss-cost-bootstrap-{args.label}-20261202'
    REPORT = ROOT / f'reports/critic-ln-debug-20261202/cost-bootstrap-{args.label}'
    if args.command=='prepare':prepare(args.updates)
    else:run()
