"""Causal numerical probe: fixed actor/replay, critic-LayerNorm min-vs-mean reward bootstrapping.

This does not train or select a policy and never reads formal-test episodes.
Only the reward critic and its target are updated, with paired initialization,
minibatches and actor noise draws. Production learner code is unchanged.
"""
import argparse
import copy
from dataclasses import replace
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

RUN = ROOT / 'runs/rss-reward-ln-bootstrap-probe-20261202'
SOURCE = ROOT.parent / 'VLA_Startup/runs/rss-h200-repeat-20261201-B-s030'
REPORT = ROOT / 'reports/critic-ln-debug-20261202/reward-ln-bootstrap-probe'


def prepare(updates=80260):
    if updates <= 0:
        raise ValueError('Positive critic update count required')
    if RUN.exists():
        raise FileExistsError(RUN)
    policy = SOURCE / 'checkpoints/decisions-05000.pt'
    resume = SOURCE / 'checkpoints/latest.pt'
    cfg = dict(
        purpose='Fixed-actor, fixed-replay numerical reward-critic probe; no policy training/evaluation',
        source_run=str(SOURCE), policy=str(policy), resume=str(resume),
        policy_sha256=digest(policy), resume_sha256=digest(resume),
        cases=['min', 'mean'], critic_updates_per_case=updates, batch_size=256,
        initialization_seed=7, replay_seed=161803, actor_draw_seed=314159,
        diagnostic_seed=2718, device='H200', online_environment_steps=0,
        actor_updates=0, cost_critic_updates=0, lambda_updates=0, alpha_updates=0,
        critic_layer_norm=True,actor_layer_norm=False,
        entropy_backup=True, alpha_source="Frozen final source actor alpha",
        source_sha256={rel: digest(ROOT / rel) for rel in [
            'scripts/probe_reward_ln_bootstrap.py', 'src/cbf_dsrl_v2/learner.py',
            'src/cbf_dsrl_v2/diagnostics.py', 'src/cbf_dsrl_v2/tracking.py']},
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        limitations='Off-policy fixed dataset; examines numerical feedback, not task performance or unbiased Q calibration. Soft reward Q includes entropy; the raw -300 return bound does not apply.')
    reference=ROOT/'reports/critic-ln-debug-20261202/reward-bootstrap-long'
    cfg['reference_noln']={case:dict(path=str(reference/(case+'.json')),sha256=digest(reference/(case+'.json'))) for case in cfg['cases']}
    cfg['reference_registration_sha256']=digest(reference/'registration.json')
    save(RUN / 'config.json', cfg)
    (RUN / 'slurm').mkdir()
    tracker = LocalTracker(RUN, config=cfg, group='critic-bootstrap-diagnosis',
                           name=RUN.name)
    tracker.event('registered', hypothesis='Critic-only LayerNorm may suppress residual reward-critic instability after mean target reduction.',
                  controls='Same initial critic, replay indices, fixed actor, sampling RNG, optimizer and tau; fixed entropy coefficient; min/mean targets compared with critic LN; each arm also paired with earlier no-LN probe.')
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
    from cbf_dsrl_v2.learner import SACAgent, bellman_targets, _EnsembleLinear
    from cbf_dsrl_v2.diagnostics import load_audit_resume

    torch.set_num_threads(1)
    if not torch.cuda.is_available() or 'H200' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Probe requires H200')
    assert digest(Path(cfg['policy'])) == cfg['policy_sha256']
    assert digest(Path(cfg['resume'])) == cfg['resume_sha256']
    old, replay, _ = load_audit_resume(cfg['resume'], cfg['policy'], device='cuda')
    assert not old.config.actor_layer_norm and not old.config.critic_layer_norm
    references={}
    for case,ref in cfg['reference_noln'].items():
        assert digest(ref['path'])==ref['sha256']
        references[case]=json.loads(Path(ref['path']).read_text())
        assert references[case]['policy_sha256']==cfg['policy_sha256']
        assert references[case]['records'][-1]['critic_updates']==cfg['critic_updates_per_case']
    tracker = LocalTracker(RUN)
    tracker.event('started', job=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(0))
    save(RUN / 'runtime.json', dict(job=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(0),
                                   torch=torch.__version__, replay_size=replay.size,
                                   source_learner_config=old.config.__dict__,
                                   effective_learner_config={**old.config.__dict__,'critic_layer_norm':True}))
    # Diagnostics use a fixed, separate minibatch and never advance training RNGs.
    diagnostic_indices = np.random.default_rng(cfg['diagnostic_seed']).integers(replay.size, size=256)
    diagnostic = {k:torch.as_tensor(v[diagnostic_indices], device='cuda') for k,v in replay.data.items()}
    assert diagnostic['dones'].bool().any(), 'Diagnostic batch must contain terminal rows'
    initial_state = None
    first_target = {}
    rng_reference = None
    paired_draws = {}
    for reduction in cfg['cases']:
        agent = SACAgent(old.obs_dim, replace(old.config,critic_layer_norm=True), device='cuda', seed=cfg['initialization_seed'])
        control = SACAgent(old.obs_dim,old.config,device='cuda',seed=cfg['initialization_seed'])
        linear=[m for m in agent.reward_critic.modules() if isinstance(m,_EnsembleLinear)]
        control_linear=[m for m in control.reward_critic.modules() if isinstance(m,_EnsembleLinear)]
        assert len(linear)==len(control_linear)
        for a,b in zip(linear,control_linear):
            assert torch.equal(a.weight,b.weight) and torch.equal(a.bias,b.bias)
        del control
        if initial_state is None:
            initial_state = {k:v.detach().cpu().clone() for k,v in agent.reward_critic.state_dict().items()}
        else:
            assert all(torch.equal(v.detach().cpu(),initial_state[k]) for k,v in agent.reward_critic.state_dict().items())
        agent.actor.load_state_dict(old.actor.state_dict())
        agent.actor.requires_grad_(False)
        agent.log_alpha.data.copy_(old.log_alpha.data)
        agent.log_alpha.requires_grad_(False)
        generator = torch.Generator(device='cuda').manual_seed(cfg['actor_draw_seed'])
        replay.rng = np.random.default_rng(cfg['replay_seed'])
        parameters = list(agent.reward_critic.parameters())
        records = []
        begin = time.monotonic()
        for step in range(1, cfg['critic_updates_per_case'] + 1):
            batch = replay.sample(cfg['batch_size'], 'cuda')
            with torch.no_grad():
                action, log_prob = agent.actor.sample(batch['next_obs'], generator)
                next_values = agent.target_reward_critic(batch['next_obs'], action)
                value = next_values.min(0).values if reduction == 'min' else next_values.mean(0)
                target = batch['rewards'] + old.config.gamma * (1-batch['dones']) * (value-agent.alpha*log_prob)
                terminal = batch['dones'].bool()
                assert torch.equal(target[terminal], batch['rewards'][terminal])
                if step in (1, cfg['critic_updates_per_case']):
                    fingerprint = hashlib.sha256()
                    for key in sorted(batch):fingerprint.update(batch[key].cpu().numpy().tobytes())
                    fingerprint.update(action.cpu().numpy().tobytes())
                    assert fingerprint.hexdigest()==references[reduction]['paired_draws'][str(step)]
                    if reduction == 'min':paired_draws[step] = fingerprint.hexdigest()
                    else:assert paired_draws[step] == fingerprint.hexdigest()
                if step == 1:
                    first_target[reduction] = target.detach().cpu()
                    if reduction == 'min':
                        reference, _ = bellman_targets(batch['rewards'],batch['costs'],batch['dones'],
                            next_values,next_values,log_prob,agent.alpha,
                            old.config.gamma,old.config.gamma_c)
                        assert torch.equal(target,reference)
                    if reduction == 'mean':
                        # Same initial tensors and random draws: min target cannot be above mean.
                        assert torch.all(first_target['min'] <= first_target['mean'] + 1e-6)
            prediction = agent.reward_critic(batch['obs'], batch['actions'])
            loss = (prediction - target.unsqueeze(0)).square().mean()
            SACAgent._step(loss, agent.reward_optimizer, parameters, 'probe_reward_critic')
            with torch.no_grad():
                for target_p, source_p in zip(agent.target_reward_critic.parameters(), parameters):
                    target_p.lerp_(source_p, old.config.tau)
            if step in (1, 25, 100, cfg['critic_updates_per_case']) or step % 500 == 0:
                with torch.no_grad():
                    q = agent.reward_critic(diagnostic['obs'], diagnostic['actions'])
                    dg = torch.Generator(device='cuda').manual_seed(cfg['diagnostic_seed'])
                    da, dlogp = agent.actor.sample(diagnostic['next_obs'], dg)
                    nq = agent.target_reward_critic(diagnostic['next_obs'], da)
                    penalty = old.config.gamma * (1-diagnostic['dones']) * (nq.mean(0)-nq.min(0).values)
                    entropy = -old.config.gamma * (1-diagnostic['dones']) * agent.alpha * dlogp
                    minq = q.min(0).values
                    terminal_diag = diagnostic['dones'].bool()
                    terminal_residual = (q[:,terminal_diag]-diagnostic['rewards'][terminal_diag]).abs()
                    grad_norm = torch.sqrt(sum(p.grad.detach().square().sum() for p in parameters if p.grad is not None))
                    metrics = dict(reward_loss=float(loss), q_min_mean=float(minq.mean()),
                        q_ensemble_mean=float(q.mean()), q_min_min=float(minq.min()),
                        terminal_Q_MAE=float(terminal_residual.mean()),
                        ensemble_spread_mean=float((q.max(0).values-q.min(0).values).mean()),
                        min_selection_penalty_mean=float(penalty.mean()),
                        entropy_backup_mean=float(entropy.mean()), frozen_alpha=float(agent.alpha),
                        last_target_mean=float(target.mean()), gradient_norm=float(grad_norm),
                        elapsed_seconds=time.monotonic()-begin)
                metrics['updates_per_second']=step/metrics['elapsed_seconds']
                records.append({'critic_updates':step,**metrics})
                save(RUN / f'{reduction}-progress.json', records)
                tracker.log(metrics, step=step, phase='reward_target_'+reduction)
                print(json.dumps({'case':reduction,'critic_updates':step,**metrics}),flush=True)
        assert all(torch.equal(v,old.actor.state_dict()[k]) for k,v in agent.actor.state_dict().items())
        assert torch.equal(agent.log_alpha,old.log_alpha)
        current_rng = (generator.get_state().cpu(),copy.deepcopy(replay.rng.bit_generator.state))
        if rng_reference is None:rng_reference = current_rng
        else:
            assert torch.equal(current_rng[0],rng_reference[0])
            assert current_rng[1] == rng_reference[1]
        save(REPORT / f'{reduction}.json', dict(case=reduction, records=records, actor_unchanged=True,paired_draws_match_noln=True,linear_initialization_matches_noln=True,alpha_unchanged=float(agent.alpha)==float(old.alpha),
            paired_draws=paired_draws, paired_rng_end_verified=(reduction=='mean'),
            policy_sha256=cfg['policy_sha256'], job=os.environ['SLURM_JOB_ID']))
        del agent
        torch.cuda.empty_cache()
    save(RUN / 'completed.json', dict(complete=True,job=os.environ['SLURM_JOB_ID'],policy_training=False))
    tracker.finish('completed',policy_training=False,formal_test=False)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run'])
    parser.add_argument('--label',choices=['probe','long'],default='long')
    parser.add_argument('--updates',type=int,default=80260)
    args=parser.parse_args()
    RUN = ROOT / f'runs/rss-reward-ln-bootstrap-{args.label}-20261202'
    REPORT = ROOT / f'reports/critic-ln-debug-20261202/reward-ln-bootstrap-{args.label}'
    if args.command=='prepare':prepare(args.updates)
    else:run()
