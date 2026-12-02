"""Read-only decomposition of critic targets on registered saved training replay.

Counterfactual reductions are measured on identical tensors, not trained or used
for policy selection. This cannot establish the cause of earlier divergence.
"""
import copy
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cbf_static.common import digest, save


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('A compute allocation is required')
    import numpy as np
    import torch
    from cbf_dsrl_v2.diagnostics import load_audit_resume
    from cbf_dsrl_v2.learner import bellman_targets

    torch.set_num_threads(4)
    output = ROOT / 'reports/critic-ln-debug-20261202/bootstrap-terms'
    cases = {
        'original': ROOT.parent / 'VLA_Startup/runs/rss-h200-repeat-20261201-B-s030',
        'layernorm': ROOT / 'runs/rss-layernorm-20261201-B-s030',
    }
    for label, run in cases.items():
        begin = time.monotonic()
        policy = run / 'checkpoints/decisions-05000.pt'
        resume = run / 'checkpoints/latest.pt'
        assert digest(policy) == json.loads(policy.with_suffix('.json').read_text())['sha256']
        assert digest(resume) == json.loads((run / 'reload-check.json').read_text())['checkpoint_sha256']
        agent, replay, meta = load_audit_resume(resume, policy, device='cpu')
        rng_before = copy.deepcopy(agent.generator.get_state())
        generator = torch.Generator(device='cpu').manual_seed(314159)
        arrays = {}
        winners = np.zeros(agent.config.ensemble_size, dtype=np.int64)

        def add(name, tensor):
            arrays.setdefault(name, []).append(tensor.detach().cpu().numpy().reshape(-1))

        with torch.no_grad():
            for start in range(0, replay.size, 128):
                batch = {k: torch.from_numpy(v[start:min(start + 128, replay.size)])
                         for k, v in replay.data.items()}
                nxt, nlp = agent.actor.sample(batch['next_obs'], generator)
                nc = agent.target_cost_critic(batch['next_obs'], nxt)
                nr = agent.target_reward_critic(batch['next_obs'], nxt)
                cq = agent.cost_critic(batch['obs'], batch['actions'])
                rq = agent.reward_critic(batch['obs'], batch['actions'])
                yr, yc = bellman_targets(batch['rewards'], batch['costs'], batch['dones'],
                                        nr, nc, nlp, agent.alpha,
                                        agent.config.gamma, agent.config.gamma_c)
                mask = 1 - batch['dones']
                cost_mean_target = batch['costs'] + agent.config.gamma_c * mask * nc.mean(0)
                reward_mean_target = (batch['rewards'] + agent.config.gamma * mask *
                                      (nr.mean(0) - agent.alpha * nlp))
                cost_premium = agent.config.gamma_c * mask * (nc.max(0).values - nc.mean(0))
                reward_discount = agent.config.gamma * mask * (nr.mean(0) - nr.min(0).values)
                assert torch.allclose(yc - cost_mean_target, cost_premium, atol=0.002, rtol=1e-4)
                assert torch.allclose(reward_mean_target - yr, reward_discount, atol=0.002, rtol=1e-4)
                done = batch['dones'].bool()
                assert torch.equal(yc[done], batch['costs'][done])
                assert torch.equal(yr[done], batch['rewards'][done])
                add('immediate_cost', batch['costs'])
                add('immediate_reward', batch['rewards'])
                add('cost_target_max', yc)
                add('cost_target_mean_counterfactual', cost_mean_target)
                add('cost_max_selection_premium', cost_premium)
                add('cost_target_minus_online_ensemble_mean', yc - cq.mean(0))
                add('cost_target_minus_online_max', yc - cq.max(0).values)
                add('reward_target_min', yr)
                add('reward_target_mean_counterfactual', reward_mean_target)
                add('reward_min_selection_discount', reward_discount)
                add('reward_entropy_backup', -agent.config.gamma * mask * agent.alpha * nlp)
                add('reward_target_minus_online_ensemble_mean', yr - rq.mean(0))
                add('terminal_cost_q', cq.max(0).values[done])
                add('terminal_cost_q_minus_cost', cq.max(0).values[done] - batch['costs'][done])
                add('cost_q_per_head_mean', cq.mean(1))
                add('cost_q_per_head_std', cq.std(1, unbiased=False))
                winner = nc.argmax(0)[~done].numpy()
                winners += np.bincount(winner, minlength=len(winners))

        assert torch.equal(agent.generator.get_state(), rng_before)
        data = {key: np.concatenate(parts) for key, parts in arrays.items()}
        assert all(np.isfinite(value).all() for value in data.values())

        def stats(x):
            return dict(mean=float(x.mean()), std=float(x.std()),
                        **dict(zip(['min', 'p50', 'p90', 'p99', 'max'],
                                   map(float, np.quantile(x, [0, .5, .9, .99, 1])))))

        obs = replay.data['obs'][:replay.size]
        # These are measurements only: no feature normalization is applied.
        feature_stats = {
            'dimension': replay.obs_dim,
            'feature_abs': stats(np.abs(obs).reshape(-1)),
            'row_rms': stats(np.sqrt(np.mean(np.square(obs), axis=1))),
            'per_dimension_std': stats(obs.std(axis=0)),
            'constant_feature_fraction': float(np.mean(obs.std(axis=0) < 1e-8)),
            'remaining_fraction': stats(obs[:, -1]),
        }
        result = dict(case=label, job=os.environ['SLURM_JOB_ID'], device='cpu',
                      checkpoint_sha256=digest(policy), resume_sha256=digest(resume),
                      source_sha256=digest(Path(__file__)), replay_size=replay.size,
                      actor_sample_seed=314159, training_decisions=meta['train_decisions'],
                      target_cost_winner_counts=winners.tolist(), features=feature_stats,
                      terms={key: stats(value) for key, value in data.items()},
                      elapsed_seconds=time.monotonic() - begin,
                      interpretation_limit='Frozen-checkpoint target decomposition. Mean reductions are counterfactual algebra only, not evidence of successful retraining. Different runs have different replay.')
        save(output / (label + '.json'), result)
        print(json.dumps(result), flush=True)
        del agent, replay, data, arrays
    save(output / 'completed.json', dict(complete=True, job=os.environ['SLURM_JOB_ID']))


if __name__ == '__main__':
    main()
