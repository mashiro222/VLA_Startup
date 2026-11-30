"""CPU tests for learner semantics, malformed inputs and exact continuation."""
import copy
from dataclasses import replace
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cbf_dsrl.learner import SACAgent, SACConfig, ReplayBuffer, SquashedGaussianActor, bellman_targets


torch.set_num_threads(1)


class LearnerTests(unittest.TestCase):
    def setUp(self):
        self.config = SACConfig(budget=1.0, action_dim=3, hidden_dim=12, hidden_layers=2,
                                ensemble_size=3, lambda_window=2, lambda_lr=0.2, utd=2)
        self.obs_dim = 5

    def replay(self):
        replay = ReplayBuffer(40, self.obs_dim, self.config.action_dim, seed=42)
        rng = np.random.default_rng(3)
        for step in range(40):
            obs = rng.normal(size=self.obs_dim)
            replay.add(obs, rng.uniform(-1, 1, self.config.action_dim), -float(step % 5),
                       float(step % 7) / 10, obs + rng.normal(size=self.obs_dim) * .1, step % 6 == 0)
        return replay

    def test_bellman_terminal_conservative_ensembles_and_no_cost_entropy(self):
        rewards = torch.tensor([-2., -4., 0.])
        costs = torch.tensor([.2, .4, .8])
        dones = torch.tensor([0., 1., 1.])
        reward_q = torch.tensor([[10., 30., -9.], [4., 40., 8.], [7., 20., 2.]])
        cost_q = torch.tensor([[1., 3., 4.], [5., 4., 1.], [3., 2., 2.]])
        log_prob = torch.tensor([-2., -5., -8.])
        yr, yc = bellman_targets(rewards, costs, dones, reward_q, cost_q, log_prob, .5, .9, .8)
        torch.testing.assert_close(yr, torch.tensor([2.5, -4., 0.]))
        torch.testing.assert_close(yc, torch.tensor([4.2, .4, .8]))
        _, cost_other_entropy = bellman_targets(rewards, costs, dones, reward_q, cost_q,
                                                log_prob * 99, 30., .9, .8)
        torch.testing.assert_close(yc, cost_other_entropy, rtol=0, atol=0)

    def test_tanh_log_density_matches_change_of_variables_nonunit_bound(self):
        actor = SquashedGaussianActor(self.obs_dim, replace(self.config, action_bound=.7))
        for p in actor.parameters():
            p.data.zero_()
        obs = torch.zeros(10, self.obs_dim)
        action, log_prob = actor.sample(obs, torch.Generator().manual_seed(17))
        value = torch.atanh(action / .7)
        normal = torch.distributions.Normal(torch.zeros_like(value), torch.ones_like(value))
        expected = (normal.log_prob(value) - torch.log(.7 * (1 - (action / .7).square()))).sum(-1)
        torch.testing.assert_close(log_prob, expected, atol=2e-5, rtol=1e-5)
        self.assertTrue(torch.all(action.abs() <= .7))
        deterministic, _ = actor.sample(obs, deterministic=True)
        torch.testing.assert_close(deterministic, torch.zeros_like(deterministic), rtol=0, atol=0)
        # Large pre-tanh values must retain finite density/gradients.
        actor.net[-1].bias.data[:self.config.action_dim] = 60
        _, saturated = actor.sample(obs)
        self.assertTrue(torch.isfinite(saturated).all())
        saturated.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in actor.parameters()))

    def test_dual_update_sign_window_and_projection(self):
        agent = SACAgent(self.obs_dim, self.config)
        old = agent.lagrange_multiplier
        a = agent.finish_episode(3.)
        self.assertAlmostEqual(a['moving_episode_cost'], 3.)
        self.assertGreater(agent.lagrange_multiplier, old)
        agent.finish_episode(0.)  # mean 1.5, still above budget
        self.assertAlmostEqual(agent.lagrange_multiplier, old + .5)
        agent.finish_episode(0.)  # mean 0, multiplier decreases
        self.assertAlmostEqual(agent.lagrange_multiplier, old + .3)
        for _ in range(5):
            agent.finish_episode(0.)
        self.assertEqual(agent.lagrange_multiplier, 0.)
        for invalid in (-1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                agent.finish_episode(invalid)
        with self.assertRaises(ValueError):
            replace(self.config, budget=0)

    def test_gradients_live_and_exactly_utd_critic_one_actor_updates(self):
        agent = SACAgent(self.obs_dim, self.config, seed=7)
        before = {name: copy.deepcopy(getattr(agent, name).state_dict())
                  for name in ('actor', 'reward_critic', 'cost_critic', 'target_reward_critic', 'target_cost_critic')}
        old_alpha = agent.log_alpha.detach().clone()
        metrics = agent.update(self.replay(), batch_size=8, utd=3)
        self.assertEqual(metrics['critic_updates'], 3)
        self.assertEqual(metrics['actor_updates'], 1)
        self.assertTrue(all(np.isfinite(value) for value in metrics.values()))
        for name, values in before.items():
            self.assertTrue(any(not torch.equal(value, getattr(agent, name).state_dict()[key])
                                for key, value in values.items()), msg=f'{name} unchanged')
        self.assertFalse(torch.equal(old_alpha, agent.log_alpha))
        self.assertTrue(all(p.grad is None for p in agent.target_cost_critic.parameters()))
        self.assertTrue(all(p.grad is None for p in agent.target_reward_critic.parameters()))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in agent.actor.parameters()))
        # Same detached data are not enough to train: the actual actor must change its output.
        other = SACAgent(self.obs_dim, self.config, seed=7)
        self.assertFalse(np.array_equal(agent.act(np.ones(5), True), other.act(np.ones(5), True)))

    def test_atomic_checkpoint_exact_deterministic_stochastic_and_optimizer_resume(self):
        agent = SACAgent(self.obs_dim, self.config, seed=5)
        replay = self.replay()
        agent.update(replay, batch_size=8)
        agent.finish_episode(2.)
        probe = np.arange(self.obs_dim, dtype=np.float32) / 10
        expected_deterministic = agent.act(probe, deterministic=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pt'
            metadata = {'feature_contract': 'frozen_embedding_plus_state_v1', 'base_revision': 'test'}
            agent.save(path, replay, metadata)
            expected_action = agent.act(probe)
            expected_metrics = agent.update(replay, batch_size=8)
            expected_after = agent.act(probe, deterministic=True)
            loaded, loaded_replay, loaded_metadata = SACAgent.load(path)
            np.testing.assert_array_equal(loaded.act(probe, True), expected_deterministic)
            np.testing.assert_array_equal(loaded.act(probe), expected_action)
            self.assertEqual(loaded_metadata, metadata)
            actual_metrics = loaded.update(loaded_replay, batch_size=8)
            self.assertEqual(actual_metrics, expected_metrics)
            np.testing.assert_array_equal(loaded.act(probe, True), expected_after)
            self.assertEqual(loaded.lagrange_multiplier, agent.lagrange_multiplier)
            self.assertEqual(list(loaded.episode_costs), list(agent.episode_costs))
            for name in ('actor', 'reward_critic', 'cost_critic', 'target_reward_critic', 'target_cost_critic'):
                for key, expected in getattr(agent, name).state_dict().items():
                    torch.testing.assert_close(getattr(loaded, name).state_dict()[key], expected, rtol=0, atol=0)
            original = path.read_bytes()
            with patch('cbf_dsrl.learner.torch.save', side_effect=OSError('simulated interrupted write')):
                with self.assertRaises(OSError):
                    agent.save(path, replay)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(sorted(p.name for p in path.parent.iterdir()), ['checkpoint.pt'])
            incomplete = torch.load(path, weights_only=False)
            del incomplete['networks']['actor']
            torch.save(incomplete, path)
            with self.assertRaisesRegex(ValueError, 'network checkpoint schema'):
                SACAgent.load(path)

    def test_nonfinite_gradient_fails_before_parameter_update(self):
        parameter = torch.nn.Parameter(torch.tensor(0.0))
        optimizer = torch.optim.Adam([parameter], lr=.01)
        # sqrt(0) has a finite value but a nonfinite derivative.
        loss = torch.sqrt(parameter)
        with self.assertRaisesRegex(FloatingPointError, 'loss_and_gradients'):
            SACAgent._step(loss, optimizer, [parameter], 'probe')
        self.assertEqual(float(parameter.detach()), 0.0)
        self.assertEqual(len(optimizer.state), 0)

    def test_replay_ring_cursor_rng_and_unknown_schema_fail_closed(self):
        replay = ReplayBuffer(3, 2, 1, seed=99)
        for index in range(8):
            replay.add([index, 0], [0], -1, .1, [index + 1, 0], False)
        state = replay.state_dict()
        clone = ReplayBuffer(3, 2, 1)
        clone.load_state_dict(state)
        # Compare full sampled batches after restoring both independent generator states.
        replay.load_state_dict(state)
        a, b = replay.sample(3), clone.sample(3)
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        bad = copy.deepcopy(state)
        bad['data']['metadata'] = np.array([0])
        with self.assertRaises(ValueError):
            clone.load_state_dict(bad)
        bad = copy.deepcopy(state)
        bad['data']['costs'][0] = -1
        with self.assertRaises(ValueError):
            clone.load_state_dict(bad)

    def test_malformed_data_and_nonfinite_checkpoint_are_rejected(self):
        agent = SACAgent(self.obs_dim, self.config)
        replay = self.replay()
        for observation in ([0, 1], np.full(self.obs_dim, np.nan), np.zeros((2, 3, self.obs_dim))):
            with self.assertRaises(ValueError):
                agent.act(observation)
        with self.assertRaises(ValueError):
            replay.add(np.zeros(5), np.zeros(3), -1, np.nan, np.zeros(5), False)
        with self.assertRaises(ValueError):
            replay.add(np.zeros(5), np.zeros(3), -1, .1, np.zeros(5), .5)
        with self.assertRaises(ValueError):
            agent.update(replay, batch_size=41)
        replay.data['actions'][:] = 2
        with self.assertRaises(ValueError):
            agent.update(replay, batch_size=8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pt'
            agent.actor.net[0].weight.data[0, 0] = torch.nan
            with self.assertRaises(FloatingPointError):
                agent.save(path)
            self.assertFalse(path.exists())


if __name__ == '__main__':
    unittest.main()
