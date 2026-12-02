"""Noise-space constrained SAC; the frozen VLA is never called by this module.

A transition is one replanning period, with reward summed over executed controls
and intervention cost averaged over those controls. ``done`` includes the finite
horizon timeout. Observations must be a fixed, non-privileged embedding/state
vector; there is no adaptive normalization in this learner. Checkpoints contain
that explicit normalization contract and can carry the caller's feature metadata.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import copy
import math
import os
from pathlib import Path
import random
import tempfile
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class SACConfig:
    budget: float
    action_dim: int = 32
    action_bound: float = 1.0
    hidden_dim: int = 128
    hidden_layers: int = 3
    ensemble_size: int = 10
    actor_layer_norm: bool = False
    critic_layer_norm: bool = False
    layer_norm_eps: float = 1e-6
    # Legacy defaults preserve existing checkpoints. Mean TD targets are an
    # explicit diagnostic variant; the actor still uses reward-min/cost-max.
    reward_target_reduction: str = 'min'
    cost_target_reduction: str = 'max'
    gamma: float = 0.999
    gamma_c: float = 0.999
    tau: float = 0.005
    actor_lr: float = 1e-4
    critic_lr: float = 3e-4
    alpha_lr: float = 1e-4
    initial_alpha: float = 0.1
    target_entropy: float | None = None
    initial_lambda: float = 0.01
    lambda_lr: float = 0.01
    lambda_window: int = 10
    lambda_mode: str = 'auto'
    lambda_min_episodes: int = 10
    utd: int = 20

    def __post_init__(self):
        if self.reward_target_reduction not in ('min', 'mean'):
            raise ValueError('Reward target reduction must be min or mean')
        if self.cost_target_reduction not in ('max', 'mean'):
            raise ValueError('Cost target reduction must be max or mean')
        if type(self.actor_layer_norm) is not bool or type(self.critic_layer_norm) is not bool:
            raise ValueError('LayerNorm switches must be booleans')
        if not math.isfinite(self.layer_norm_eps) or self.layer_norm_eps <= 0:
            raise ValueError('LayerNorm epsilon must be finite and positive')
        for name in ('action_dim', 'hidden_dim', 'hidden_layers', 'ensemble_size', 'lambda_window', 'lambda_min_episodes', 'utd'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('budget', 'action_bound', 'actor_lr', 'critic_lr', 'alpha_lr', 'initial_alpha', 'lambda_lr'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
        for name in ('gamma', 'gamma_c', 'tau'):
            if not math.isfinite(getattr(self, name)) or not 0 < getattr(self, name) <= 1:
                raise ValueError(f'{name} must be in (0, 1]')
        if not math.isfinite(self.initial_lambda) or self.initial_lambda < 0:
            raise ValueError('initial_lambda must be finite and nonnegative')
        if self.target_entropy is not None and not math.isfinite(self.target_entropy):
            raise ValueError('target_entropy must be finite')
        if self.lambda_mode not in ('auto', 'fixed', 'off'):
            raise ValueError('Unknown lambda mode')
        if self.lambda_min_episodes > self.lambda_window:
            raise ValueError('Dual warmup cannot exceed its window')
        if self.lambda_mode == 'off' and self.initial_lambda != 0:
            raise ValueError('Disabled cost requires lambda exactly zero')


class ReplayBuffer:
    """FIFO replay with an independent, checkpointed sampling generator."""
    _fields = ('obs', 'actions', 'rewards', 'costs', 'next_obs', 'dones')

    def __init__(self, capacity: int, obs_dim: int, action_dim: int = 32, seed: int = 0):
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0
               for v in (capacity, obs_dim, action_dim)):
            raise ValueError('capacity, obs_dim and action_dim must be positive integers')
        self.capacity, self.obs_dim, self.action_dim = capacity, obs_dim, action_dim
        self.size = self.position = 0
        self.rng = np.random.default_rng(seed)
        self.data = {
            'obs': np.empty((capacity, obs_dim), np.float32),
            'next_obs': np.empty((capacity, obs_dim), np.float32),
            'actions': np.empty((capacity, action_dim), np.float32),
            'rewards': np.empty(capacity, np.float32),
            'costs': np.empty(capacity, np.float32),
            'dones': np.empty(capacity, np.float32),
        }

    def __len__(self):
        return self.size

    def add(self, obs, action, reward: float, cost: float, next_obs, done: bool):
        values = dict(obs=np.asarray(obs, np.float32), actions=np.asarray(action, np.float32),
                      rewards=np.asarray(reward, np.float32), costs=np.asarray(cost, np.float32),
                      next_obs=np.asarray(next_obs, np.float32), dones=np.asarray(done, np.float32))
        for key, value in values.items():
            if value.shape != self.data[key].shape[1:] or not np.isfinite(value).all():
                raise ValueError(f'Invalid replay field {key}: shape={value.shape}')
        if values['costs'] < 0 or values['dones'] not in (0, 1):
            raise ValueError('Replay cost must be nonnegative and done must be boolean')
        for key, value in values.items():
            self.data[key][self.position] = value
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device='cpu') -> dict[str, torch.Tensor]:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError('batch_size must be a positive integer')
        if self.size < batch_size:
            raise ValueError(f'Need {batch_size} replay transitions; have {self.size}')
        indices = self.rng.integers(self.size, size=batch_size)
        return {key: torch.as_tensor(value[indices], device=device) for key, value in self.data.items()}

    def state_dict(self):
        return dict(capacity=self.capacity, obs_dim=self.obs_dim, action_dim=self.action_dim,
                    size=self.size, position=self.position, rng=copy.deepcopy(self.rng.bit_generator.state),
                    data={key: value[:self.size].copy() for key, value in self.data.items()})

    def load_state_dict(self, state):
        if (state['capacity'], state['obs_dim'], state['action_dim']) != (self.capacity, self.obs_dim, self.action_dim):
            raise ValueError('Replay dimensions/capacity differ from checkpoint')
        size, position = state['size'], state['position']
        if not 0 <= size <= self.capacity or not 0 <= position < self.capacity or (size < self.capacity and position != size):
            raise ValueError('Invalid replay size/cursor')
        if set(state['data']) != set(self._fields):
            raise ValueError('Unknown replay schema')
        for key, array in state['data'].items():
            array = np.asarray(array, dtype=np.float32)
            if array.shape != self.data[key][:size].shape or not np.isfinite(array).all():
                raise ValueError(f'Invalid saved replay field {key}')
        if np.any(state['data']['costs'] < 0) or not np.isin(state['data']['dones'], [0, 1]).all():
            raise ValueError('Invalid saved replay cost/done')
        self.rng.bit_generator.state = copy.deepcopy(state['rng'])
        for key, array in state['data'].items():
            self.data[key][:size] = array
        self.size, self.position = size, position


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, config: SACConfig):
        super().__init__()
        layers: list[nn.Module] = []
        width = obs_dim
        for _ in range(config.hidden_layers):
            layers.append(nn.Linear(width, config.hidden_dim))
            if config.actor_layer_norm:
                layers.append(nn.LayerNorm(config.hidden_dim, eps=config.layer_norm_eps))
            layers.append(nn.ReLU())
            width = config.hidden_dim
        layers.append(nn.Linear(width, 2 * config.action_dim))
        self.net = nn.Sequential(*layers)
        self.action_bound = config.action_bound

    def sample(self, obs, generator=None, deterministic=False):
        mean, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(-5.0, 2.0)
        if deterministic:
            return self.action_bound * torch.tanh(mean), None
        epsilon = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
        pre_tanh = mean + log_std.exp() * epsilon
        action = self.action_bound * torch.tanh(pre_tanh)
        gaussian_log_prob = -0.5 * (epsilon.square() + 2 * log_std + math.log(2 * math.pi))
        # Exact stable log(1-tanh(u)^2), including the affine bound Jacobian.
        log_jacobian = 2 * (math.log(2) - pre_tanh - F.softplus(-2 * pre_tanh))
        log_prob = (gaussian_log_prob - log_jacobian - math.log(self.action_bound)).sum(dim=-1)
        return action, log_prob


class _EnsembleLinear(nn.Module):
    def __init__(self, ensemble_size, in_dim, out_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(ensemble_size, in_dim, out_dim))
        self.bias = nn.Parameter(torch.empty(ensemble_size, 1, out_dim))
        nn.init.uniform_(self.weight, -1 / math.sqrt(in_dim), 1 / math.sqrt(in_dim))
        nn.init.uniform_(self.bias, -1 / math.sqrt(in_dim), 1 / math.sqrt(in_dim))

    def forward(self, x):
        return torch.bmm(x, self.weight) + self.bias


class _EnsembleLayerNorm(nn.Module):
    """Normalize hidden units only; affine parameters are independent per critic.

    Inputs are (ensemble, batch, hidden). Neither examples nor ensemble members
    share normalization statistics or learned affine parameters.
    """
    def __init__(self, ensemble_size, hidden_dim, eps=1e-6):
        super().__init__()
        self.hidden_dim, self.eps = hidden_dim, eps
        self.weight = nn.Parameter(torch.ones(ensemble_size, 1, hidden_dim))
        self.bias = nn.Parameter(torch.zeros(ensemble_size, 1, hidden_dim))

    def forward(self, x):
        return F.layer_norm(x, (self.hidden_dim,), eps=self.eps) * self.weight + self.bias


class EnsembleCritic(nn.Module):
    """Independent MLP ensemble, vectorized without sharing learned parameters."""
    def __init__(self, obs_dim: int, config: SACConfig):
        super().__init__()
        self.ensemble_size = config.ensemble_size
        layers: list[nn.Module] = []
        width = obs_dim + config.action_dim
        for _ in range(config.hidden_layers):
            layers.append(_EnsembleLinear(config.ensemble_size, width, config.hidden_dim))
            if config.critic_layer_norm:
                layers.append(_EnsembleLayerNorm(config.ensemble_size, config.hidden_dim,
                                                 eps=config.layer_norm_eps))
            layers.append(nn.ReLU())
            width = config.hidden_dim
        layers.append(_EnsembleLinear(config.ensemble_size, width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, obs, actions):
        x = torch.cat((obs, actions), dim=-1).unsqueeze(0).expand(self.ensemble_size, -1, -1)
        return self.net(x).squeeze(-1)


def bellman_targets(rewards, costs, dones, next_reward_q, next_cost_q, next_log_prob,
                    alpha, gamma: float, gamma_c: float, *,
                    reward_reduction: str = 'min', cost_reduction: str = 'max'):
    """Soft reward and entropy-free cost targets with explicit ensemble rules.

    The opt-in mean rules remove extreme-head selection from TD bootstrapping.
    They do not change the policy objective, entropy convention, or cost budget.
    """
    if reward_reduction not in ('min', 'mean') or cost_reduction not in ('max', 'mean'):
        raise ValueError('Unsupported Bellman target reduction')
    qr = next_reward_q.min(dim=0).values if reward_reduction == 'min' else next_reward_q.mean(dim=0)
    qc = next_cost_q.max(dim=0).values if cost_reduction == 'max' else next_cost_q.mean(dim=0)
    mask = 1 - dones
    return (rewards + gamma * mask * (qr - alpha * next_log_prob),
            costs + gamma_c * mask * qc)


def _assert_finite(value: Any, context: str):
    # Group tensors by device: one host synchronization per device, including
    # when checking a whole ensemble's gradients. Inspect individual tensors
    # only on the exceptional failure path to retain useful diagnostics.
    groups: dict[torch.device, list[tuple[str, torch.Tensor]]] = {}

    def collect(item, label):
        if isinstance(item, torch.Tensor):
            groups.setdefault(item.device, []).append((label, item))
        elif isinstance(item, np.ndarray):
            if not np.isfinite(item).all():
                raise FloatingPointError(f'Nonfinite array in {label}')
        elif isinstance(item, dict):
            for key, child in item.items():
                collect(child, f'{label}.{key}')
        elif isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                collect(child, f'{label}[{index}]')
        elif isinstance(item, float) and not math.isfinite(item):
            raise FloatingPointError(f'Nonfinite scalar in {label}')

    collect(value, context)
    for tensors in groups.values():
        if not torch.stack([torch.isfinite(t).all() for _, t in tensors]).all():
            for label, tensor in tensors:
                if not torch.isfinite(tensor).all():
                    raise FloatingPointError(f'Nonfinite tensor in {label}')


class SACAgent:
    CHECKPOINT_VERSION = 2
    NORMALIZATION = {'kind': 'none', 'inputs': 'fixed_frozen_policy_embeddings_and_proprioception'}

    def __init__(self, obs_dim: int, config: SACConfig, device='cpu', seed: int = 0):
        if isinstance(obs_dim, bool) or not isinstance(obs_dim, int) or obs_dim <= 0:
            raise ValueError('obs_dim must be a positive integer')
        self.obs_dim, self.config, self.device = obs_dim, config, torch.device(device)
        # Initializing one agent must not perturb another experiment's CPU RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.actor = SquashedGaussianActor(obs_dim, config).to(self.device)
            self.reward_critic = EnsembleCritic(obs_dim, config).to(self.device)
            self.cost_critic = EnsembleCritic(obs_dim, config).to(self.device)
        self.target_reward_critic = copy.deepcopy(self.reward_critic).requires_grad_(False)
        self.target_cost_critic = copy.deepcopy(self.cost_critic).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.reward_optimizer = torch.optim.Adam(self.reward_critic.parameters(), lr=config.critic_lr)
        self.cost_optimizer = torch.optim.Adam(self.cost_critic.parameters(), lr=config.critic_lr)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(config.initial_alpha), device=self.device))
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.alpha_lr)
        self.generator = torch.Generator(device=self.device).manual_seed(seed + 1)
        self.lagrange_multiplier = float(config.initial_lambda)
        self.episode_costs = deque(maxlen=config.lambda_window)
        self.critic_updates = self.actor_updates = self.episodes = 0

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @property
    def target_entropy(self):
        return -self.config.action_dim / 2 if self.config.target_entropy is None else self.config.target_entropy

    def _observation(self, obs):
        value = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if value.ndim not in (1, 2) or value.shape[-1] != self.obs_dim or not torch.isfinite(value).all():
            raise ValueError(f'Expected finite (..., {self.obs_dim}) observation')
        return value

    @torch.no_grad()
    def act(self, obs, deterministic=False) -> np.ndarray:
        value = self._observation(obs)
        single = value.ndim == 1
        action, _ = self.actor.sample(value.unsqueeze(0) if single else value, self.generator, deterministic)
        _assert_finite(action, 'action')
        return action.cpu().numpy()[0] if single else action.cpu().numpy()

    @staticmethod
    def _step(loss, optimizer, parameters, label):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        _assert_finite([loss, [p.grad for p in parameters if p.grad is not None]], f'{label}.loss_and_gradients')
        optimizer.step()
        # Fail at the first corrupted update rather than emitting a viable-looking checkpoint.
        _assert_finite(parameters, f'{label}.parameters')

    def update(self, replay: ReplayBuffer, batch_size: int = 256, utd: int | None = None):
        if (replay.obs_dim, replay.action_dim) != (self.obs_dim, self.config.action_dim):
            raise ValueError('Replay observation/action contract differs from agent')
        updates = self.config.utd if utd is None else utd
        if isinstance(updates, bool) or not isinstance(updates, int) or updates <= 0:
            raise ValueError('utd must be a positive integer')
        config = self.config
        reward_losses, cost_losses = [], []
        reward_parameters, cost_parameters = list(self.reward_critic.parameters()), list(self.cost_critic.parameters())
        for _ in range(updates):
            batch = replay.sample(batch_size, self.device)
            if torch.any(batch['actions'].abs() > config.action_bound + 1e-6):
                raise ValueError('Replay noise action exceeds configured action bound')
            with torch.no_grad():
                next_action, next_log_prob = self.actor.sample(batch['next_obs'], self.generator)
                yr, yc = bellman_targets(batch['rewards'], batch['costs'], batch['dones'],
                                        self.target_reward_critic(batch['next_obs'], next_action),
                                        self.target_cost_critic(batch['next_obs'], next_action),
                                        next_log_prob, self.alpha, config.gamma, config.gamma_c,
                                        reward_reduction=config.reward_target_reduction,
                                        cost_reduction=config.cost_target_reduction)
            reward_loss = (self.reward_critic(batch['obs'], batch['actions']) - yr.unsqueeze(0)).square().mean()
            cost_loss = (self.cost_critic(batch['obs'], batch['actions']) - yc.unsqueeze(0)).square().mean()
            self._step(reward_loss, self.reward_optimizer, reward_parameters, 'reward_critic')
            self._step(cost_loss, self.cost_optimizer, cost_parameters, 'cost_critic')
            with torch.no_grad():
                for target, source in ((self.target_reward_critic, self.reward_critic),
                                       (self.target_cost_critic, self.cost_critic)):
                    for target_p, source_p in zip(target.parameters(), source.parameters()):
                        target_p.lerp_(source_p, config.tau)
            self.critic_updates += 1
            reward_losses.append(reward_loss.detach())
            cost_losses.append(cost_loss.detach())
        # Only the actor sees gradients through Q(s,z); critics are fixed here.
        self.reward_critic.requires_grad_(False)
        self.cost_critic.requires_grad_(False)
        try:
            obs = replay.sample(batch_size, self.device)['obs']
            action, log_prob = self.actor.sample(obs, self.generator)
            qr = self.reward_critic(obs, action).min(dim=0).values
            qc = self.cost_critic(obs, action).max(dim=0).values
            actor_loss = (-qr + self.lagrange_multiplier * qc + self.alpha.detach() * log_prob).mean()
            self._step(actor_loss, self.actor_optimizer, list(self.actor.parameters()), 'actor')
        finally:
            self.reward_critic.requires_grad_(True)
            self.cost_critic.requires_grad_(True)
        # Standard SAC log-alpha parameterization; entropy samples are detached.
        alpha_loss = -(self.log_alpha * (log_prob.detach() + self.target_entropy)).mean()
        self._step(alpha_loss, self.alpha_optimizer, [self.log_alpha], 'alpha')
        self.actor_updates += 1
        metrics = dict(reward_critic_loss=float(torch.stack(reward_losses).mean()),
                       cost_critic_loss=float(torch.stack(cost_losses).mean()), actor_loss=float(actor_loss.detach()),
                       alpha_loss=float(alpha_loss.detach()), alpha=float(self.alpha.detach()),
                       lagrange_multiplier=self.lagrange_multiplier, entropy=float(-log_prob.detach().mean()),
                       reward_q=float(qr.detach().mean()), cost_q=float(qc.detach().mean()),
                       critic_updates=self.critic_updates, actor_updates=self.actor_updates)
        _assert_finite(metrics, 'update_metrics')
        return metrics

    def finish_episode(self, discounted_cost: float, *, eligible: bool = True):
        """Update lambda from a moving mean of sum_t gamma_c**t * c_t."""
        if not math.isfinite(discounted_cost) or discounted_cost < 0:
            raise ValueError('Discounted episode intervention cost must be finite and nonnegative')
        if eligible:
            self.episode_costs.append(float(discounted_cost))
        mean_cost = float(np.mean(self.episode_costs)) if self.episode_costs else None
        updated = (eligible and self.config.lambda_mode == 'auto'
                   and len(self.episode_costs) >= self.config.lambda_min_episodes)
        if updated:
            self.lagrange_multiplier = max(0.0, self.lagrange_multiplier + self.config.lambda_lr * (mean_cost - self.config.budget))
        if not math.isfinite(self.lagrange_multiplier):
            raise FloatingPointError('Nonfinite Lagrange multiplier')
        self.episodes += 1
        return dict(discounted_episode_cost=float(discounted_cost), moving_episode_cost=mean_cost,
                    budget=self.config.budget, lagrange_multiplier=self.lagrange_multiplier, episodes=self.episodes,
                    dual_updated=updated, eligible=eligible, lambda_mode=self.config.lambda_mode)

    def save(self, path, replay: ReplayBuffer | None = None, metadata: dict | None = None):
        """Atomically save a *trusted local* PyTorch resume bundle, including replay."""
        if replay is not None and (replay.obs_dim, replay.action_dim) != (self.obs_dim, self.config.action_dim):
            raise ValueError('Cannot checkpoint an incompatible replay buffer')
        import json
        metadata = {} if metadata is None else copy.deepcopy(metadata)
        json.dumps(metadata, allow_nan=False)  # feature/run provenance must be portable JSON
        state = dict(version=self.CHECKPOINT_VERSION, obs_dim=self.obs_dim, config=asdict(self.config),
                     normalization=self.NORMALIZATION, metadata=metadata,
                     networks={name: getattr(self, name).state_dict() for name in
                               ('actor', 'reward_critic', 'cost_critic', 'target_reward_critic', 'target_cost_critic')},
                     optimizers={name: getattr(self, name).state_dict() for name in
                                 ('actor_optimizer', 'reward_optimizer', 'cost_optimizer', 'alpha_optimizer')},
                     log_alpha=self.log_alpha.detach().clone(), lagrange_multiplier=self.lagrange_multiplier,
                     episode_costs=list(self.episode_costs), episodes=self.episodes,
                     critic_updates=self.critic_updates, actor_updates=self.actor_updates,
                     generator_state=self.generator.get_state(), generator_device_type=self.device.type,
                     torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(), python_rng=random.getstate(),
                     replay=None if replay is None else replay.state_dict())
        _assert_finite(state, 'checkpoint')
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=f'.{destination.name}.', suffix='.tmp', dir=destination.parent)
        try:
            with os.fdopen(fd, 'wb') as handle:
                torch.save(state, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
            directory_fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    @classmethod
    def load(cls, path, device='cpu', restore_rng: bool = True):
        """Return (agent, replay_or_none, metadata); load only a trusted own bundle.

        Deterministic inference is portable. Exact stochastic continuation requires
        the same device type, because CPU and CUDA use different RNG algorithms.
        """
        state = torch.load(path, map_location='cpu', weights_only=False)
        if state.get('version') != cls.CHECKPOINT_VERSION or state.get('normalization') != cls.NORMALIZATION:
            raise ValueError('Unsupported learner checkpoint/normalization contract')
        if set(state['networks']) != {'actor', 'reward_critic', 'cost_critic', 'target_reward_critic', 'target_cost_critic'}:
            raise ValueError('Incomplete or unknown network checkpoint schema')
        if set(state['optimizers']) != {'actor_optimizer', 'reward_optimizer', 'cost_optimizer', 'alpha_optimizer'}:
            raise ValueError('Incomplete or unknown optimizer checkpoint schema')
        _assert_finite(state, 'checkpoint')
        agent = cls(state['obs_dim'], SACConfig(**state['config']), device=device)
        for name, parameters in state['networks'].items():
            getattr(agent, name).load_state_dict(parameters, strict=True)
        for name, optimizer in state['optimizers'].items():
            getattr(agent, name).load_state_dict(optimizer)
        with torch.no_grad():
            agent.log_alpha.copy_(state['log_alpha'].to(agent.device))
        agent.lagrange_multiplier = float(state['lagrange_multiplier'])
        if agent.lagrange_multiplier < 0 or any(c < 0 for c in state['episode_costs']):
            raise ValueError('Invalid saved dual state')
        agent.episode_costs.extend(state['episode_costs'])
        for name in ('episodes', 'critic_updates', 'actor_updates'):
            if not isinstance(state[name], int) or state[name] < 0:
                raise ValueError(f'Invalid saved {name}')
            setattr(agent, name, state[name])
        if restore_rng:
            if state['generator_device_type'] != agent.device.type:
                raise ValueError('Exact resume requires the same device type; use restore_rng=False for inference')
            agent.generator.set_state(state['generator_state'])
            torch.set_rng_state(state['torch_rng'])
            np.random.set_state(state['numpy_rng'])
            random.setstate(state['python_rng'])
        replay = None
        if state['replay'] is not None:
            replay_state = state['replay']
            replay = ReplayBuffer(replay_state['capacity'], replay_state['obs_dim'], replay_state['action_dim'])
            replay.load_state_dict(replay_state)
            if (replay.obs_dim, replay.action_dim) != (agent.obs_dim, agent.config.action_dim):
                raise ValueError('Checkpoint replay and agent dimensions disagree')
        return agent, replay, copy.deepcopy(state['metadata'])
