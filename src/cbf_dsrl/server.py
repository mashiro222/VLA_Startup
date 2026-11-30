"""Frozen official pi05 policy with observable features and controlled DSRL noise.

Only RPC routing is custom: every decoded action uses official Policy.infer.
No learned parameters, obstacle coordinates, or CBF diagnostics enter this server.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np

FEATURE_SCHEMA = 'siglip-front-wrist+masked-prompt-mean-layernorm+official-normalized-proprio8-v2'
OBS_KEYS = {'observation/image', 'observation/wrist_image', 'observation/state', 'prompt'}
RPC_KEYS = {'__vla_rng', '__dsrl_op', '__dsrl_noise'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_observation(obs):
    """Fail closed on unknown inputs, including accidental privileged state."""
    if set(obs) != OBS_KEYS:
        raise ValueError(f'Expected only observable policy keys; got {sorted(obs)}')
    for name in ('observation/image', 'observation/wrist_image'):
        image = np.asarray(obs[name])
        if image.dtype != np.uint8 or image.shape != (224, 224, 3):
            raise ValueError(f'{name} must be uint8 RGB [224,224,3] after Arena image adapter')
    state = np.asarray(obs['observation/state'])
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError('Expected finite proprio [eef_xyz,axis_angle_xyz,gripper_qpos2]')
    if not isinstance(obs['prompt'], str) or not obs['prompt'].strip():
        raise ValueError('Prompt must be a nonempty string')


def noise_chunk(noise, *, horizon=10, bound=1.0):
    z = np.asarray(noise, dtype=np.float32)
    if z.shape != (32,) or not np.isfinite(z).all() or np.any(np.abs(z) > bound):
        raise ValueError(f'DSRL noise must be finite [32] within [-{bound},{bound}]')
    return np.repeat(z[None, :], horizon, axis=0)


def validate_rng(rng):
    values = np.asarray(rng)
    if values.shape != (2,) or not np.issubdtype(values.dtype, np.integer):
        raise ValueError('Expected two uint32 JAX key words')
    if np.any(values < 0) or np.any(values > np.iinfo(np.uint32).max):
        raise ValueError('JAX key words out of uint32 range')
    return values.astype(np.uint32)


def validate_actions(result):
    actions = np.asarray(result['actions'])
    if actions.shape != (10, 7) or not np.isfinite(actions).all():
        raise ValueError(f'Expected finite official action chunk [10,7], got {actions.shape}')
    # Do not clip: controller saturation is official behavior and must be measured.
    return actions


class FrozenPolicyRPC:
    """Dependency-injected boundary, allowing mock tests without JAX/GPU imports."""
    def __init__(self, infer, features, audit, *, feature_dim, noise_bound=1.0):
        if feature_dim <= 0 or not np.isfinite(noise_bound) or noise_bound <= 0:
            raise ValueError('Feature dimension and finite noise bound must be positive')
        self._infer = infer
        self._features = features
        self._audit = audit
        self.feature_dim = feature_dim
        self.noise_bound = noise_bound

    def infer(self, request):
        obs = dict(request)
        op = obs.pop('__dsrl_op', 'infer')
        rng = validate_rng(obs.pop('__vla_rng'))
        noise = obs.pop('__dsrl_noise', None)
        validate_observation(obs)
        if op not in {'infer', 'features', 'audit'}:
            raise ValueError(f'Unknown DSRL operation: {op}')
        if op != 'infer' and noise is not None:
            raise ValueError('Noise is only accepted by infer')
        if op == 'features':
            features = np.asarray(self._features(obs), dtype=np.float32)
            if features.shape != (self.feature_dim,) or not np.isfinite(features).all():
                raise ValueError('Invalid frozen observable feature vector')
            return {'features': features, '__vla_rng': rng.tolist()}
        if op == 'audit':
            return {'audit': self._audit(obs, rng), '__vla_rng': rng.tolist()}
        chunk = None if noise is None else noise_chunk(noise, bound=self.noise_bound)
        result, next_rng = self._infer(obs, rng, chunk)
        validate_actions(result)
        return dict(result, __vla_rng=validate_rng(next_rng).tolist())


def norm_comparison(explicit, automatic):
    """Missing data is never equality; recognize the actual NormStats schema."""
    result = {}
    if set(explicit) != {'state', 'actions'} or set(automatic) != set(explicit):
        raise ValueError('Unexpected normalization dictionary keys')
    for name, width in [('state', 8), ('actions', 7)]:
        result[name] = {}
        for field in ['mean', 'std', 'q01', 'q99']:
            a = np.asarray(getattr(explicit[name], field))
            b = np.asarray(getattr(automatic[name], field))
            if a.shape != (width,) or b.shape != a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f'Invalid normalization statistic {name}.{field}')
            result[name][field] = {'identical': bool(np.array_equal(a, b)), 'max_abs_diff': float(np.max(np.abs(a - b)))}
        if np.any(np.asarray(explicit[name].std) <= 0) or np.any(np.asarray(explicit[name].q99) <= np.asarray(explicit[name].q01)):
            raise ValueError(f'Degenerate normalization dimensions in {name}')
    return result


def build_policy(cfg, *, run_dir, config_path, root):
    """Load once, freeze once; this function is only called inside a GPU job."""
    import jax
    import jax.numpy as jnp
    from flax import nnx
    from vla_arena.models.openpi.src.openpi import transforms
    from vla_arena.models.openpi.src.openpi.models import model as model_lib, gemma
    from vla_arena.models.openpi.src.openpi.policies.policy import Policy
    from vla_arena.models.openpi.src.openpi.policies.policy_config import create_trained_policy, _resolve_policy_norm_stats
    from vla_arena.models.openpi.src.openpi.shared import normalize, nnx_utils
    from vla_arena.models.openpi.src.openpi.training.config import get_config

    if not any(device.platform == 'gpu' for device in jax.devices()):
        raise RuntimeError('Real frozen-policy loading requires an allocated GPU')
    checkpoint = root / cfg['checkpoint']
    norm_path = checkpoint / cfg['norm_stats']
    stats = normalize.load(norm_path.parent)
    config = get_config(cfg['policy_config'])
    if config.model.action_horizon != 10 or config.model.action_dim != 32 or not config.model.pi05:
        raise ValueError('RSS pilot requires frozen pi05 H=10, model action dim=32')
    data_config = config.data.create(config.assets_dirs, config.model)
    auto_stats = _resolve_policy_norm_stats(data_config, checkpoint, None)
    norm_checks = norm_comparison(stats, auto_stats)
    if not all(field['identical'] for fields in norm_checks.values() for field in fields.values()):
        raise ValueError('Automatic and explicit checkpoint normalization disagree')
    policy = create_trained_policy(config, checkpoint, norm_stats=stats,
                                  sample_kwargs={'num_steps': cfg['evaluation']['num_steps']})
    if policy._is_pytorch_model:
        raise ValueError('RSS pilot currently requires the pinned official JAX checkpoint')
    policy._model.eval()
    # Same frozen weights, separately reconstructed official transforms using auto stats.
    reference = Policy(policy._model, transforms=[transforms.InjectDefaultPrompt(None),
        *data_config.data_transforms.inputs,
        transforms.Normalize(auto_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.model_transforms.inputs], output_transforms=[
        *data_config.model_transforms.outputs,
        transforms.Unnormalize(auto_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.data_transforms.outputs], sample_kwargs={'num_steps': cfg['evaluation']['num_steps']})
    # Reuse the compiled denoiser to avoid a second compilation/parameter allocation.
    reference._sample_actions = policy._sample_actions

    class Encoder(nnx.Module):
        def __init__(self, image_encoder, language_encoder):
            self.image_encoder = image_encoder
            self.language_encoder = language_encoder

        def __call__(self, observation):
            observation = model_lib.preprocess_observation(None, observation, train=False)
            pooled = []
            for camera in ('base_0_rgb', 'left_wrist_0_rgb'):
                tokens, _ = self.image_encoder(observation.images[camera], train=False)
                values = jnp.mean(tokens.astype(jnp.float32), axis=1)
                values = (values - values.mean(axis=-1, keepdims=True)) / jnp.sqrt(values.var(axis=-1, keepdims=True) + 1e-5)
                pooled.append(values)
            # The actor must distinguish instructions sharing the same visible scene.
            tokens = self.language_encoder(observation.tokenized_prompt, method='embed').astype(jnp.float32)
            mask = observation.tokenized_prompt_mask[..., None].astype(jnp.float32)
            values = (tokens * mask).sum(axis=1) / jnp.maximum(mask.sum(axis=1), 1)
            values = (values - values.mean(axis=-1, keepdims=True)) / jnp.sqrt(values.var(axis=-1, keepdims=True) + 1e-5)
            pooled.append(values)
            return jnp.concatenate([*pooled, observation.state[:, :8]], axis=-1)

    encoder = nnx_utils.module_jit(Encoder(policy._model.PaliGemma.img, policy._model.PaliGemma.llm).__call__)
    feature_dim = 3 * gemma.get_config(config.model.paligemma_variant).width + 8

    def transformed(observation):
        values = policy._input_transform(jax.tree.map(lambda x: x, observation))
        return model_lib.Observation.from_dict(jax.tree.map(lambda x: jnp.asarray(x)[None, ...], values))

    def features(observation):
        return np.asarray(encoder(transformed(observation))[0], dtype=np.float32)

    def infer(observation, rng, noise):
        policy._rng = jax.random.wrap_key_data(rng)
        result = policy.infer(observation, noise=noise)
        return result, np.asarray(jax.random.key_data(policy._rng))

    norm_meta = json.loads((root / 'config/cbf_static/checkpoint.json').read_text())
    expected_norm = next(item for item in norm_meta['files'] if item['path'] == cfg['norm_stats'])
    if digest(norm_path) != expected_norm['sha256']:
        raise ValueError('Normalization contents do not match the pinned checkpoint manifest')
    metadata = {'model': cfg['policy_config'], 'run_config_sha256': digest(config_path),
                'norm_sha256': digest(norm_path), 'checkpoint_revision': norm_meta['revision'],
                'feature_schema': FEATURE_SCHEMA, 'feature_dim': feature_dim,
                'action_horizon': 10, 'noise_dim': 32, 'real_action_dim': 7,
                'noise_bound': cfg.get('dsrl', {}).get('noise_bound', 1.0),
                'policy_config_source_sha256': digest(Path(__import__(get_config.__module__, fromlist=['__file__']).__file__)),
                'frozen_base': True, 'num_steps': cfg['evaluation']['num_steps'],
                'deterministic_model': bool(policy._model.deterministic),
                'jax_version': jax.__version__, 'devices': [str(x) for x in jax.devices()],
                'determinism_environment': {k: os.environ.get(k) for k in ['XLA_FLAGS', 'CUBLAS_WORKSPACE_CONFIG', 'TF_DETERMINISTIC_OPS']}}

    def audit(observation, rng):
        z0 = np.zeros(32, np.float32)
        z1 = np.linspace(-0.5, 0.5, 32, dtype=np.float32)
        a, _ = infer(observation, rng, noise_chunk(z0))
        # Different RNG with supplied noise must not change deterministic denoising.
        b, _ = infer(observation, rng ^ np.array([123, 456], np.uint32), noise_chunk(z0))
        c, _ = infer(observation, rng, noise_chunk(z1))
        reference._rng = jax.random.wrap_key_data(rng)
        official = reference.infer(observation, noise=noise_chunk(z0))
        raw, _ = infer(observation, rng, None)
        reference._rng = jax.random.wrap_key_data(rng)
        official_gaussian = reference.infer(observation)
        for out in (a, b, c, official, raw, official_gaussian):
            validate_actions(out)
        actions = a['actions']
        f1, f2 = features(observation), features(observation)
        alternate_prompt = dict(observation, prompt='different instruction for testing observable language features')
        if alternate_prompt['prompt'] == observation['prompt']:
            alternate_prompt['prompt'] = 'move the robot arm to the left'
        f3 = features(alternate_prompt)
        checks = {'same_noise_different_rng_identical': bool(np.array_equal(actions, b['actions'])),
            'changed_noise_changes_actions': bool(np.max(np.abs(actions - c['actions'])) > 1e-6),
            'official_vs_rpc_explicit_noise_identical': bool(np.array_equal(actions, official['actions'])),
            'official_vs_rpc_gaussian_identical': bool(np.array_equal(raw['actions'], official_gaussian['actions'])),
            'features_finite_expected_dim': bool(f1.shape == (feature_dim,) and np.isfinite(f1).all()),
            'features_deterministic': bool(np.array_equal(f1, f2)),
            'changed_prompt_changes_features': bool(np.max(np.abs(f1 - f3)) > 1e-6)}
        observed = transformed(observation)
        report = {'status': 'ok' if all(checks.values()) else 'fail', 'checks': checks,
            'norm_comparison': norm_checks, 'metadata': metadata,
            'changed_noise_action_max_abs_delta': float(np.max(np.abs(actions - c['actions']))),
            'action_min_per_dim': actions.min(axis=0).tolist(), 'action_max_per_dim': actions.max(axis=0).tolist(),
            'gaussian_action_mean_per_dim': raw['actions'].mean(axis=0).tolist(),
            'gaussian_action_outside_controller_unit_range_fraction': (np.abs(raw['actions']) > 1).mean(axis=0).tolist(),
            'normalized_proprio': np.asarray(observed.state[0, :8]).tolist(),
            'image_model_shapes': {k: list(v.shape) for k, v in observed.images.items()},
            'image_model_ranges': {k: [float(v.min()), float(v.max())] for k, v in observed.images.items()},
            'limitations': ['One observation proves interface liveness, not benchmark competence.',
                'Training image provenance, wrist extrinsics and normalization adequacy require matching training samples.',
                'Checkpoint action statistics suggest a possible extra-delta convention mismatch; controlled rollout needed.']}
        destination = run_dir / 'policy-audit.json'
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(destination)
        if report['status'] != 'ok':
            raise RuntimeError(f'Policy boundary self-test failed; see {destination}')
        return report

    return FrozenPolicyRPC(infer, features, audit, feature_dim=feature_dim,
                           noise_bound=metadata['noise_bound']), metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    from cbf_static.common import ROOT
    from arena_startup.transport import ArenaPolicyServer
    run_dir = (ROOT / args.run).resolve()
    config_path = run_dir / 'config.json'
    cfg = json.loads(config_path.read_text())
    policy, metadata = build_policy(cfg, run_dir=run_dir, config_path=config_path, root=ROOT)
    logging.info('Frozen DSRL policy metadata: %s', metadata)
    ArenaPolicyServer(policy, host='127.0.0.1', port=args.port, metadata=metadata).serve_forever()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, force=True)
    main()
