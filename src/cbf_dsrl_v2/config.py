"""Explicit learner wiring, split guards and reproducible branch definitions."""
from dataclasses import asdict, fields
import math


def learner_config(dsrl, budget):
    from .learner import SACConfig
    requested = dict(dsrl['learner'])
    allowed = {f.name for f in fields(SACConfig)} - {'budget'}
    if set(requested) - allowed:
        raise ValueError('Unknown learner parameters: ' + str(set(requested) - allowed))
    if allowed - set(requested):
        raise ValueError('Missing explicit learner parameters: ' + str(allowed - set(requested)))
    result = SACConfig(budget=budget, **requested)
    for key in ('gamma', 'gamma_c', 'utd'):
        if getattr(result, key) != dsrl[key]:
            raise ValueError('Learner/environment mismatch: ' + key)
    if result.action_bound != dsrl['noise_bound'] or result.action_dim != 32:
        raise ValueError('Actor and frozen-policy noise contracts differ')
    return result


def validate_settings(dsrl):
    splits = [set(dsrl[k]) for k in ('train_init_indices', 'dev_init_indices', 'eval_init_indices')]
    if any(not s for s in splits) or any(a & b for i,a in enumerate(splits) for b in splits[i+1:]):
        raise ValueError('Initial-state splits must be nonempty and disjoint')
    if not set(dsrl['calibration_init_indices']) <= splits[0]:
        raise ValueError('Calibration must use the training pool')
    if dsrl['train_levels'] != [1] or dsrl['tasks'] != list(range(5)):
        raise ValueError('This protocol trains all five static L1 tasks only')
    if dsrl['mode'] != 'B' or dsrl['collision_weight'] != 0:
        raise ValueError('This protocol is Mode B with intervention-only learning cost')
    if not math.isfinite(dsrl['sigma_action']) or dsrl['sigma_action'] <= 0:
        raise ValueError('Positive normalized action sigma required')
    if dsrl['warmup_decisions'] < dsrl['batch_size'] or dsrl['replay_capacity'] < dsrl['warmup_decisions']:
        raise ValueError('Replay/warmup must support the requested batch')
    learner_config(dsrl, 1.0)


def configure_branch(dsrl, branch, fixed_lambda=1.0):
    """Set all learner fields explicitly. A/B/C all execute Mode B."""
    from .learner import SACConfig
    learner = asdict(SACConfig(budget=1.0))
    del learner['budget']
    # New runs follow the paper's hidden-layer normalization recommendation.
    # SACConfig defaults remain False so legacy checkpoints load exactly.
    learner.update(actor_layer_norm=True, critic_layer_norm=True)
    learner['target_entropy']=-16.0
    if branch == 'A':
        learner.update(lambda_mode='off', initial_lambda=0.0)
    elif branch == 'B':
        learner.update(lambda_mode='auto')
    elif branch == 'C':
        if not math.isfinite(fixed_lambda) or fixed_lambda <= 0:
            raise ValueError('Fixed-lambda control needs a positive coefficient')
        learner.update(lambda_mode='fixed', initial_lambda=fixed_lambda)
    else:
        raise ValueError('Unknown branch')
    dsrl.update(branch=branch, learner=learner, noise_bound=learner['action_bound'])
    return dsrl
