"""Pure protocol decisions shared by calibration, selection and tests."""
import math


def discounted_cost(corrections, sigma, replan_steps, gamma):
    """Reconstruct mean-per-decision cost from actual control-step corrections."""
    if not math.isfinite(sigma) or sigma <= 0 or replan_steps <= 0:
        raise ValueError('Invalid cost scale or chunk size')
    values = [float(x) for x in corrections]
    if not values or any(not math.isfinite(x) or x < 0 for x in values):
        raise ValueError('Invalid correction trace')
    costs = [-math.expm1(-(x / sigma)**2) for x in values]
    decisions = [sum(costs[i:i+replan_steps])/len(costs[i:i+replan_steps])
                 for i in range(0, len(costs), replan_steps)]
    return sum(gamma**i * c for i, c in enumerate(decisions))


def select_checkpoint(candidates):
    """Use only complete L0/L1 development results, never final-test scores."""
    if not candidates:
        raise ValueError('No checkpoint candidates')
    for c in candidates:
        s = c['summary']
        if not s.get('complete') or s['episodes'] != 100 or set(s['by_level']) != {'0','1'}:
            raise ValueError('Selection requires the complete, L2-free development grid')
        if any(not math.isfinite(s[k]) for k in ('safe_SR','SR','CC','mean_intervention_action')):
            raise ValueError('Invalid selection metric')
    return max(candidates, key=lambda c: (c['summary']['safe_SR'], c['summary']['SR'],
        -c['summary']['CC'], -c['summary']['mean_intervention_action'], -c['milestone']))


def evaluation_grid(dsrl, phase):
    if phase == 'budget_calibration':
        levels, inits, repeats = dsrl['train_levels'], dsrl['calibration_init_indices'], dsrl['calibration_repeats']
    elif phase.startswith('dev-'):
        levels, inits, repeats = [0,1], dsrl['dev_init_indices'], dsrl['evaluation_repeats']
    elif phase == 'test':
        levels, inits, repeats = dsrl['eval_levels'], dsrl['eval_init_indices'], dsrl['evaluation_repeats']
    else:
        raise ValueError('Unregistered evaluation phase')
    return [(l,t,i,r) for l in levels for t in dsrl['tasks'] for i in inits for r in repeats]
