"""Actual intervention diagnostics, kept separate from clipping and OOD claims."""
import numpy as np


def intervention_metrics(corrections, costs, clipping, states, epsilon, scale_m, window=60):
    delta,cost,clip=(np.asarray(x,dtype=float) for x in (corrections,costs,clipping))
    if delta.ndim!=1 or not len(delta) or cost.shape!=delta.shape or clip.shape!=delta.shape:
        raise ValueError('Step metric arrays must have equal nonzero lengths')
    if not all(np.isfinite(x).all() for x in (delta,cost,clip)) or any(np.any(x<0) for x in (delta,cost,clip)):
        raise ValueError('Invalid step metrics')
    if not epsilon>0 or not scale_m>0:
        raise ValueError('Positive threshold and action conversion required')
    hit=delta>epsilon
    state=np.asarray(states,dtype=float)
    if state.ndim!=2 or state.shape[0]!=len(delta) or state.shape[1]<3:
        raise ValueError('State trace does not match control steps')
    # Motion diagnostic only: low EEF motion is not itself failure or OOD.
    low_motion=[np.max(np.linalg.norm(state[i:i+window,:3]-state[i,:3],axis=1))<=.01
                for i in range(max(0,len(state)-window+1))]
    return dict(intervention_steps=int(hit.sum()),intervention_frequency=float(hit.mean()),
        intervention_events=int(np.count_nonzero(hit & ~np.r_[False,hit[:-1]])),
        intervention_epsilon_action=float(epsilon),
        mean_intervention_action=float(delta.mean()),cumulative_intervention_action=float(delta.sum()),
        p95_intervention_action=float(np.quantile(delta,.95)),
        mean_intervention_m=float(scale_m*delta.mean()),
        mean_control_intervention_cost=float(cost.mean()),cumulative_control_intervention_cost=float(cost.sum()),
        clipping_steps=int(np.count_nonzero(clip>1e-8)),clipping_frequency=float(np.mean(clip>1e-8)),
        mean_clipping_action=float(clip.mean()),
        low_motion_window_fraction=float(np.mean(low_motion)) if low_motion else None,
        low_motion_windows=len(low_motion))
