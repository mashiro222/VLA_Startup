# CBF implementation and AEGIS comparison — 2026-12-01

Read-only audit of existing code, archived results, and the primary AEGIS paper. No new simulation, filter change, or experiment submission. Existing registered runs remain unchanged.

## Implemented filter and provenance

The project explicitly describes the implementation as **VLSA/AEGIS-inspired GT geometry, gripper-sphere, translation-only CBF**, not an AEGIS reproduction: [original design](../../docs/cbf-static-obstacles.md).

Current execution: [env.py](../../src/cbf_dsrl_v2/env.py), [filter.py](../../src/cbf_static/filter.py), [geometry.py](../../src/cbf_static/geometry.py), [scene.py](../../src/cbf_static/scene.py).

- Clip nominal translation into [-1,1], then minimize squared translation deviation subject to all selected obstacle constraints and the same action bounds. Rotation and gripper commands are unchanged.
- Obtain obstacle collision geometry from MuJoCo ground truth; fit a minimum-volume enclosing ellipsoid, then conservatively inflate for a 0.05 m gripper sphere and 0.01 m margin. Target and receptacle are excluded; obstacle selection is checked against Arena cost predicates.
- At each control step, impose `k * grad(h_i)^T R u >= -gamma * h_i`, with `h_i=(p-c_i)^T A_i (p-c_i)-1`, gamma=0.3, k=0.011192421322018087 m/action unit. Control frequency is 20 Hz; all obstacles are considered each step, although policy inference replans every five steps.
- OSQP solves a three-variable hard-constrained QP; there is no safety slack. On failure, translation becomes zero and rotation/gripper commands remain unchanged. That fallback is not a general safety guarantee.
- The gripper sphere is an experimental proxy, not a proven enclosure of all finger configurations. Arm links and held objects are not included in constraints.

## Primary-paper comparison

Source: Hu et al., *VLSA: Vision-Language-Action Models with Plug-and-Play Safety Constraint Layer*, [arXiv v2](https://arxiv.org/html/2512.11891v2), Sections IV-C, V-A and V-C; [official repository](https://github.com/THU-RCSCT/vlsa-aegis).

AEGIS models the end effector as an oriented, offset ellipsoid and constructs a separating-plane barrier with an auxiliary virtual state. The paper evaluates both translation-only and full-action variants. Its perception pipeline selects a critical obstacle with a VLM and estimates geometry from images/depth. Our implementation uses simulator geometry and all designated obstacles, but simplifies the robot geometry and correction space. This is not an overall performance ordering. AEGIS also reports unprotected-link collisions and safety-induced distribution shift; it is not whole-body protection or a task-completion guarantee. Its reported scores are on SafeLIBERO, not our Arena protocol.

## Verified observations

Recounted the 150 `*/episode.json` records in `runs/rss-method-20261129-baseline/test/` using Python standard-library JSON parsing:

| Current H200 baseline + CBF | Count |
|---|---:|
| Episodes | 150 |
| Control steps | 26,805 |
| Task successes | 102 (68.00%) |
| Successful episodes with official CC=0 | 98 (65.33%) |
| Episodes with official CC>0 | 21 (14.00%) |
| Filter solver failures | 0 |

CC-positive episode counts by level are L0=0/50, L1=7/50, L2=14/50. Official CC includes Arena predicates and terminal cost, so CC>0 must not be equated to a specific physical contact component without inspecting the event.

The empirical displacement calibration used 467 selected samples and reported held-out relative RMSE **0.3098251681**. It was accepted as an approximation, not a robust safety certificate. Samples excluded contact, grasping, large rotations, and nearly zero translations. This does not establish comparable model accuracy during contact or grasping. Source: [calibration.json](../cbf-single-gpu-20261111-001/calibration/calibration.json).

The current method traces contain raw/nominal/projected actions, costs, states and QP statuses, but not full per-step obstacle geometry, barrier slack or physical contact-component records. Therefore this audit cannot assign the current 21 CC-positive episodes to a particular filter failure mechanism.

Separate historical diagnostic data, **not the current 150-episode protocol**, provide evidence that geometric protection is imperfect: in the 2026-11-11 all-obstacle condition C2, gripper-obstacle contacts occurred in 28/500 L1 episodes and 57/500 L2 episodes; target-object contacts in 33/500 and 156/500. These categories overlap and the historical filter/action-reference setup differs. These counts must not be merged with current results or used to attribute current failures. Source: `reports/cbf-single-gpu-20261111-001/full/contact-components.csv`.

## Interpretation and next discriminating checks

1. No solver failures does not mean the physical model or coverage is correct. Check collisions against the actually protected geometry, initial barrier values, and predicted-versus-realized motion.
2. Conservative outer ellipsoids can block physically usable gaps; local action projection does not plan a route around obstacles. Whether this causes particular failures requires matched traces or replay.
3. Intervention-only cost measures agreement with this filter. Unprotected hazards can have low cost, and conservative geometry can cause penalties on physically feasible actions. Lower cost alone cannot establish improved safety.
4. The critic instability remains a separate learning issue: an imperfect filter may change the reward/cost distribution, but does not make true bounded-cost returns arbitrarily large. AEGIS substitution is not a demonstrated fix for critic divergence.
5. If a filter change is tested, compare base+filter and learned-policy+the same filter on matched tasks/states/seeds/hardware. Recalibrate d and retrain for the changed intervention distribution. Keep this separate from the LayerNorm-only experiment.

Current evidence supports auditing geometry coverage and tracking alongside the learner. It does **not** establish that AEGIS would outperform this filter on Arena, nor that the filter is the sole cause of the learned policy's regression.
