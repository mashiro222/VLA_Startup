# Multi-obstacle hypothesis and implementation feasibility

Date: 2026-12-01. Status: read-only source audit and proposed experimental design; no custom scenes have been rendered, validated, or submitted as jobs. Existing registered experiments are unchanged.

Decision update, 2026-12-01: the user deferred this extension because of the deadline. Continue using existing Arena tasks; the proposal below is retained for reference and is not an active implementation plan.

## RSS 2027 requirements

Primary sources checked on 2026-12-01:

- [Reviewer Guidelines](https://roboticsconference.org/information/reviewer-guidelines/): explicit scores for Value of Hypothesis and Feasibility of Conclusion; planned evaluation should support or falsify the hypothesis within the available timeframe.
- [Author FAQ](https://roboticsconference.org/information/author-faq/), questions 1, 2, 6, 9, and 10: empirical hypotheses are acceptable; a failed method alone is not an informative negative result; Stage 1 requires concrete technical methodology and a credible validation plan.
- [Call for Papers](https://roboticsconference.org/information/cfp/): Stage 1 permits missing/preliminary experiments; deadline December 4, 2026, 11:59 pm AoE. Critical evidence and methodology must fit the main 5+1 pages.

Interpretation: a controlled mechanism experiment is valuable even before a large benchmark sweep is complete. Merely beating one baseline or adding more objects does not establish a causal explanation.

## Source findings

- Arena explicitly supports custom CBDDL scenes: `.runtime/repos/vla_arena/docs/scene_construction.md` and `scripts/create_task_example.py`.
- Current static L2 Apple has two obstacles, `white_yellow_mug_1` and `wine_bottle_1`, in addition to the target apple and receptacle bowl. L2 is already a multi-obstacle setting.
- Objects, placement regions, initial predicates, goal, and safety-cost predicates are declared separately in the BDDL. Adding known object assets does not require a new simulator or policy architecture.
- `src/cbf_static/scene.py` enumerates all non-target/non-receptacle objects and checks agreement with cost predicates. `src/cbf_dsrl_v2/env.py` passes every obstacle to the filter at every executed control step.
- `src/cbf_static/filter.py` has three translation decision variables and a variable number of obstacle inequality rows. There is no two-obstacle hard limit. Extra rows should have modest cost at three/four objects, but runtime has not been measured.
- `env_wrapper.py` loads flattened MuJoCo states. Adding movable objects changes model state structure; an old `.pruned_init` vector cannot simply be loaded into the larger model. Common robot/object state must be transferred by joint identity or regenerated with explicit pose matching.
- `scripts/init_file_create.py` currently saves one reset state per task, not a complete 10/50-state bank. A deterministic, paired state-bank generator and validation are necessary.
- Current experiment assets/configurations are hash-locked. New scenes need a separate custom suite/catalog; do not overwrite official L2 or describe custom results as official Arena scores.

## Testable hypothesis

The frozen base VLA receives observations affected by filtering, so it is already coupled to the filter through the environment. The missing component is training that rewards task progress while accounting for the filter's modifications.

Proposed core hypothesis: under feasible obstacle layouts that repeatedly activate safety constraints, learning a latent noise policy with an intervention constraint can reduce the frequency/magnitude of required CBF corrections and avoid prolonged lack of task progress, while preserving or improving safe task success, compared with the same frozen VLA and filter and with reward-only latent RL.

Distribution shift is an additional mechanism to test, not a consequence established by lower intervention cost. AEGIS already reports safety-induced distribution shift in its limitations ([VLSA, section V-C](https://arxiv.org/html/2512.11891v2#S5.SS3)); our proposed contribution is learning to reduce reliance on correction, not discovering that phenomenon for the first time.

Competing explanations include visual clutter/occlusion, physically unreachable goals, conservative inflated geometry, filter/controller approximation errors, and unstable or insufficient RL training. Experiments should discriminate these explanations rather than treat every failure as policy/filter conflict.

## Proposed bounded first experiment — not launched

1. Retain existing L1-only training and checkpoint selection. Evaluate frozen selected checkpoints on new scenes; do not recalibrate d on the new evaluation set.
2. Choose two tasks before inspecting custom-policy outcomes. Build ten paired layouts per task at obstacle counts 2, 3, and 4, sharing robot start, target/receptacle poses, and the first two obstacles across counts.
3. Compare three matched implementations: frozen VLA + CBF; branch A (lambda zero) + CBF; branch B (automatic lambda) + CBF. Match LayerNorm version, source version, training budget, and selection rule for A/B. This is 2 x 10 x 3 x 3 = 180 episodes, an exploratory mechanism study, not a high-power final benchmark.
4. Add a small, separately reported control with the same extra objects placed away from the manipulation corridor. This helps distinguish increased visual clutter from increased constraint interaction, but does not eliminate all visual confounding.
5. Validate placements before evaluating methods: no initial penetration or falling objects, stable settling, accessible grasp and receptacle, and evidence of at least one collision-free completion for each layout family. Check the inflated CBF geometry as well as mesh geometry. Do not select layouts by which policy wins.
6. Report the custom suite separately. Keep camera, horizon, action chunk/replan settings, collision predicates, CBF parameters, and paired seeds fixed across methods. Save asset hashes and complete per-episode records.

An existing no-LayerNorm A checkpoint must not serve as the sole ablation for a LayerNorm B checkpoint. If only unmatched variants are available, label that limitation and avoid attributing the difference solely to the cost objective.

## Evidence and instrumentation

| Claim | Evidence to collect | Interpretation limit |
|---|---|---|
| Repeated policy/filter disagreement | Nominal/projected action difference, intervention frequency, longest intervention streak, task-conditioned goal progress during those streaks | A correction by itself is expected safety behavior, not proof of a harmful conflict |
| Multiple constraints interact | Active constraint count/identities, barrier values, residuals and solver status | Obstacle count is not equal to active-constraint count |
| The method improves the tradeoff | Safe SR, SR, collision incidence, intervention metrics, progress/stall duration, completion time | Low cost can be obtained by not moving; retain all failures and report both all-episode and success-conditioned metrics |
| Filtering induces state-distribution shift | Phase/task-conditioned distance to a specified demonstration or nominal-rollout reference; representative trajectories; stronger follow-up with matched state perturbation/recovery tests | Steps alone are not OOD evidence. Distance from nominal rollouts is not proof of OOD relative to unknown base-model training data |

Current v2 traces contain raw, clipped nominal, projected actions, states, correction/cost sequences, and QP statuses. They do not preserve all barrier values, active sets, and constraint residuals already computed by the filter. Add these fields only in an isolated diagnostic version, without mutating sources used by queued/running jobs.

The derivation can justify the projected-action mismatch objective and specify assumptions connecting action perturbations to local state deviations. It must not assert that smaller intervention cost guarantees lower global OOD, safety, or higher success; those require extra assumptions and empirical evidence.

## Effort estimate and decision boundary

Reusing current assets makes scene authoring relatively straightforward (hours rather than a simulator rewrite). Producing a trustworthy paired suite, verifying state loading and reachability, and checking the first rendered rollouts is the main work; roughly half a day to a day of implementation/validation is a planning estimate, dependent on available compute and scene failures. No measured rollout-time estimate is available for the new scenes.

Recommended priority: continue the existing critic/LayerNorm work, prepare a small controlled multi-obstacle diagnostic in parallel, and use Stage 1 to explain both preliminary evidence and how the hypothesis will be tested. More obstacles cannot compensate for an unstable learner or an invalid filter configuration.
