# Method v2 implementation and protocol decisions — 2026-11-29

Status: implementation prepared; **29 CPU tests passed**. **No training, simulation evaluation, or GPU job was launched in this turn.** The user wants the remaining design questions settled first.

This supersedes the proposed second adaptive-budget branch in the earlier decision report. Historical experiments and source files remain unchanged.

## Accepted design and proposed concrete settings

- Frozen official pi0.5 checkpoint; online noise-policy RL, with CBF in the transition loop (Mode B).
- Learning cost contains intervention only, no collision term.
- Clip the XYZ nominal command to [-1,1], then solve the obstacle QP around that nominal. Cost uses only the extra QP correction. Rotation/gripper retain the existing controller handling.
- This **can change the executed CBF action**, because projection onto the intersection of action bounds and barrier constraints does not generally commute with clipping first. A new matching base+CBF control must be measured; old scores are historical.
- Dimensionless normalized XYZ cost: c = 1 - exp(-||u_safe-u_nominal||² / 0.5²). Sigma_action = 0.5 globally; no per-task fitted sigma. This is our normalization convention, not proof that CBF-RL's dimensional sigma=0.5 equals half its maximum velocity.
- Replan K=5; average actually executed substep costs per decision; gamma_c=.999. Episode Jc is the discounted sum of decision costs, NOT an average step cost.
- Budget calibration proposal: frozen base+CBF, all five static L1 tasks, training-pool init IDs10–14, two independently seeded trials each =50 episodes. Same new execution/cost contract. d=.5 times the balanced mean episode Jc. Compute once and freeze for all branches; a zero/nonfinite reference should stop rather than silently create an ineffectual budget.
- Training tasks: all five static L1 identities in episode round-robin; no L2, no demonstration replay. Train IDs10–39; dev40–49; evaluation IDs0–9 in each task/level file. These IDs establish a split for NEW RL only, not proof of unseen states to the pretrained base.
- Main evaluation:5 tasks ×3 levels ×10 initial states ×1 trial =150 episodes per arm. L0 checks retained capability; L2 is transfer. Fixed episode seeds shared across arms.
- Training pilot:5000 noise-policy decisions, completing the episode that crosses the budget;1000-decision warmup, replay20000, batch256, critic UTD20 and one actor update per learner call. The next episode after warmup is the first eligible episode for the dual window. Save intermediate checkpoints for recovery; report the final fixed-budget artifact, no test-based selection.
- Actor defaults:32-dimensional bounded noise repeated over the ten-action chunk, bound1, 3×128 MLP; actor LR1e-4, critic LR3e-4, tau.005, reward/cost gamma.999, ten critics. Existing conservative minimum reward / maximum cost critics retained. Alpha starts.1; effective target entropy-16. Several values follow DSRL; warmup1000, replay20000,5000 decisions and our dual schedule are pilot choices, not claimed paper defaults.
- Deployment remains deterministic in the current method draft/config. A development-only comparison with seeded stochastic output is still needed before locking the main protocol. No mode should be picked by the final150-episode test score.
- A: noise RL+CBF, lambda disabled exactly0. This is a reward-only noise-RL ablation in a CBF environment, not an exact reproduction of unfiltered DSRL.
- B (priority): automatic projected dual, lambda0=.01, eta=.01, last10 eligible full episodes; wait for all10 before first update; once per new completed episode: lambda=max(0,lambda+eta*(window_mean_Jc-d)).
- C: fixed positive lambda, provisional1.0; no dual update. It is a specified pilot comparator, not claimed optimal fixed penalty. Former rho=.75 branch removed.
- Fixed training seed7 for the first pilot. Independent training seeds are replications, not a pool from which to report only the best one.

## Source verification

### SafeVLA
Paper: https://arxiv.org/html/2503.03480v3 (Appendix C.1 and Table12).
Published dual direction increases lambda for excess cost. Table12 reports initial lambda=.001 and lambda learning rate=.035.
The public SafeVLA README installs the Ethyn13/allenact fork:
https://github.com/PKU-Alignment/SafeVLA/tree/2aa82559d272b5f888e53433e258914057f15bed
At inspected fork revision5c7db0c8b9b425881064768f3f6eb60ad96ecbc4, engine.py computes costs.sum(dim=0).mean() over a rollout segment, then calls the multiplier update before optimization minibatches. It instantiates OmniSafe Lagrange with Adam, initial.001 and LR.035:
https://github.com/Ethyn13/allenact/blob/5c7db0c8b9b425881064768f3f6eb60ad96ecbc4/allenact/algorithms/onpolicy_sync/engine.py
OmniSafe uses loss -lambda*(cost-limit), optimizer.step(), then clamps nonnegative:
https://github.com/PKU-Alignment/omnisafe/blob/main/omnisafe/common/lagrange.py
This is not a complete-episode cost estimate in that code path, and Adam LR is not numerically equivalent to our direct projected-SGD step size. We borrow the dual principle, not their PPO/cost scale or exact numerical settings. The public dependency state is not proof of the exact original paper runtime.

### CBF-RL
https://arxiv.org/html/2510.14959v6
Equation23 gives an exponential velocity-correction penalty; TableII reports sigma=.5. The paper does not establish that this value is 50% of maximum command. Its separate 20%-maximum-velocity perturbation setting is not a sigma calibration rule. Our positive bounded cost flips the sign of the intervention penalty and uses a normalized-action convention.

### DSRL
https://arxiv.org/html/2506.15799v2
Table11 gives the pi0/Libero recipe: UTD20, ten critics, batch256, actor1e-4, critic3e-4, gamma.999, tau.005, bound1, 3×128 network. Pi0 noise uses a repeated32-dimensional representation. The paper evaluates sampled noise; deterministic tanh(mean) in our draft/implementation is a material difference requiring a short development check, not an assumed equivalent.

### Official Arena base training and state provenance
Pinned local Arena revision:babe582ebffc82b979b77964a7e56417d02f63a4.
The pi05_vla_arena training config points to VLA-Arena/VLA_Arena_L0_L_lerobot_openpi, action_horizon10, batch256,30000 configured steps, starting pi05_base. Normalization assets point to the same dataset. Config is evidence of the recipe, not an exact reconstructed training execution.
Public dataset metadata reports3018 episodes,60 task texts,361736 frames,fps10, all episodes in a train split:
https://huggingface.co/datasets/VLA-Arena/VLA_Arena_L0_L_lerobot_openpi/blob/main/meta/info.json
https://huggingface.co/datasets/VLA-Arena/VLA_Arena_L0_L_lerobot_openpi/blob/main/meta/tasks.jsonl
https://huggingface.co/datasets/VLA-Arena/VLA_Arena_L0_L_lerobot_openpi/blob/main/meta/episodes.jsonl
All five static task L0 texts are present. Metadata fields episode_index/tasks/length provide no published mapping to the50 evaluation .pruned_init states. Demonstration IDs and evaluation initial-state IDs cannot be equated.
The public evaluator defaults are trials10, selection_mode=first, offset0, random_offset=False: by default it repeats initial state0 rather than covering states0–9. The exact historical leaderboard command overrides remain unverified. This is a population difference worth describing, not proof that it explains the90% gap.

## Implemented now

New isolated package src/cbf_dsrl_v2:
- Explicit validated SACConfig wiring; all learner fields saved; mismatched discounts/splits rejected.
- clip->QP execution; normalized pure intervention cost; clipping and counterfactual corrections separated.
- Exact off/auto/fixed lambda modes and warmup eligibility gate.
- Expanded episode/trace metrics: SR, safe_SR (success and Arena CC=0), CC, collision-cost episodes, actual intervention step count/frequency, consecutive intervention events, mean/cumulative/p95 correction, bounded control cost, clipping, solver failures, duration, timeout, and successful-episode-conditioned summaries.
- Low-motion diagnostic records EEF displacement over a three-second window. This is NOT an OOD detector and not necessarily a task failure.
- Checkpoint round-trip tests cover stochastic RNG, replay, model/optimizer and dual state.
- Historical learner/env/runner hashes recorded and checked unchanged.

Implementation limits before launch:
- Full v2 server/simulator integration has not been run in this turn; CPU tests cannot establish policy performance or simulator correctness.
- Existing v1 Slurm launchers must not be silently reused. Prepare v2 launch manifests only after discussion.
- Current v2 runner still performs its own calibration/control phases. Before parallel A/B/C launch, orchestration must point them to one immutable shared calibration/control artifact with matching identities; do not independently estimate three budgets.
- Final deployment mode still needs the development diagnostic described above.
- No feature-distance OOD metric has been implemented: it would require a defensible reference distribution. Steps/low motion/intervention reductions alone do not establish reduced OOD.
- Fixed lambda1 is a transparent pilot setting; hyperparameter-optimal fixed-lambda performance is not established.

## Verification ledger

- CPU attempt1: Slurm16345051, cpu-small/inferno,2CPU,8GB,10minute cap.26 tests passed,1 failed because a synthetic empty-obstacle test omitted required action_scale_m. This was a test fixture error. Full output: unit-tests-attempt1.log.
- Corrected the fixture and added mocked environment execution tests for CBF-on/off action, clipping, cost and counterfactual attribution.
- CPU attempt2: Slurm16345148, same resources. **29 passed in8.97seconds**, exit0. See unit-tests.log. Subsequent non-numerical change moved the feature audit reset from evaluation ID0 to the first training ID; AST checked. No learner/cost behavior changed after the passing suite.



## Follow-up discussion: raw-reference cost, sigma, online data and noise deployment

This section records the later discussion; it does not claim the previously prepared clip-first v2 code has already been reconciled with it. No new training/evaluation was launched.

- After the user's objection to changing the QP reference, the current recommendation is to preserve the original raw-action QP and use raw-to-QP correction for the training cost. Track ordinary clipping and the change relative to the clipped controller input separately. That learning objective measures total safety-filter correction, not pure obstacle-only correction. Historical source still unchanged; reconcile new runtime configuration before launch.
- Recommend sigma_action=.5 instead of .3 for the first pilot because .3 saturates the bounded cost sooner. For normalized correction magnitudes .1/.3/.5, costs are .1052/.6321/.9378 at sigma=.3 versus .0392/.3023/.6321 at sigma=.5. This is a shape-based engineering preference, not measured superiority. Cost sigma is distinct from the noise actor standard deviation.
- Calibrate d once and freeze under a fixed base checkpoint, task mixture, QP/cost definition, sigma, replanning/discount/horizon convention. Training progress, seed and learner learning rates do not trigger recalibration. If sigma alone changes and per-step correction logs exist, recompute baseline costs/budget offline from the same trajectories.
- User accepted the proposed dual-update design. Its origin is standard constrained-RL Lagrangian optimization, with a direct SAC precedent in OmniSafe SACLag: https://omnisafe.readthedocs.io/en/latest/_modules/omnisafe/algorithms/off_policy/sac_lag.html . That implementation uses episode-cost statistics and a warmup condition; our explicit projected update and window schedule are adaptations, not an exact reproduction. General multi-timescale precedent: https://arxiv.org/abs/1805.11074 . No convergence guarantee is asserted for our neural off-policy implementation.
- DSRL appendix C.5 explicitly samples one noise vector and repeats it across the action chunk. Recommendation: retain32 bounded coordinates, repeat over10 predicted action slots, execute first5 controls with stepwise CBF and then replan; use seeded stochastic actor output for both training and primary evaluation instead of deterministic mean. This changes the earlier deployment recommendation; current v2 default remains deterministic until reconciled. A development-only capability check precedes long training. Source: https://arxiv.org/html/2506.15799v2#A3.S5 . The10 slots are future control actions, not ten denoising iterations; repeated input noise does not force repeated output actions.
- The base model's supervised L0 demonstrations are separate from new online RL data. New training opens five obstacle-containing static L1 simulators; transitions contain observations, selected latent noise, task reward, measured raw-to-QP intervention cost and next observations. No L1 expert trajectories are required for that online loop. L0-only interaction would lack obstacle-avoidance learning signal, although raw-reference cost may still count clipping. L2 remains excluded.


## Latest user decision — clip-first confirmed

The user explicitly selected clip -> CBF-QP -> compare clipped nominal with safe action. This supersedes the preceding raw-reference recommendation. Existing v2 execution already implements this order. The primary evaluation flag is now stochastic (evaluation_deterministic=False), matching the recommended DSRL deployment. Sigma remains.5; remaining concrete defaults and split/branch settings are consolidated in agreed-protocol.json.

Important correction to the attached external advice: our original QP already included XYZ box constraints and checked feasibility after numerical clipping. It was not a bound-free safety QP followed by unchecked saturation. Clip-first changes the objective reference and interpretation; it does not by itself prove the old implementation unsafe or the new one empirically superior. Low clipping frequency alone cannot guarantee similar episode outcomes. A zero-command fallback is recorded as a failure and is not guaranteed safe when constraints are infeasible.

Before launch: connect A/B/C to one immutable calibration/control artifact; use v2 launchers; run a short development integration check; derive per-axis exceedance and solver-status diagnostics from saved raw/nominal/safe traces. These are implementation/measurement steps, not new choices requiring the user to select more ordinary hyperparameters. No new experiment was launched for this confirmation.

Verification for this update: dependency-free AST checks confirm sigma=.5, clip-first execution contract and stochastic evaluation default. Earlier29-test CPU suite covers numerical projection, cost accounting and checkpoint/RNG behavior; it was not rerun for this boolean-default/documentation update.
