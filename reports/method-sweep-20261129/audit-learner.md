# Learner / Mode B prelaunch audit — 2026-11-29

Scope: read-only source audit of the new `cbf_dsrl_v2` learner, environment, configuration and runner, plus the reused frozen-policy server and CBF QP. This is one lane of the broader prelaunch audit, not a new baseline-reproduction investigation. No numerical workload, simulator rollout or job was launched by this audit. References below describe the source inspected before the parent agent's concurrent sweep-runner edits.

## Verdict

**No confirmed blocker in the learner's intervention-cost, SAC or dual-update semantics.** The remaining items below are run-orchestration/reporting issues to address before interpreting the sweep. Runtime performance and actual learned-policy competence remain unverified for this new protocol.

## Confirmed

| Check | Evidence | Finding / confidence |
|---|---|---|
| Requested Mode B execution | `src/cbf_dsrl_v2/env.py:16–30,110–138` | XYZ is clipped first, existing CBF QP receives that nominal action, its projected action is executed. Rotation/gripper are preserved. Training cost is clipped-nominal versus projected XYZ. High. |
| Intervention-only cost | `env.py:119–136` | Arena cost is recorded separately and never enters the learner's cost. Per-step task reward is -1 before success and 0 on the successful step. High. |
| Decision / episode cost contract | `env.py:145–147`; `runner.py:203–207,244` | Decision cost is the mean over controls actually executed; episode cost is the decision-discounted sum. Calibration and dual update consume the same statistic, and d is half the baseline calibration mean. High. |
| SAC targets and actor | `learner.py:200–205,303–340` | Reward target uses the ensemble minimum and entropy; cost target uses maximum with no entropy. Actor minimizes `-Qr + lambda*Qc + alpha*log_prob`. Critics are frozen during actor gradient propagation. Terminal next-state values are masked. High. |
| UTD | `learner.py:303–341` | Each online update performs configured critic UTD (20), one actor update and one alpha update. High. |
| Automatic lambda cadence | `runner.py:229,244`; `learner.py:351–367` | Episodes starting before warmup ends are excluded from the dual window. Ten complete eligible episodes are required. Then one projected SGD lambda update occurs at each episode end. High. |
| Off / fixed lambda | `config.py:40–55`; `learner.py:358–361` | A sets lambda exactly zero and disables updates; C fixes the configured positive coefficient. Cost critic logging may continue, but its actor coefficient is zero for A. High. |
| Finite horizon | `env.py:91–93,141–149`; `runner.py:234` | Remaining control budget is included in the observation; timeout is an explicit terminal transition with no bootstrap, consistent with finite-horizon learning. High. |
| Noise/action temporal seam | `src/cbf_dsrl/server.py:41–45,93–95,135–136`; `env.py:108` | The policy's 32-dimensional latent is repeated into ten noise positions; frozen model returns 10 actions; only five are executed before replanning. Equal noise positions do not force equal decoded actions. High. |
| Frozen VLA and observation contract | `server.py:26–38,142–146,163–177` | Only image/proprioception/prompt inputs reach the encoder; task text is included; frozen policy is a separate inference server. No CBF obstacle positions enter actor features. High. |
| Lambda / stochastic checkpoint state | `learner.py:369–451`; `runner.py:214–221,247–259` | Saves actor/critics/targets/optimizers/alpha/lambda/window/replay and random generators. Driver RNG and episode number are saved at episode boundaries. Exact stochastic continuation requires the same device type. Existing CPU tests cover exact resumed learner behavior, not cross-GPU bit identity. High. |
| Evaluation randomness | `runner.py:105–108,147–150` | Each actor evaluation episode resets its sampling generator to the predetermined episode seed. Base Gaussian sampling also receives episode-derived JAX RNG. Seeds do not imply common latent draws between different model distributions. High. |
| Coverage / provenance checks | `runner.py:111–120,163–165` | Existing records require matching episode/config/policy identity, and aggregation checks expected coverage. The parent's revised runner must retain these checks. High. |
| Existing QP constraints | `src/cbf_static/filter.py:25–39` | Action bounds were already enforced in the original QP. Solver output clipped for numerical tolerance is rechecked against the linear barrier. Clip-first is a changed nominal objective, not proof of fixing a missing old bound constraint. High. |

## Items communicated to the parent

1. **IMPORTANT — compare sigma arms using a common metric scale.** Cost `1-exp(-delta^2/sigma^2)` and d differ in units/shape across sigma=.2/.3/.5. Native mean cost cannot rank these arms. Keep native training cost and budget for optimization diagnostics; compare SR, safe SR, Arena CC, intervention frequency and XYZ correction magnitude. For a bounded cost comparison, additionally recompute all evaluation costs at common reporting sigma=.5 from stored per-control correction magnitudes. This requires no extra rollout. Evidence: `env.py:9–13,119` and existing evaluation trace fields `runner.py:152–156`.

2. **IMPORTANT — remove repeated full baseline evaluations from each training job.** The inspected runner executes both `base_raw` and `base_cbf` (300 episodes) before every training branch (`runner.py:208–209`). The authorized sweep requests separate prioritized B/C jobs and one standalone CBF baseline. Per-job 50-episode calibration is acceptable under the user's requested end-to-end job design; repeated 300-episode pretraining baselines are unnecessary. Parent is revising orchestration.

3. **MINOR — actual fixed-budget training completes the final episode.** The inspected outer loop stops after 5,000 decisions, while the inner loop finishes the episode (`runner.py:226–244`). With horizon300/replan5, the actual amount can be up to 5,059 decisions. Log the actual count and do not label it exactly5,000; episode-boundary completion preserves valid termination/resume. It is a small measured-budget difference, not an asserted failure.

4. **IMPORTANT interpretation — one-seed sweep is exploratory.** Choosing the best sigma/lambda using these 150 evaluation episodes tunes on that evaluation set. It is valid for current development, but the selected arm's score is not an unbiased final held-out estimate. Do not change seeds to maximize score; retain all arms and later confirm on additional states/training seeds. Source protocol explicitly states single training seed and unknown base-pretraining state overlap (`runner.py:81,265`).

## Not checked / needs runtime review

- No new numerical tests or simulator results were produced in this audit lane. Existing tests were read, including v2 clipping/QP, dual modes, exact resume, and executed-vs-shadow intervention tests. The parent must run the amended suite after concurrent edits.
- No fresh train/eval video pair was inspected here. This report is the numerical/MDP lane, not the complete visual-boundary audit.
- Runtime source/config values, H200 allocation, actual seeds and stage completion must be recorded by the final submitted runner. Static source consistency does not prove those values ran.
- A finite-horizon 5k-decision run may undertrain; this is not diagnosed from code and should be assessed by the resulting curves/coverage.
- Zero-action QP fallback may not satisfy a barrier if already in an unsafe state. Existing QP exposes `fallback_satisfies_linear_cbf`; failures must remain visible, and this implementation should not be described as an unconditional whole-arm collision guarantee.
- Direct OOD reduction is not measured by low-motion or episode-length diagnostics. Keep those names as diagnostics.
