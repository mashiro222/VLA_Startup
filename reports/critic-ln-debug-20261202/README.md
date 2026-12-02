# Critic diagnosis — December 2, 2026

Completed at04:52 EST: H200 job16475900 finished successfully in1h45m23s,
and W&B received the terminal event. Both development grids are complete;
selected5000(actual5010) gives L0/L1 SR62/60%, overall61%, safeSR61%.
The repeated control matches the historical same-seed run on all133 training
episodes and200 development episodes for the registered scalar outcome/cost
fields (absolute tolerance1e-8). This is evidence that the added instrumentation
did not perturb those recorded outcomes, not independent-seed robustness or
pixel/tensor identity. [Full check](full-control-reproducibility.json).

The on-policy10-trajectory LayerNorm-control audit still has initial cost Q21.28
versus realized3.44, with27.59% of sampled decision estimates above their finite
cost bound. LayerNorm alone does not resolve the defect. The separately
registered mean-target/critic-only-LN repair and matched A control are documented
[on their own branch](https://github.com/mashiro222/VLA_Startup/tree/codex/critic-mean-target-debug/reports/critic-target-debug-20261202).


This is a numerical debugging record, not a new success-rate benchmark. Existing
formal evaluation results and selected checkpoints are unchanged.

## Completed CPU inspection

Job **16471486** completed on `cpu-small`, paid account, in 5m01s. The loader
verified that each full resume checkpoint has exactly the same networks and
training state as its selected inference checkpoint. No optimizer step was taken.

| Measurement | Original B, sigma 0.3 | Actor + critic LayerNorm B |
|---|---:|---:|
| Replay transitions | 5012 | 5010 |
| Training episodes | 130 | 133 |
| Cost-Q median on replay actions | 3907.685 | 15.855 |
| Cost-Q maximum on replay actions | 4892.558 | 46.218 |
| Fraction above remaining-horizon bound | 99.980% | 18.583% |
| Historical behavior cost-return maximum | 17.298 | 36.442 |
| Ensemble max-minus-min, median | 179.743 | 1.394 |
| Mean cost TD target in audit batch | 3556.042 | 15.720 |
| Terminal target error, maximum | 0 | 0 |
| Reward actor-gradient norm | 509.257 | 186.629 |
| Lambda-weighted cost actor-gradient norm | 0 | 9.585 |
| Final lambda | 0 | 0.7604 |

Every stored decision cost is in `[0,1]`. With 60 remaining decisions and
`gamma_c=0.999`, the maximum possible initial cost return is about 58.264, and the
bound decreases as the horizon is consumed. The original cost-Q is invalid even
under the looser infinite-horizon upper bound of 1000. LayerNorm substantially
reduces this numerical failure, but does not make all values accurate.

Terminal next observations are zero and both reward and cost Bellman targets
equal the immediate term exactly on terminal rows. This check does not support a
terminal-mask implementation failure. Historical behavior returns come from a
changing policy, so their difference from current Q is **not** an unbiased
current-policy estimation error. The policy-independent bound is stronger
evidence. The state-bound calculation uses float32 features; tiny boundary
differences alone should not be interpreted as meaningful violations.

Artifacts: [original JSON](cpu-audit/original.json),
[LayerNorm JSON](cpu-audit/layernorm.json), matching NPZ arrays in the same folder,
and [full log](cpu-audit-16471486.log). Metrics are appended to the local journal
for W&B run `42ffdd12207d3993`; its sidecar will synchronize them.

## Training trajectory evidence

[Training trajectory audit](training-trajectory-audit.json) records raw-file
hashes and episode-end metrics in 1000-decision bins. The no-cost A arm, with
lambda held exactly at zero, also develops a large cost-Q (final 4127.224).
Original B ends at 3710.5 and the LayerNorm run at 17.457 in the episode-end log.
These are sampled actor-Q metrics and therefore differ from replay medians above.
The A result means neither the budget nor automatic lambda updates are necessary
for this instability. It does not identify the sole cause.

## Target reduction investigation

The locally pinned official DSRL-pi0 reference is
`nakamotoo/dsrl_pi0@7f48937d4553e95244cd81c79236a3256df80597`.
Its simulation launcher uses a 128x3 MLP and ten critics with `critic_reduction='mean'`:
[source](https://github.com/nakamotoo/dsrl_pi0/blob/7f48937d4553e95244cd81c79236a3256df80597/examples/launch_train_sim.py).
Its critic update also defaults to no entropy backup, and the learner does not
override that argument. Our implementation instead uses reward-min10,
cost-max10, and an entropy term in reward backup. These are algorithmic
differences, not identical replication of the upstream simulation recipe.

A registered read-only CPU probe measures extreme-versus-mean target shifts on
the **same sampled next actions**, terminal Q residuals, entropy contributions,
and input feature scales. It does not alter production code or train a replacement
policy. A fixed-checkpoint decomposition cannot establish whether using means
would prevent divergence during training.

The probe completed as **16471951**, in 4m14s. On exactly the same sampled next
actions, replacing the cost ensemble mean with its maximum increases the current
original target by **216.038 on average**, compared with an average immediate cost
of **0.03859**. The analogous LayerNorm quantities are **1.7423** and **0.05469**.
For reward targets, min10 lowers the original target by **127.174** relative to
mean10; its entropy-backup contribution averages **-4.411**. All ten cost heads
sometimes supply the maximum; this is not one single head always dominating.
Feature-vector RMS is about one in both runs. These frozen-checkpoint measurements
make extreme-reduction feedback a specific suspect, but do not establish which
change prevents instability in training. Raw results and exact provenance are in
[bootstrap-terms](bootstrap-terms/).

The [termination audit](termination-audit.json) checks all saved training episode
records for A, B and LayerNorm. Every failed episode reaches the 300-control-step
horizon; there are no early failure terminations. Reward equals `-steps + success`
for every episode, and no episode records a QP solver failure. The observed runs
therefore do not show an early-failure reward exploit.

At 00:39 EST, the debug supervisor's W&B sidecar was given explicit, previously
verified destination arguments. The original pending launcher manifest was
archived and its script hash updated; numerical code and scientific config did
not change. The running no-CBF evaluation's model and simulation were left intact
while its offline tracking process was replaced by an online mirror of the same
canonical journal. Online status was verified for run `2560b3b36ceceee2`.

## Fixed-actor causal cost-target probe — complete

Short job **16472535** ran 10,000 updates per arm. Its max-target arm reached
mean Q=2.713 versus 0.390 for mean-target; this short run alone did not reproduce
the original catastrophic failure. The registered extension **16473144** then ran
**80,260 updates per arm**, matching the original training's critic update count,
and completed in **18m56s**. The first 10,000 max-arm updates exactly reproduced
the short diagnostic's recorded numerical metrics.

Only the TD target reducer changed. Both arms used the same fresh no-LayerNorm
critic initialization, the original frozen final B actor, the same 5012 L1
training-replay transitions, paired minibatches and actor noise draws, Adam and
Polyak settings. No actor, reward critic or lambda updates occurred. Initialization,
first/last draw hashes, final sampling RNGs and unchanged actor weights passed
checks. The second arm verifies the pair; the first arm's `paired_rng_end_verified`
field is false because it is the reference, not because pairing failed.

| Endpoint after 80,260 critic updates | Maximum TD target | Mean TD target |
|---|---:|---:|
| Mean of max-head Q on fixed diagnostic replay batch | 2656.697 | 0.337 |
| Maximum max-head Q in that batch | 4253.550 | 3.177 |
| Fraction above state-specific cost bound (+0.05 tolerance) | 100% | 0% |
| Last minibatch TD loss | 8395.854 | 0.000947 |
| Last gradient norm | 197044.422 | 0.0533 |
| Mean ensemble spread | 198.941 | 0.0629 |

This isolates extreme-head target selection as sufficient to reproduce numerical
failure **under this replay, network, optimizer and update regime**. It does not
prove that maximum reduction always fails, that mean Q is unbiased, or that a
replacement online policy succeeds more often. The fixed replay is off-policy.
No original policy, baseline or formal-test result was changed.

- [Registered short diagnostic and data](cost-bootstrap-probe/)
- [Registered matched-budget diagnostic and data](cost-bootstrap-long/)
- [W&B matched-budget run](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/cda9719b3c55e215)
- [Actual online training Q/lambda curves](training-critic-lambda.png), [PDF](training-critic-lambda.pdf), [provenance](training-critic-lambda-provenance.json)

## Fixed-actor reward-target probe — complete

Job **16473793** completed 80,260 updates per arm with the original no-LayerNorm
actor frozen, the same replay, paired initialization/minibatches/noise draws,
and fixed alpha=0.1186461225. The entropy backup remains enabled in both arms.
Production Bellman-target equivalence, terminal masks, unchanged actor/alpha,
and end-of-run RNG pairing passed. These results are off-policy critic fitting,
not online policy performance.

| Endpoint | Minimum TD target | Mean TD target |
|---|---:|---:|
| Mean of min-head reward Q | -15295.329 | -825.048 |
| Minimum min-head Q in fixed audit batch | -29813.826 | -17996.201 |
| Last minibatch TD loss | 538775.938 | 8345.448 |
| All-head terminal Q mean absolute error | 634.654 | 43.893 |
| Mean ensemble spread | 1198.089 | 146.563 |
| Last gradient norm | 10339759 | 324222.875 |

Mean reduction markedly reduces the observed failure but is **not a sufficient
repair**: terminal predictions still miss their known immediate-reward targets
and large outliers remain. Reward Q includes future entropy, so a raw environment
return bound of -300 is not a valid bound on this soft Q.

Raw trajectories and pairing receipts: [reward-bootstrap-long](reward-bootstrap-long/).
[W&B run](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/a73654c4b859eded).

### Precise upstream LayerNorm comparison

In the pinned DSRL source, the critic MLP explicitly enables hidden LayerNorm,
with Dense → LayerNorm → ReLU ordering. The actor hidden MLP leaves that flag
at its default false. Both image pathways can still use a **separate input
bottleneck** with Dense → LayerNorm → tanh; the simulation launcher enables it.
Thus saying “DSRL has no actor LayerNorm anywhere” would be incorrect. Our
frozen-feature implementation has a different encoder/input pathway, and the
previous actor-plus-critic hidden-LayerNorm run was an additional architecture
change, not an exact reproduction of upstream.

Primary code: [critic](https://github.com/nakamotoo/dsrl_pi0/blob/7f48937d4553e95244cd81c79236a3256df80597/jaxrl2/networks/values/state_action_value.py),
[MLP](https://github.com/nakamotoo/dsrl_pi0/blob/7f48937d4553e95244cd81c79236a3256df80597/jaxrl2/networks/mlp.py),
[actor](https://github.com/nakamotoo/dsrl_pi0/blob/7f48937d4553e95244cd81c79236a3256df80597/jaxrl2/networks/learned_std_normal_policy.py),
[input bottleneck](https://github.com/nakamotoo/dsrl_pi0/blob/7f48937d4553e95244cd81c79236a3256df80597/jaxrl2/networks/encoders/networks.py).

## Paired critic-only LayerNorm reward probe — complete

Job **16474320** completed the same 80,260 updates per arm. Initial linear
weights and first/last replay/action draws match the no-LayerNorm probe, and
the two new arms also pass final RNG pairing. The actor and alpha are unchanged.

| Endpoint | LN + minimum TD target | LN + mean TD target |
|---|---:|---:|
| Mean of min-head reward Q | -2771.681 | -321.877 |
| Minimum min-head Q in fixed audit batch | -4689.187 | -1935.890 |
| Last minibatch TD loss | 8221.807 | 1108.922 |
| All-head terminal Q mean absolute error | 31.668 | 14.223 |
| Mean ensemble spread | 170.822 | 48.361 |
| Last gradient norm | 125592.813 | 15138.236 |

The combination improves these endpoint measures over either isolated change,
but **does not establish convergence**: terminal residuals remain, and mean-arm
loss increases late in the probe. It warrants a monitored online diagnostic,
not a claim of solved critic calibration or improved task success. The fixed
actor is the original learned actor on its historical off-policy replay.

Raw trajectories and pairing receipts: [reward-ln-bootstrap-long](reward-ln-bootstrap-long/).
[W&B run](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/5960803daa39134c).
The probe finished successfully in20m34s and the W&B mirror received its terminal
event. [Comparison figure](reward-bootstrap-comparison.png),
[PDF](reward-bootstrap-comparison.pdf), [endpoint CSV](reward-bootstrap-endpoints.csv),
and [source hashes](reward-bootstrap-comparison-provenance.json) were exported
by CPU job16474882 (33s) and visually checked.

## Work in progress

- **16471464:** dedicated debug allocation remains queued. At02:05 EST its
  pending time limit was reduced from8h to3h for backfill eligibility, retaining
  job age, paid account, inferno,nice0 and scientific settings. Measured stage
  runtimes support this limit with a repair margin; the agent's overnight work
  window remains8h. It retains the remaining allocation on worker failure.
  [Scheduling amendment](pending-timelimit-amendment.json). Registered stages include
  replay stress tests, fixed-policy Monte Carlo checks and an online instrumented
  LayerNorm pilot evaluated only on development states.
- **16471291:** learned no-CBF formal ablation completed, all150 episodes audited;
  [main-worktree result](https://github.com/mashiro222/VLA_Startup/tree/main/reports/overnight-20261202/learned-no-cbf-comparison).

An isolated worktree/branch `codex/critic-mean-target-debug` submitted **16474872**
at 02:01 EST: an opt-in **critic-only LayerNorm + mean reward/cost TD-target** online
candidate, paid H200 for at most three hours (estimated full-time cost $4.24).
The actor, budget, cost definition, seed and training/development
splits retain original B settings; the actor objective still uses min reward Q
and max cost Q. The completed fixed-replay LayerNorm probe was inspected before
submission, including its remaining errors. Old min/max defaults and checkpoints remain unchanged.
Numerical improvement is not a performance claim. See append-only experiment log
for later updates and the [candidate registration](https://github.com/mashiro222/VLA_Startup/tree/codex/critic-mean-target-debug/reports/critic-target-debug-20261202).

### 02:15 EST execution update

Both H200 jobs are now running on separate allocated GPUs of
`atl1-1-02-012-16-0`. Job16471464 started02:10:31 and its24 regression tests
passed; job16474872 started02:11:48 and its32 tests passed. The original saved
checkpoint/replay identity preflight passed again. Model service startup follows.
The earlier queued state above is historical.

The [additional upstream source audit](upstream-dsrl-comparison.md) verifies that
DSRL's supplied UTD20 recipe updates actor/critic/temperature together, whereas
our pilot uses20 critic steps and1 actor/temperature step. Original B's actual
counts are80260 critic and4013 actor updates. The32D noise-repeat design is
shared with the reference; reward/discount/timeout/input-path settings differ.
These observations are recorded for subsequent controlled diagnosis; no running
configuration was silently changed.

## Native rendering failure and preserved allocation

Job16471464 passed24 tests, matched-checkpoint audit and all three short6000-critic-update replay stress arms. It then aborted in native MuJoCo image readback on the first old-policy MC rollout, before online training. The H200 allocation was retained for active diagnosis. Identical Arena+CUDA rendering failed repeatedly on node `atl1-1-02-012-16-0` but completed1000 zero-action steps on a different H200 node (control16475592). CUDA-free Arena rendering also completed on the original node. This supports a node exclusion, not a conclusive hardware-fault diagnosis. [Full renderer diagnosis](https://github.com/mashiro222/VLA_Startup/blob/codex/critic-mean-target-debug/reports/critic-target-debug-20261202/renderer-diagnosis.md).

The failed allocation was deliberately released after archiving its evidence in `node16-failure-16471464/`. Replacement **16475900** was submitted02:49 EST, paid/inferno/nice0/H2003h, with that node excluded. Scientific settings/source remain unchanged. The original eight-hour request had already been reduced to3h while pending, as documented above.

## Independent check of automatic lambda updates

[Dual history audit](dual-history/README.md) independently reconstructed every saved update in A, all three B sigmas and LN-B. Eligibility, moving means, nonnegative projection and pre/post-update values match. B-s030 first updates at1559 decisions, peaks0.190 at2448 and finishes0 because its last10-episode realized cost0.626 is below d1.208. This is separate from the invalid cost critic. Calibration task means range0.138–5.631; the global budget constrains their aggregate, not each task separately. No d or lambda setting was changed.
