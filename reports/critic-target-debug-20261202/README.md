# Mean-TD-target plus critic-only LayerNorm diagnostic candidate

Current status,06:07 EST: repaired B and matched repaired A both completed training,
MC checks, development selection and formal150 evaluation. Formal B SR65.33%,safeSR64.67%;
A69.33%,68%; frozen pi0.5+CBF68%,65.33%. B lowers common intervention cost30.6% relative
to baseline but loses4 successful episodes; it has not established an overall win.
[Full formal comparison](formal-comparison/README.md). Both W&B journals and compact
tables are verified. Historical registrations and failures below are preserved.

## Completed repair evidence

- Training:5058 decisions,136 episodes,90/150 unique task-state combinations,
  including warmup. Final checkpoint and full replay resume agree exactly.
- Fixed-policy MC10: initial cost Q1.3422 versus observed return1.8867;
  initial MAE1.2976 and last-action MAE0.0468. No upper cost-bound violations
  in these diagnostic trajectories. Different policies produce different trajectories;
  this is not a paired policy-performance benchmark.
- Read-only full replay audit:7/5058 transitions exceed their finite cost bound,
  max excess0.878819;4/5058 estimates are below-0.001. Critic gradients are finite.
  Sparse errors remain; boundedness alone does not establish calibration.
- Development2500/5000 SR61%/79%, safeSR61%/78%. Existing rule selects5000
  (actual5058), with L0/L1 SR84%/74%. Compared with historical learned B,
  completion improves but collision count and intervention cost do not uniformly improve.
- Final moving training cost2.19110 remains above d1.208255; lambda is still
  increasing (final0.967196). This is not a converged constrained solution.
- Formal evaluation uses the already selected checkpoint, original150 test states
  and seeds, and the same clip-first CBF. It does not select parameters or checkpoints.

[Exact implemented equations and differences](implementation-note.md) ·
[MC curves and tables](online-evidence/README.md) ·
[Complete development grids](development-comparison/README.md) ·
[Final full-replay audit](final-critic-audit-detailed.json) ·
[Coverage and remaining budget gap](training-coverage.json) ·
[Formal submission receipt](formal-B/submission.json)


This is an opt-in numerical repair experiment on branch
`codex/critic-mean-target-debug`, motivated by the paired fixed-actor cost probe
[recorded here](https://github.com/mashiro222/VLA_Startup/tree/codex/critic-layernorm-debug/reports/critic-ln-debug-20261202/cost-bootstrap-long).
It changes the TD ensemble reduction for reward and cost to **mean10** and adds
hidden LayerNorm to the critics only. The actor
still optimizes reward-min10 minus lambda times cost-max10, with the existing
SAC entropy convention. No claim of exact upstream DSRL replication is made.

The default configuration remains reward-min/cost-max so legacy checkpoints
retain their original interpretation. Historical control worktrees are not edited.
The actor remains the original no-LayerNorm architecture. The critic combines
LayerNorm with mean TD targets; this is a combined repair candidate, not a
single-factor online ablation. The separately registered LayerNorm diagnostic stays unchanged.

## Prespecified protocol

- Original frozen pi0.5-Arena weights and simulator/CBF/action contract.
- Mode B, intervention-only cost, sigma=0.3, automatic lambda initially0.01.
- d=1.208255305998498, recomputed and verified from the identical original
  H200 baseline calibration traces; the cost definition and calibration grid do
  not change, so no new environment calibration is required.
- Five L1 tasks, training initial states10–39; seed7; 5000 noise decisions
  rounded up to finish the final episode; warmup1000, UTD20, batch256, replay20k.
- Original no-LN128x3 actor and critic-only hidden LayerNorm(eps1e-6), ten critics,
  action32 with the original noise mapping.
  All optimizer, discount, alpha and lambda settings retain original B values.
- Save 2500/5000 milestones and full resumable checkpoints. Every250 decisions
  record TD targets, gradients, ensemble spread and cost bounds without advancing
  training RNGs.
- After training, check cost Q and soft reward Q against10 fixed-policy sampled
  trajectories on L1 training init10, five tasks × two prespecified seeds.
  Reward Q includes future entropy only. These noisy samples are diagnostic,
  not a task-performance benchmark or exact conditional expectation.
- Evaluate both milestones only on L0/L1 development initial states40–49.
  Keep existing safeSR/SR/collision/intervention selection rule. No formal
  initial-states0–9 evaluation is part of this debug job.
- Paid `gts-jli741-paid`, inferno, nice0, one H200,6CPU,64G,3h maximum.
  A worker failure retains the allocation for explicit diagnosis/retry.

## Validation

The first regression batch passed24 tests, including known-valued Bellman
oracles, actual optimizer wiring, old checkpoint defaults, exact resume and
LayerNorm independence. The additional configuration and soft-return boundary batch passed21 tests
using the production runtime. Its first ad-hoc command omitted the existing OSQP
overlay and failed four QP tests; the failure log is preserved and the corrected
command passed without installing or changing dependencies. Job/manifest receipts are added only after
actual preparation/submission; no online result exists at registration.

## Prelaunch revision at 01:40 EST

The mean-target-only draft was never submitted for training and generated no
rollouts. Actual-config preflight caught missing explicit `layer_norm_eps` in the
legacy source config. Independently, completed no-LN reward-probe results still
showed terminal Q error43.89 and extreme outliers with mean targets. The online
candidate was therefore revised to critic-only LayerNorm plus mean TD targets,
with the actor unchanged. The old registration and failed preflight remain in
this report folder, and its local run is marked superseded before submission.
The paired fixed-replay critic-LN probe must be inspected before launching this
longer online candidate. This decision uses training-replay diagnostics only.

Historical original/LN H200 training took42.1/45.5 minutes for5000 decisions.
The candidate requests3h for startup, instrumented training,10 MC episodes,
200 development episodes and a repair margin; no150-episode formal test is run.

## Submission after paired probe inspection

Submitted **16474872** at 02:01 EST, December2, paid account `gts-jli741-paid`,
inferno, nice0, H200, maximum3h; estimated full-time cost $4.24.
The exact launch decision, source/config hashes and numerical evidence are in
[job.json](job.json). W&B destination is
[ccd8742533949029](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/ccd8742533949029);
it becomes available after the job starts and its journal synchronizes.

Completed paired fixed-replay reward probes give terminal Q MAE634.654 for
no-LN/min,43.893 for no-LN/mean,31.668 for critic-LN/min and14.223 for
critic-LN/mean. The combination also reduces the endpoint loss/gradient/spread,
but residual errors and late loss growth remain. The launch is a monitored
online diagnostic, **not a declaration that the critic is fixed**. Its fixed-policy
MC checks are intended to investigate the remaining calibration uncertainty.

## Renderer failure and recovery at 02:49 EST

The first worker passed32 in-allocation tests and checkpoint/config preflight, then aborted in native MuJoCo image readback during warmup before learning. The allocation was retained for controlled diagnosis. [Renderer checks](renderer-diagnosis.md) reproduced a node-dependent CUDA/graphics failure and passed the identical Arena+CUDA probe on another H200 node. First-attempt data are archived. Replacement job **16475899** is queued with identical scientific source/config, paid/inferno/nice0/H2003h, excluding `atl1-1-02-012-16-0`. There is no new trained-policy or development result yet.
