# Matched repaired A: lambda-zero control

Training, ten diagnostic Monte Carlo trajectories, and two development grids
completed on H200 in job16477376 (1h18m24s). W&B training run
[ad498892a40494e2](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/ad498892a40494e2)
finished and mirrored its terminal event. Formal150 evaluation16480209 completed33m47s, execution audit passed150/150.
Formal SR69.33%,safeSR68%; L0/L1/L2 SR84/80/44%. Frozen pi0.5+CBF is68%/65.33%;
the difference is only2 successes and4 safe successes on this single-seed test.
[Full paired comparison](../critic-target-debug-20261202/formal-comparison/README.md).

This is the matched control for repaired B: both use the same frozen pi0.5,
original no-LayerNorm128×3 actor, critic-only LayerNorm, mean10 reward/cost TD
targets, five L1 training tasks with initial states10–39, seed7, warmup1000,
UTD20, batch256, and5000 noise-decision budget. A disables all dual updates and
sets lambda exactly0; B starts lambda0.01 and updates it automatically. The
[prelaunch pair check](prelaunch-pair-check.json) records the complete configuration
diff. A still executes the shared clip-first CBF. It is reward-only noise RL
inside the filtered environment, not a frozen-policy baseline.

Training ended after5022 decisions and140 episodes, with80460 critic updates
and4023 actor updates. Milestones2500 and5000 were both tested on the prescribed
L0/L1 development states40–49, five tasks, one repeat (100 episodes each).

| Development milestone | SR | Safe SR | Mean Arena collision cost (CC) | Common-sigma0.5 intervention cost |
|---|---:|---:|---:|---:|
|2500|69%|67%|4.28|0.583596|
|5000, selected|85%|85%|6.25|0.722709|

The selected5000 checkpoint has actual5022 decisions and SHA256
`d8699794b3c515459f387869739ff8cbdd53cad1e7398a2875fda7776205d7d8`.
The existing safeSR/SR/collision/intervention rule selected it before formal testing.
The higher collision count can coexist with high safe success: failed episodes
may accumulate repeated contacts. These are episode-averaged Arena violation costs, including terminal penalties,
not distinct collision-event counts or a collision-episode percentage. Full receipts are in [final-development](final-development).

Read-only final replay audit finds3/5022 cost-Q estimates above their finite-horizon
bound (maximum excess0.594672), none below-0.001, finite reward/cost critic gradient
norms27.7574/0.0772153, and exactlyzero weighted cost actor gradient. Ten fixed-policy
training-state diagnostic trajectories give initial Q1.5840 versus observed
cost return1.0300, initial MAE0.56877 and final-action MAE0.02633. These are sampled
calibration diagnostics, not exact expectations or benchmark success estimates.
Checkpoints were hash-verified unchanged by the audit. See
[final critic audit](final-critic-audit.json) and [online evidence](online-evidence).

Matched repaired B development SR/safeSR is79/78%, cost0.619358, versus A85/85%
and0.722709. This suggests a performance/intervention tradeoff worth measuring
on the fixed formal test; it does not establish that either method beats pi0.5+CBF,
or that B provides a statistically established improvement. One training seed
and a short5000-decision budget remain limitations.

[Formal submission receipt](formal/submission.json) ·
[Formal W&B run](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/a36e22b251e0822d) ·
[All complete development grids](../critic-target-debug-20261202/development-comparison/README.md)
