# Isolated mean-TD-target diagnostic candidate

This is an opt-in numerical repair experiment on branch
`codex/critic-mean-target-debug`, motivated by the paired fixed-actor cost probe
[recorded here](https://github.com/mashiro222/VLA_Startup/tree/codex/critic-layernorm-debug/reports/critic-ln-debug-20261202/cost-bootstrap-long).
It changes the TD ensemble reduction for reward and cost to **mean10**. The actor
still optimizes reward-min10 minus lambda times cost-max10, with the existing
SAC entropy convention. No claim of exact upstream DSRL replication is made.

The default configuration remains reward-min/cost-max so legacy checkpoints
retain their original interpretation. Historical control worktrees are not edited.
This candidate has no LayerNorm, matching the original B architecture to isolate
the target change. The separately registered LayerNorm diagnostic stays unchanged.

## Prespecified protocol

- Original frozen pi0.5-Arena weights and simulator/CBF/action contract.
- Mode B, intervention-only cost, sigma=0.3, automatic lambda initially0.01.
- d=1.208255305998498, recomputed and verified from the identical original
  H200 baseline calibration traces; the cost definition and calibration grid do
  not change, so no new environment calibration is required.
- Five L1 tasks, training initial states10–39; seed7; 5000 noise decisions
  rounded up to finish the final episode; warmup1000, UTD20, batch256, replay20k.
- No-LN128x3 actor/critic, ten critics, action32 with the original noise mapping.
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
- Paid `gts-jli741-paid`, inferno, nice0, one H200,6CPU,64G,4h maximum.
  A worker failure retains the allocation for explicit diagnosis/retry.

## Validation

The first regression batch passed24 tests, including known-valued Bellman
oracles, actual optimizer wiring, old checkpoint defaults, exact resume and
LayerNorm independence. The additional configuration and soft-return boundary batch passed21 tests
using the production runtime. Its first ad-hoc command omitted the existing OSQP
overlay and failed four QP tests; the failure log is preserved and the corrected
command passed without installing or changing dependencies. Job/manifest receipts are added only after
actual preparation/submission; no online result exists at registration.
