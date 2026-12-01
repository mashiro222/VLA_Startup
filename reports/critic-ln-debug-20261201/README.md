# H200 critic stability and LayerNorm diagnosis

Started 2026-12-01. **Implementation and jobs prepared; no claim of a stability or policy improvement yet.**

The original actor and critics used three 128-wide ReLU layers without LayerNorm. This omitted a stabilizer used in the DSRL reference. Hidden layers now optionally use `Linear → LayerNorm(eps=1e-6) → ReLU`; output heads remain unnormalized. Each ensemble member has independent affine normalization parameters. Old checkpoints missing the new architecture fields retain their original no-LN networks. New runs explicitly save actor/critic LN flags.

The reference distinction matters: [DSRL Appendix B](https://arxiv.org/html/2506.15799v2) describes LayerNorm; the [official pi0 implementation](https://github.com/nakamotoo/dsrl_pi0/tree/7f48937d4553e95244cd81c79236a3256df80597) enables it in the critic, while its `LearnedStdTanhNormalPolicy` does not pass the MLP normalization flag. Therefore the fixed-replay diagnostic includes no LN, critic-only LN, and actor+critic LN. The online pilot uses actor+critic LN as requested.

## Why retain the MLP size initially

The official simulation launcher also uses 128×3. Our MLP is nonlinear (ReLU), not a linear policy; width alone is not evidence of insufficient capacity. The actor consumes frozen VLA features, proprioception and remaining horizon and emits 32-dimensional Gaussian noise parameters. Reward and cost each use ten independent critics. The pooled features may still discard spatial information, which this experiment does not resolve. Hold width and features fixed to measure the normalization change before testing larger networks.

## What the diagnostic measures

1. Run LayerNorm/legacy checkpoint/exact resume/RNG regression tests before model startup.
2. Reload the original H200 B σ=0.3 checkpoint. Check cost bounds, terminal masks and zero terminal next observations. Compare cost-Q with finite-horizon bounds and historical returns. Historical returns come from changing behavior policies and are explicitly not unbiased current-policy Q targets.
3. Decompose actor gradients into reward, cost, λ-weighted cost and entropy terms; record critic spread, TD targets/residuals, action gradients and noise saturation.
4. Train three fresh learners on the same fixed replay and matched batches for 300 updates × UTD20 each. This is a numerical stress test, not evidence of online task success.
5. Run ten fixed-policy L1 rollouts (five tasks × two seeds, training initial state 10) for old and new checkpoints to compare predicted Q with realized discounted costs. These are noisy Monte Carlo samples, not an exact expectation or formal SR benchmark.
6. Train B σ=0.3 with actor+critic LN for 5000 decisions on the original five L1 tasks, IDs10–39, seed7. Preserve warmup1000, UTD20, γc=.999, min10 reward/max10 cost, all learning rates and cost definition. Reuse the verified H200 calibration traces and budget d=1.208255305998498, recomputing and checking that budget before training.
7. Evaluate checkpoints2500/5000 on development L0/L1 IDs40–49 (100 episodes each). This diagnostic does not run or select from the formal test set.

The old cost-Q around3685 exceeds the maximum possible discounted cost of about58.26 for 60 decisions with c∈[0,1]. Missing LN, max-over-ten target bias, UTD20 with limited data and extrapolation/actor feedback are candidate contributors; their individual effects have not yet been isolated. d does not appear in the cost Bellman target. Changing d alone cannot repair an invalid cost value estimator.

LayerNorm does not bound the output head and is not a proof of stability. A lower TD loss alone is not sufficient. We will examine bound violations, MC error, gradient magnitudes and development performance together. If LN alone is insufficient, the next isolated probes should address cost ensemble reduction and UTD, rather than silently changing several settings at once.

## Execution and artifacts

- H200 diagnostic job **16428230**: one H200,6CPU,64GB,8h, `gts-jli741-paid`, inferno,nice0; estimated full-walltime charge $11.31. [Submission receipt](job.json), [source/config registration](registration.json).
- [W&B run](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/9f4de5db0e24ff02) will receive diagnostics once the worker starts.
- Live local output: `/storage/scratch1/1/gliu386/VLA_Startup_critic_ln/runs/rss-critic-ln-debug-20261201/`; `diagnostics/`, `unit-tests.log`, `server.log`, checkpoint receipts, development metrics and tracking JSONL.
- Code branch `codex/critic-layernorm-debug`, implementation commit `5a0dfc2`. Main and its registered original-version runs remain unchanged.
- [All original and H200 comparison results](https://github.com/mashiro222/VLA_Startup/blob/main/reports/h200-completion-20261201/ALL-RESULTS.md).

Validation status is appended below as results arrive. Queue estimates are transient and not promised start times.

2026-12-01 11:59 EST: CPU regression job16428497 started; H200 diagnostic still queued. Syntax checks passed; runtime tests pending. [CPU test receipt](unit-test-job.json).

2026-12-01 12:04 EST: registered source hashes and all task paths verified. CPU tests are executing (suite incomplete); startup/import delay observed in Lustre `cl_sync_io_wait`. H200 diagnostic remains queued. No numerical stability or success improvement result yet.

2026-12-01 12:05 EST: **23 regression tests passed in396.62s**, job16428497. [Validation record](validation.json). Covers independent LayerNorm, legacy checkpoint loading, exact resume, RNG-preserving diagnostics and existing learner/protocol regressions. H200 numerical and online performance results are still pending.
