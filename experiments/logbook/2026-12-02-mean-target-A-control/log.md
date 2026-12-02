---
id: 2026-12-02-mean-target-A-control
title: Matched lambda-zero control for numerical critic repair
status: completed
created: 2026-12-02
updated: 2026-12-02
hypothesis: A control with the same repaired critics separates reward-only noise RL from the additional intervention-cost objective.
key_metric: L0/L1 development safe_SR, SR and intervention; numerical calibration
key_value: "Development selected5000 SR85%, safeSR85%; formal test separately registered"
baseline: Matched repaired B sigma0.3 automatic lambda
method: Same critic-only LayerNorm and mean reward/cost TD targets as repaired B sigma0.3; original actor unchanged; lambda_mode off and lambda exactly0; inference CBF enabled.
tags: [H200, critic-debug, matched-control]
code_commit: 743e0f8a480007ee2805856d19320dde8c784925
artifacts:
  checkpoint: runs/rss-critic-target-ln-A-20261202/checkpoints/decisions-05000.pt
  logs: runs/rss-critic-target-ln-A-20261202
  report: reports/critic-target-A-20261202/README.md
---

# Matched lambda-zero control for numerical critic repair

## Goal & Hypothesis
A control with the same repaired critics separates reward-only noise RL from the additional intervention-cost objective.
<!-- 2-4 sentences, written BEFORE running. The question, why it matters, the expected outcome,
     and the decision that hinges on the result. Link the prior experiment if this is a follow-up. -->

## Method
<!-- The APPROACH, recorded before running. Distinct from Settings (which is the exact knobs):
     this is *what technique is under test*. Be explicit about which method/ablation arms are ON vs
     OFF — this is what separates a plain baseline from "+our contribution", so a result is never
     mis-attributed. State the prior/base method this builds on. -->

| Aspect | Value |
|---|---|
| Learning method / objective | Frozen pi0.5; SAC over32D initial noise; inference clip-first CBF |
| Numerical repair | Critic-only hidden LayerNorm(eps1e-6); mean10 reward/cost TD targets; actor no LayerNorm |
| Actor objective | Reward-min10, entropy term, intervention cost-max10 weighted by lambda |
| Intervention arm | lambda exactly0, dual updates disabled |
| Factorial position | Matched repaired A/B comparison; original controls preserved |

## Settings
<!-- Recorded ONCE, before launch. Enough to reproduce from this table alone.
     Immutable: if something changes mid-run, add a line to the Results log, don't rewrite here. -->

| Item | Value |
|---|---|
| Immutable configuration | `runs/rss-critic-target-ln-A-20261202/config.json`, SHA `72dd6a03dfb764b1c6dc09f3bb6727290ce758c61694a48ab9cdd823a3dcc861`; source/checkpoint receipts in `runs/rss-critic-target-ln-A-20261202/manifest.json` |
| State population | Train five L1 tasks initial10–39; development five tasks L0/L1 initial40–49; no formal test in this job |
| Hardware | One H200,6CPU,64G; paid gts-jli741-paid, inferno,nice0; actual job IDs in timestamped log |
| Training settings | Seed7;5000 decisions rounded to episode end; warmup1000;batch256;UTD20;replay20k |
| Learner |128×3 hidden MLP;10 critics;actor/alpha lr1e-4,critic lr3e-4;gamma/gamma_c0.999;tau0.005;alpha initial0.1,target entropy−16 |
| Cost / budget | sigma0.3; d1.208255305998498 (inactive in A); control costs averaged per decision; decision costs discounted over episode |
| Frozen source / launch | Exact command and hashes in `reports/critic-target-A-20261202/`; failures/retries appended below |
| Throughput / utilisation | Measured timestamps, Slurm elapsed times and GPU snapshots retained with each run; startup and rollouts distinguished |

## Results log
<!-- APPEND-ONLY. Newest at the BOTTOM. Every line timestamped. Never edit or delete a past line;
     corrections are new lines. Log milestones, eval numbers WITH their breakdown, crashes+fixes,
     decisions. This is the audit trail. -->

- `YYYY-MM-DD HH:MM` started — <note: job id, node, initial loss>
-
- `2026-12-02 03:56` Prelaunch registration: repaired B completed5058 decisions, final costQ initial mean1.342 vs fixed-policy return1.887 (10 training-state MC trajectories); original checkpoint4003.57 vs0.326. Final replay costQ max9.626, critic cost gradient norm0.0577, reward gradient32.257; residual bound violations7/5058, so stability improved but not perfect calibration. Historical A shares the divergent-critic implementation, motivating this matched A rather than attributing all repair gains to cost. Copy repaired B config exactly except branch/group/variant and learner lambda_mode off, initial_lambda0. Seed7, five L1 tasks init10–39,5000 decisions,warmup1000,UTD20, saved2500/5000 milestones,10 fixed-final-policy MC episodes, both milestones dev L0/L1 init40–49, same selection rule; NO formaltest. Same paid account gts-jli741-paid,inferno,nice0,1H200,6CPU,64G,3h max,exclude node16; estimated max$4.24, available$5647.35. Shared worker and supervisor; failure retains allocation. No new branch chosen from formal-test scores.
- `2026-12-02 03:59` Submitted16477376 at03:58 EST, paid gts-jli741-paid,inferno,nice0,1H200,3h; source commit743e0f8a480007ee2805856d19320dde8c784925, configSHA72dd6a03dfb764b1c6dc09f3bb6727290ce758c61694a48ab9cdd823a3dcc861. Exact sbatch argv and output in reports/critic-target-A-20261202/job.json. Pure configuration pair check passed: only learner lambda_mode auto→off, initial_lambda.01→0 and branch/group/variant identities differ. All registered source/launcher hashes verified. W&B run ad498892a40494e2 will mirror after start.
- `2026-12-02 04:10` Job16477376 started04:00 EST on atl1-1-03-020-11-0. Passed32 regression tests in137.17s and full-checkpoint/replay preflight; server/worker entered training. Actual effective config verified: lambda_mode off, initial_lambda0; actor LNfalse,critic LNtrue,reward/cost mean targets; original d remains numerically1.208255 but is inactive. Started receipt includes H200 runtime, job and actual configuration; first progress250 decisions/6episodes observed04:09. No startup error.
- `2026-12-02 04:48` Training completed5022 decisions,140 episodes,80460 critic updates,4023 actor updates. Final5000 milestone policy SHAd8699794b3c515459f387869739ff8cbdd53cad1e7398a2875fda7776205d7d8. Run the existing read-only final critic audit inside allocation16477376 using production runtime_env; fixed minibatch seed2718, all-replay finite-horizon bounds, critic gradients, checkpoint before/after hashes; no optimizer steps or selection changes.
- `2026-12-02 04:52` Final read-only audit completed: replay5022, costQmean0.697813,max6.180886,3/5022 above finite-horizon cost bound,none below-0.001. Reward/cost critic gradient norms27.7574/0.0772153; weighted cost actor gradient exactly0. Checkpoint before/after hashes unchanged. MC10 initialQ1.58400 versus actual1.03000, initialMAE0.56877,last-actionMAE0.02633,zero cost-bound violations. MC trajectories are training-state diagnostics, not formal success benchmarks. Both repaired controls avoid the widespread original critic divergence.
- `2026-12-02 05:30` Completed job16477376 in1h18m24s: both100-episode development grids and terminal W&B mirror verified. Predeclared selection chose5000(actual5022); development SR85%,safeSR85%,CC6.25,common-sigma cost0.722709. Frozen formal150 evaluation separately registered/submitted16480209. Report reports/critic-target-A-20261202/README.md; no formal-test result used for selection.

## Summary
<!-- The scannable headline. Update as key numbers land. Bold the best. -->

| Variant | Development SR / safeSR | Common-sigma cost | Status |
|---|---|---|---|
| Repaired A, selected5000 |85% /85%|0.722709|completed|
| Repaired B, selected5000 |79% /78%|0.619358|completed|

## Interpretation
<!-- Filled as understanding forms. What the numbers mean, surprises, root causes, next steps.
     Keep it honest — a null/negative result recorded clearly is worth more than a buried one. -->
