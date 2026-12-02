---
id: 2026-12-02-mean-target-debug
title: Mean TD targets plus critic-only LayerNorm repair
status: queued
created: 2026-12-02
updated: 2026-12-02
hypothesis: Removing extreme-head selection from TD bootstrapping reduces numerical feedback and may improve learning; task benefit must be checked on development states.
key_metric: Cost Q bounds, soft reward Q versus sampled returns, development safe SR/SR
key_value: submitted16474872; online results pending
baseline: Original no-LN B sigma0.3 auto lambda H200, fixed training/dev protocol
method: Mean reward/cost TD targets plus critic-only LayerNorm; original no-LN actor and actor min10/max10 retained
tags: [debug, H200, critic, mean-target, development-only]
code_commit: c3adbd2
artifacts:
  checkpoint: runs/rss-critic-target-ln-debug-20261202/checkpoints (planned)
  logs: runs/rss-critic-target-ln-debug-20261202/
  report: reports/critic-target-debug-20261202/README.md
---

# Mean TD targets plus critic-only LayerNorm repair

## Goal & Hypothesis
Removing extreme-head selection from TD bootstrapping reduces numerical feedback and may improve learning; task benefit must be checked on development states.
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
| Intervention arm | sigma0.3, automatic lambda initially0.01, realized-cost dual updates |
| Factorial position | Matched repaired A/B comparison; original controls preserved |

## Settings

| Item | Value |
|---|---|
| Immutable configuration | `runs/rss-critic-target-ln-debug-20261202/config.json`, SHA `b73c4f05e2fb31d3da662bf63538dec98b2fb0fe004636a168420a07f272c48c`; source/checkpoint receipts in `runs/rss-critic-target-ln-debug-20261202/manifest.json` |
| State population | Train five L1 tasks initial10–39; development five tasks L0/L1 initial40–49; no formal test in this job |
| Hardware | One H200,6CPU,64G; paid gts-jli741-paid, inferno,nice0; actual job IDs in timestamped log |
| Training settings | Seed7;5000 decisions rounded to episode end; warmup1000;batch256;UTD20;replay20k |
| Learner |128×3 hidden MLP;10 critics;actor/alpha lr1e-4,critic lr3e-4;gamma/gamma_c0.999;tau0.005;alpha initial0.1,target entropy−16 |
| Cost / budget | sigma0.3; d1.208255305998498 (inactive in A); control costs averaged per decision; decision costs discounted over episode |
| Frozen source / launch | Exact command and hashes in `reports/critic-target-debug-20261202/`; failures/retries appended below |
| Throughput / utilisation | Measured timestamps, Slurm elapsed times and GPU snapshots retained with each run; startup and rollouts distinguished |

## Results log
<!-- APPEND-ONLY. Newest at the BOTTOM. Every line timestamped. Never edit or delete a past line;
     corrections are new lines. Log milestones, eval numbers WITH their breakdown, crashes+fixes,
     decisions. This is the audit trail. -->

- `2026-12-02 01:32` PRELAUNCH: original architecture no-LN128x3, 10critics, sigma0.3,d1.208255305998498,lambda_init0.01 auto, L1five tasks trainIDs10-39,seed7,5000decisions,warmup1000,UTD20. Only reward/cost TD target reductions change to mean; actor reward-min/cost-max and entropy backup remain. Save2500/5000; MC10training-state trajectories checks cost and soft reward; developmentL0/L1IDs40-49 only. No formal test. First regression24passed; second21passed using production runtime. Earlier second command failed4QP tests only because it omitted existing OSQP overlay; failure log retained. Paid H2001/6CPU/64G/4h maximum, cost preflight$5.65, available$5744.66. Full source hash and actual configuration/assets preflight precede submission.
- `2026-12-02 01:42` PRELAUNCH REVISION: initial no-LN mean-only registration56563cacb160982c generated no rollouts and was never submitted/uploaded. Actual config preflight caught missing explicit legacy layer_norm_eps. New completed training-replay reward probe16473793 showed mean alone still leaves terminalQMAE43.893 and large outliers. Revise candidate to critic-only LayerNorm(eps1e-6)+mean reward/cost TD targets, preserving original no-LN actor. New local run name rss-critic-target-ln-debug-20261202. This is a combined repair, not a single-factor online comparison. Full paired critic-LN numerical probe16474320 is running; inspect it before submitting online candidate. Original registration and failed preflight retained.
- `2026-12-02 01:45` VALIDATED revised candidate: combined target/LN tests8passed; actual-config/asset/checkpoint preflight passed with original5012-transition resume matched exactly. Registered new local run rss-critic-target-ln-debug-20261202, W&B ccd8742533949029, source c3adbd2; not submitted yet pending inspection of fixed-replay LN evidence. Time request reduced to3h using historical measured H200 training42.1/45.5min plus startup/dev/MC/repair margin. This does not alter the original8h pending allocation.
- `2026-12-02 02:02` SUBMITTED16474872 after completed paired critic-LN probe16474320: LN+mean terminal Q MAE14.223 versus31.668 LN+min and43.893 no-LN+mean. Residual errors and late loss growth remain, so launch is monitored online diagnostic, not proven fix. Paid gts-jli741-paid,inferno,nice0,H2001/6CPU/64G/3h, full-time estimate4.24 dollars. Configuration/source hashes reverified immediately before sbatch; receipt contains exact evidence hash. No formal test; actor and d unchanged.
- `2026-12-02 02:33` Online worker attempt 1 aborted in native MuJoCo mjr_readPixels before online optimization. Allocation retained. Both jobs are on atl1-1-02-012-16-0; graphics Xid 31 faults match their allocated GPU PCI addresses. Root cause not yet established; isolated rendering reproducer launched, no scientific settings changed. Evidence: reports/critic-target-debug-20261202/renderer-attempt1-failure.json
- `2026-12-02 02:38` Register alternate-node H200 render control: same 2x500 zero-action trajectories, no training/model inference, exclude repeatedly failing node16. Paid inferno nice0 15min maximum $0.3533. Local plain probe reproduced SIGABRT before step100 with current EGL context intact. Context-rebind variant is running inside retained allocation.
- `2026-12-02 02:48` Alternate-node renderer control16475592 passed1000 Arena+CUDA steps; current node repeatedly fails. Archived first attempt, released old allocation, and resubmitting identical scientific source/config with node16 excluded, paid inferno nice0 H2003h, maximum $4.24. No online optimization or checkpoint exists from failed attempt.
- `2026-12-02 03:09` Recovery job 16475899 RUNNING on atl1-1-03-019-2-0.pace.gatech.edu. Scientific configuration unchanged. Combined repair passed32 tests/preflight, W&B resumed, first9 complete warmup episodes match original reference exactly within1e-8 for checked outcomes/costs; no rendering recurrence. Original diagnostic has just started and is running its checks.
- `2026-12-02 03:25` Recovery job16475899 has passed midpoint without a renderer recurrence. All25 complete pre1000-decision warmup episodes (last972) match original B-s030 task/init/seed, outcome and cost summaries to1e-8; this is not pixel or full-trajectory identity. At2500 decisions59 completed episodes, reward critic loss4.29294, cost loss0.219822, rewardQ-54.6123, costQ1.08263, lambda0.510046; midpoint policy saved after completing its episode. Evidence under reports/critic-target-debug-20261202/midpoint and warmup-reference-check.json. No numerical-convergence or policy-improvement claim yet.
- `2026-12-02 03:48` Final training completed5058 decisions; policy SHA d8daa3e7422d107f03429e8a11cbaf2b516c736722d5cc60dbd88c5b138bbc33 and full-resume SHA5c443fd511e6355ac86d60fbbd3a8cd21b7be95c4ab08e0a6df755f3735940b8; exact reload check passed. Before interpreting MC/development, register a read-only audit inside existing job16475899: load matching final resume/policy, fixed seed2718 replay minibatch256, actual reward/cost critic gradient norms and full-replay finite-horizon cost bounds. No optimizer updates or new allocation; sources hashed before/after; all ML operations remain inside Slurm. Command: srun --jobid=16475899 --overlap -n1 -c1 --mem=8G .runtime/arena/bin/python scripts/audit_final_critic.py --run runs/rss-critic-target-ln-debug-20261202 --out reports/critic-target-debug-20261202/final-critic-audit.json.
- `2026-12-02 03:51` Auxiliary read-only audit attempt1 stopped at the H200 preflight before loading any checkpoint: direct .runtime/arena Python omitted production runtime_env(), including .runtime/dsrl_gpu_deps CUDA Torch overlay. The main worker already uses runtime_env and continued development normally. Preserve final-critic-audit.log; retry the same audit and checkpoint with the production environment in the same allocation (no training/evaluation restart, no dependency installation).
- `2026-12-02 03:56` Final read-only audit succeeded in the production CUDA environment on existing allocation16475899, unchanged source checkpoints. Cost critic gradient norm0.057692, reward critic gradient32.2573; fixed minibatch losses0.006678 and3.10397. Across5058 replay transitions, max-costQ mean0.6821,max9.6262,min-0.00650;7/5058 exceed finite-horizon upper bound by>0.001 and4/5058 are below-0.001. The widespread blowup is absent, but small residual bound errors remain. Fixed-policy MC10: initial costQ1.34219 vs actual1.88673, MAE1.29760, last-action MAE0.04678, no cost-bound violations in those trajectories. Soft reward initialQ-92.5688 vs observed-130.389, MAE41.3526; no convergence claim. Development evaluation is running.
- `2026-12-02 03:59` Follow-up to quantify unresolved7/5058 finite-horizon bound violations: extend the read-only audit to store full-replay Q/bound arrays and the maximum excess/examples, repeat on the identical frozen checkpoint in job16475899. Preserve the first successful final-critic-audit.json unchanged; write final-critic-audit-detailed.json/.npz. This is a diagnostic rerun, no optimizer updates or additional GPU allocation.
- `2026-12-02 04:02` Detailed bound audit: all7 excessive Q estimates occur near the ends of two training episodes; largest excess0.878819 over the exact finite-horizon bound. This is sparse residual overestimation, not a claim of negligible relative error or exact convergence. Four negative values reach only-0.00650. Raw audit outputs preserved; bound-violation-detail.json maps indices to episodes and refines float32 geometric bounds in float64 (classification unchanged). Future audit script now computes those bounds in float64. Verified final audit metrics appended to the process-locked local journal for normal W&B mirroring.
- `2026-12-02 04:42` Read-only sparse actor-gradient audit at decisions2000–5000: weighted cost/reward gradient norm ratio repair median6.13%,range2.02–13.33%; LN-only median3.38%,range1.10–6.14%. This proves a nonzero intervention signal in these recorded updates, not causal benefit or the fraction of an Adam step. Loss-gradient cosine is not a geometric trajectory-conflict/OOD measure. No tuning performed.
- `2026-12-02 04:45` Completed repair coverage:5058 decisions,136 episodes, per-task counts28/27/27/27/27, unique initial states17/17/17/21/18 =90/150 task-state pairs including warmup. Final realized moving cost2.19110 exceeds d1.208255; final post-dual lambda0.967196 (last optimizer log0.957368 is pre-dual). Numerically bounded critics do not establish convergence or constraint satisfaction; no d/seed/test-based tuning is performed.

## Summary
<!-- The scannable headline. Update as key numbers land. Bold the best. -->

| Variant | Diagnostic result | Notes | Status |
|---------|----------------|-------|--------|
| **this run** | Online results pending | Preflight and launch gate passed; job16474872 | queued |
| Original B | Cost Q violates finite-horizon bound | See linked fixed-replay and saved-checkpoint audits | audited |

## Interpretation
<!-- Filled as understanding forms. What the numbers mean, surprises, root causes, next steps.
     Keep it honest — a null/negative result recorded clearly is worth more than a buried one. -->
