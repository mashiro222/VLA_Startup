---
id: 2026-12-02-mean-target-debug
title: Isolated mean TD target critic repair
status: running
created: 2026-12-02
updated: 2026-12-02
hypothesis: Removing extreme-head selection from TD bootstrapping reduces numerical feedback and may improve learning; task benefit must be checked on development states.
key_metric: Cost Q bounds, soft reward Q versus sampled returns, development safe SR/SR
key_value: TBD             # the current headline number; update as it lands
baseline: Original no-LN B sigma0.3 auto lambda H200, fixed training/dev protocol
method: Mean reward/cost TD targets only; actor min10/max10 and all other scientific settings unchanged
tags: [debug, H200, critic, mean-target, development-only]
code_commit: <git sha or "dirty@sha">
artifacts:
  checkpoint: path/or/url
  logs: path/or/url
  report: path/or/url       # link to the experiment_report write-up once it exists
---

# Isolated mean TD target critic repair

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
|--------|-------|
| Learning method / objective | e.g. pi0.5 flow-matching BC + FAST-token CE |
| Key techniques | e.g. relative-EEF action space; own quantile norm-stats |
| Arms ON | e.g. — (baseline) |
| Arms OFF / ablated | e.g. contact/bbox aux head, CFG quality-meta guidance |
| Factorial position | e.g. control cell of the 2x2 (aux × CFG) |

## Settings
<!-- Recorded ONCE, before launch. Enough to reproduce from this table alone.
     Immutable: if something changes mid-run, add a line to the Results log, don't rewrite here. -->

| Item | Value |
|------|-------|
| Model / config | |
| Data | name, size, version/commit |
| Hardware | GPUs x N, partition, SLURM/job ids |
| Hyperparams | lr, batch, steps, seed, schedule |
| Init / from | e.g. init from checkpoint X |
| Baseline | what we compare against |
| Launch command | `exact command` |
| Code commit | sha / branch |
| Throughput (measured) | s/it, samples/s, and the ETA it implies — fill in within minutes of launch |
| Utilisation (measured) | GPU %, dataloader workers, host load vs cores. **GPU ~0% = starved, not "fine"** |

## Results log
<!-- APPEND-ONLY. Newest at the BOTTOM. Every line timestamped. Never edit or delete a past line;
     corrections are new lines. Log milestones, eval numbers WITH their breakdown, crashes+fixes,
     decisions. This is the audit trail. -->

- `YYYY-MM-DD HH:MM` started — <note: job id, node, initial loss>
-
- `2026-12-02 01:32` PRELAUNCH: original architecture no-LN128x3, 10critics, sigma0.3,d1.208255305998498,lambda_init0.01 auto, L1five tasks trainIDs10-39,seed7,5000decisions,warmup1000,UTD20. Only reward/cost TD target reductions change to mean; actor reward-min/cost-max and entropy backup remain. Save2500/5000; MC10training-state trajectories checks cost and soft reward; developmentL0/L1IDs40-49 only. No formal test. First regression24passed; second21passed using production runtime. Earlier second command failed4QP tests only because it omitted existing OSQP overlay; failure log retained. Paid H2001/6CPU/64G/4h maximum, cost preflight$5.65, available$5744.66. Full source hash and actual configuration/assets preflight precede submission.
- `2026-12-02 01:42` PRELAUNCH REVISION: initial no-LN mean-only registration56563cacb160982c generated no rollouts and was never submitted/uploaded. Actual config preflight caught missing explicit legacy layer_norm_eps. New completed training-replay reward probe16473793 showed mean alone still leaves terminalQMAE43.893 and large outliers. Revise candidate to critic-only LayerNorm(eps1e-6)+mean reward/cost TD targets, preserving original no-LN actor. New local run name rss-critic-target-ln-debug-20261202. This is a combined repair, not a single-factor online comparison. Full paired critic-LN numerical probe16474320 is running; inspect it before submitting online candidate. Original registration and failed preflight retained.

## Summary
<!-- The scannable headline. Update as key numbers land. Bold the best. -->

| Variant | {{key_metric}} | Notes | Status |
|---------|----------------|-------|--------|
| **this run** | TBD | | running |
| baseline | | | done |

## Interpretation
<!-- Filled as understanding forms. What the numbers mean, surprises, root causes, next steps.
     Keep it honest — a null/negative result recorded clearly is worth more than a buried one. -->
