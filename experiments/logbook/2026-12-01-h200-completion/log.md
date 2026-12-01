---
id: 2026-12-01-h200-completion
title: Complete original-version H200 controls
status: done
created: 2026-12-01
updated: 2026-12-01
hypothesis: Matched H200 training and evaluation will complete hardware-consistent C-lambda1 and raw pi0.5 comparisons.
key_metric: SR / safe SR, 150 matched test episodes
key_value: C-lambda1 H200 SR55.33%, safeSR53.33%; raw H200 SR64%, safeSR51.33%; both150 episodes
baseline: existing H200 pi0.5+CBF
method: Original frozen no-LayerNorm implementation; fresh fixed-lambda1 train/dev/test and raw pi0.5 150-episode evaluation; no lambda10 rerun.
tags: [h200, control, reproducibility]
code_commit: b95c306
artifacts:
  checkpoint: runs/rss-h200-completion-20261201-C-l100/checkpoints
  logs: reports/h200-completion-20261201/jobs.json
  report: reports/h200-completion-20261201/ALL-RESULTS.md
---

# Complete original-version H200 controls

## Goal & Hypothesis
Matched H200 training and evaluation will complete hardware-consistent C-lambda1 and raw pi0.5 comparisons.
<!-- 2-4 sentences, written BEFORE running. The question, why it matters, the expected outcome,
     and the decision that hinges on the result. Link the prior experiment if this is a follow-up. -->

## Method

Original no-LN fixed λ=1 noise SAC+CBF and original π0.5 without CBF.

## Settings

Cλ1:5000 decisions, warmup1000, seed7, five L1 tasks IDs10–39; dev checkpoint2500/5000; test five tasks × three levels × IDs0–9=150. Raw: same150 test grid.

Exact configs, source hashes, launcher commands, paid account, walltimes and W&B IDs are retained in the report registration/receipts and run directory. No GPU utilization or throughput is measured yet while queued.

## Results log
<!-- APPEND-ONLY. Newest at the BOTTOM. Every line timestamped. Never edit or delete a past line;
     corrections are new lines. Log milestones, eval numbers WITH their breakdown, crashes+fixes,
     decisions. This is the audit trail. -->

- `2026-12-01 11:52` Submitted fresh original-version C-lambda1 train/dev/test job16427948 (H200,4h,$5.65 upper bound) and raw150 evaluation16427949 (H200,1.5h,$2.12), both gts-jli741-paid/inferno/nice0. C-lambda0.1 retry16424947 already running; existing H200 baseline reused. Lambda10 excluded from rerun. Unified old A100-training/RTX6000Ada-eval and fresh H200 results exported to reports/h200-completion-20261201/ALL-RESULTS.md and all-results.csv. Sources/configs unchanged.
- `2026-12-01 11:59` 11:59EST scheduler: C-lambda1 job16427948 started on H200; raw150 job16427949 pendingPriority. Existing C-lambda0.1 retry16424947 running. Formal results still pending.
- `2026-12-01 14:13` 14:12 EST check: raw pi0.5 H200 job16427949 completed at14:04:15 in50m18s; independently verified150 matched episodes, same initial states/seeds/assets as H200 CBF baseline. Raw SR96/150=64%,safeSR77/150=51.33%,L0/L1/L2=78/72/42%; CBF baseline68/65.33%,levels78/80/46%. All50 L0 success/failure outcomes agree. Archived raw records and raw150-verification.json; unified result table refreshed. C-lambda1 job16427948 trained5009 decisions/126episodes and is evaluating. C-lambda0.1 job16424947 trained5002/126, chose2500 checkpoint (development SR68% versus32% at5000), formal evaluation in progress. LayerNorm jobs16428230 and16430603 still Priority pending at14:11; scheduler estimates14:53 and14:16 are provisional, not guarantees.
- `2026-12-01 17:06` 17:05 EST: C-lambda1 H200 job16427948 completed 14:48:06 exit0. Verified150 paired episodes: SR83/150=55.33%,safeSR80/150=53.33%;L0/L1/L2=64/66/36%;selected5000. Raw result unchanged64/51.33%. C-lambda0.1 H200 job16424947 also complete60/46.67%,levels68/66/46%,selected2500. All requested eight original-version H200 controls complete, excluding lambda10 as requested. Evidence and live LN/debug status: reports/status-20261201-1700/README.md.

## Summary

Completed: fixed lambda 1 H200 SR55.33%, safeSR53.33%; raw pi0.5 H200 SR64%, safeSR51.33%, each150 matched test episodes. See the consolidated results table and the 17:00 status report for the complete comparison.

## Interpretation

Numerical stability and task performance must be assessed separately. Hardware-matched reruns use the frozen original implementation; LayerNorm runs are a separate version.
