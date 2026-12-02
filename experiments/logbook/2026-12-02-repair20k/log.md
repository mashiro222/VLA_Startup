---
id: 2026-12-02-repair20k
title: Repaired20k A/B, actor LayerNorm and fixed lambda0.01
status: running
created: 2026-12-02
updated: 2026-12-02
hypothesis: Additional interaction may improve the repaired policy; matched actor LayerNorm and fixed-lambda controls test architecture and constraint effects.
key_metric: Development and formal safeSR/SR, common intervention cost, critic calibration
key_value: four H200 jobs submitted;38 tests and all full-state/config preflights passed
baseline: Frozen pi0.5+CBF and repaired5k A/B
method: Mean TD targets, critic LayerNorm; A off, B auto, B actorLN auto, C fixed0.01
tags: [H200, continuation, LayerNorm, fixed-lambda]
code_commit: e9e90bfe4340e2bbd6b66afd6a0fafa7df18dcc7
artifacts:
  report: reports/repair20k-20261202/README.md
  runs: runs/rss-repair20k-20261202-*
---

## Goal & Hypothesis
Determine whether a larger interaction budget improves the repaired policy and whether actor LayerNorm helps. Preserve the fixed-lambda comparison and all data splits.

## Method
Four registered arms, all criticLN and mean TD targets; see the immutable per-run configurations and the linked report. ActorLN is changed only in B-actorLN; fixed lambda0.01 only in C-l001. No collision learning cost.

## Settings
Exact launch commands, schedule, task/state split, seed7, sigma0.3, d1.208255305998498, full-state continuation contract and hardware are in reports/repair20k-20261202/README.md. Per-arm manifests and registrations record code/config/checkpoint hashes before launch.

## Results log

- 2026-12-02T11:39:47.885295-05:00: Registered before submission. A/B continue full-state to total20k; B-actorLN/C start fresh to20k. Paid H200, same inferno priority; validation pending.

## Summary
No20k results yet.

## Interpretation
Training/evaluation must finish before any performance claim. Prior5k numerical repair motivates this exploratory follow-up.

- 2026-12-02T11:49:02.169128-05:00: CPU16493989 completed,38tests passed; A/B full-state continuations and fresh B-actorLN/C validated. Submitted B16494186,B-actorLN16494187,C16494188,A16494189 in order, paid H2006h each, no scientific parameter changes. Awaiting Priority. Full receipts in reports/repair20k-20261202/jobs.json.
