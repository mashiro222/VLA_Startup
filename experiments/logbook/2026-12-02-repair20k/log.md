---
id: 2026-12-02-repair20k
title: Repaired20k A/B, actor LayerNorm and fixed lambda0.01
status: running
created: 2026-12-02
updated: 2026-12-02
hypothesis: Additional interaction may improve the repaired policy; matched actor LayerNorm and fixed-lambda controls test architecture and constraint effects.
key_metric: Development and formal safeSR/SR, common intervention cost, critic calibration
key_value: B20k SR79.33 safe77.33 cost1.025; A20k SR76.67; C recovering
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
B20k and B-actorLN20k both79.33% SR; safety/cost favor critic-only B. A20k76.67%. C recovering; full table in reports/repair20k-20261202/README.md.

## Interpretation
Training/evaluation must finish before any performance claim. Prior5k numerical repair motivates this exploratory follow-up.

- 2026-12-02T11:49:02.169128-05:00: CPU16493989 completed,38tests passed; A/B full-state continuations and fresh B-actorLN/C validated. Submitted B16494186,B-actorLN16494187,C16494188,A16494189 in order, paid H2006h each, no scientific parameter changes. Awaiting Priority. Full receipts in reports/repair20k-20261202/jobs.json.

- 2026-12-02T17:18:40.388568-05:00: Completed and action-trace-audited B20k: SR79.333/safe77.333, L0/L1/L2=84/98/56, commoncost1.024984; B-actorLN20k (dev-selected15k): SR79.333/safe74,94/94/50,cost1.627386; A20k: SR76.667/safe73.333,92/94/44,cost2.221307. Same registered150 states/seeds; single training seed. C worker SIGABRT at read_pixels ~50 decisions retained allocation idle from12:14 until17:13 restart; continuation job16507607 submitted unchanged science,paid H2006h. Report: main/reports/repair-followups-20261202/README.md.
