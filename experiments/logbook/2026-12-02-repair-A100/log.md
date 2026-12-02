---
id: 2026-12-02-repair-A100
title: A100 replication of repaired B sigma0.3 automatic lambda
status: running
created: 2026-12-02
updated: 2026-12-02
hypothesis: Replicate the best completed full-method H200 configuration on A100 to assess combined training and evaluation hardware sensitivity.
key_metric: Formal150 SR, safeSR, intervention cost and critic calibration
key_value: submitted 16494308; awaiting allocation
baseline: Repaired H200 B5000, SR65.33 and safeSR64.67
method: Critic-only LN, mean TD targets, sigma0.3, automatic lambda, all stages on A100
tags: [A100, hardware, replication]
code_commit: cb2c72656524dc971a42cd159832f3785fa631ff
artifacts:
  report: reports/repair-A100-20261202/README.md
  run: runs/rss-repair-A100-20261202-B-s030
---

## Goal & Hypothesis
Replicate the currently best completed full method on A100. Keep d and all scientific parameters fixed to separate hardware changes from parameter changes.

## Method
Frozen official pi0.5 with learned noise policy, inference clip-first CBF, intervention-only cost, automatic lambda. Critic LN enabled and actor LN disabled, mean reward/cost TD targets.

## Settings
Seed7,5000 decisions,warmup1000,UTD20,sigma0.3,d1.208255305998498. Five L1 tasks trainIDs10–39; developmentL0/L1 IDs40–49; formalL0–2 IDs0–9,150 episodes. Paid gts-jli741-paid,inferno,nice0,A1001,6CPU,64GB,5h. Exact command `sbatch --parsable --output=reports/repair-A100-20261202/slurm-%j.out slurm/a100-method.sbatch`. Per-run configs/manifests and job receipts preserve exact source and checkpoint hashes. No prior policy state is copied; original H200 records remain intact.

## Results log

- PRELAUNCH: registered; only training/evaluation hardware changes scientifically. Local/W&B tables and GitHub records planned. Launch costs and job receipt follow validation.

## Summary
No A100 results yet.

## Interpretation
This is one matched-seed replication, not proof of a universal GPU effect or a ranking.

- 2026-12-02T11:53:26.936926-05:00: Submitted 16494308 (paid gpu-a100,inferno,nice0,5h,max2.51 dollars); same d/sigma/seed/splits and full method as repaired H200 B. Registration and manifest saved. W&B120672c663417f73.
