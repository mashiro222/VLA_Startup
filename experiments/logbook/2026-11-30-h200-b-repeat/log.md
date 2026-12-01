---
id: 2026-11-30-h200-b-repeat
title: B sigma sweep repeated entirely on PACE H200
status: running
created: 2026-11-30
updated: 2026-12-01
hypothesis: Repeating the frozen B protocol on H200 throughout measures sensitivity to the execution platform.
key_metric: final test safe_SR and SR
key_value: Credits refreshed; H200 calibration running since00:01:52; three B jobs waiting for calibration
baseline: pi0.5 + CBF H200 SR 68.0%, safe_SR 65.3% (150 episodes)
method: Mode B intervention-only cost, automatic lambda, sigma 0.2/0.3/0.5
tags: rss,cbf,dsrl,h200,repeat
code_commit: ef7650c
artifacts: reports/h200-repeat-20261201/README.md
---

## Goal & Hypothesis

The user requests a fresh H200-only repetition of the three automatic-lambda B arms, including calibration, training, checkpoint selection and testing. Keep the existing UCR arms running for comparison. This is an execution-platform sensitivity check, not evidence that a difference is caused solely by GPU hardware: host software and trajectory stochasticity also matter.

## Method

Frozen pi0.5-Arena with a learned 32-dimensional initial-noise policy and inference-time CBF. Clip the nominal XYZ action before the box-constrained CBF QP. Learning cost measures only the additional correction. No collision cost. Automatic lambda starts at 0.01. No change to SAC or dual-update mathematics.

## Settings

- Fresh group: `rss-h200-repeat-20261201`; independent run directories and W&B IDs.
- Sigma arms: 0.2, 0.3, 0.5. Frozen scientific configurations copied from the corresponding registered 20261129 arms, with equality checks after excluding run identity, calibration source and hardware metadata. No checkpoint, outcome or prior calibration trace is copied.
- New shared calibration: H200, five L1 tasks, initial states 10–14, repeats 0/1 = 50 episodes. Each arm recomputes its own discounted cost at its sigma; d = half the mean. Existing controller action scale and filter parameters remain fixed, so this repeats cost-budget calibration rather than changing the controller model.
- Training: five L1 tasks, states 10–39; seed 7; 5000 decisions; warmup 1000; UTD 20; batch 256; replay 20000. No L2 training.
- Checkpoints: 2500/5000 decisions at the next episode boundary. Development: five tasks × L0/L1 × states 40–49 = 100 per checkpoint. Select by safe_SR, SR, lower collisions, lower correction, earlier milestone.
- Test: five tasks × L0/L1/L2 × states 0–9 × one fixed repeat = 150 episodes. Common reporting sigma 0.5.
- All phases: exactly one H200; `gpu-h200`, constraint `H200`, `inferno`, nice 0, 6 CPUs, 64 GiB. GPU driver identity checked at launch. Full frozen policy checkpoint hashes verified within each GPU phase.
- Account: `gts-jli741` free allocation, pending actual December credit refresh. Scheduled no earlier than 2026-12-01 00:00 America/New_York. Credit refresh time is not assumed to be guaranteed.
- Time requests: calibration 1 hour, then three independent 4-hour train + development + final-test jobs, each dependent only on successful calibration.
- Registration command: `/usr/bin/python3 scripts/prepare_h200_repeat.py`.
- Submission command and exact Slurm arguments: `scripts/submit_h200_repeat.py`; receipts in `reports/h200-repeat-20261201/jobs.json`.
- Launch script: `slurm/rss-h200-repeat.sbatch`; its SHA256 is pinned in each new manifest. Existing scientific source manifests are verified and preserved.
- Outputs: original JSON/NPZ/checkpoints and local tracking journal in each new run; W&B project `cbf-dsrl`, separate group; small configs/manifests/status receipts mirrored to GitHub.

## Results log

- 2026-11-30 23:34 EST — Existing sweep: 5/9 arms complete; UCR 12589/12590/12591/12592 pending Priority. No B training outcome yet. PACE quota: free balance $4.51, reserved $4.35, available $0.16; paid balance $29.48, reserved $28.90, available $0.58. Old PACE duplicate jobs remain user-held.
- 2026-11-30 — Registered goal and settings before submission. The complete protocol remains unchanged apart from execution-platform restriction and fresh run identities/calibration.
- 2026-11-30 23:41 EST — Cost estimator reports current H200 billing weight 52381 and $1.41324/GPU-hour: calibration 1 hour plus 3×4 hours costs at most approximately $18.37 against gts-jli741. Fresh registrations passed source/config/catalog/asset hash verification and scientific configuration equality checks. Four new W&B IDs; no previous outcomes or checkpoints copied.
- 2026-11-30 23:42 EST — Submitted calibration 16410398, then B sigma 0.2/0.3/0.5 as 16410399/16410400/16410401. The optional scontrol partition-repin returned an invalid-time-limit error; inspection showed PACE already registered only H200 (the same partition listed twice). Submission helper now verifies the unique partition set and avoids an unnecessary update. No training was affected. All four validated and released; inferno/nice0, H200 constraint, midnight earliest start, dependencies correct.
- 2026-11-30 23:43 EST — Live state: calibration BeginTime, all three B jobs Dependency; no user holds. December credit refresh remains unconfirmed. UCR 12589–12592 still Priority; global UCR queue has 26 pending entries including 6 user-held entries. Existing runs preserved.
- `2026-12-01 00:09` 2026-12-01 00:08 EST: December credit refresh verified with pace-quota; sufficient credit for submitted H200 repeat. Exact balances are not exported. Calibration16410398 running since00:01:52 on actual NVIDIA H200 atl1-1-03-020-18-0. Full checkpoint hashes passed; preflight approximately300s, server launch00:06:58, no completed episodes at check. W&B authenticated and creating new run. Three B jobs16410399-16410401 pending Dependency; no resubmission required.

## Summary

| Arm | Status | Test SR | Test safe_SR |
|---|---|---:|---:|
| B sigma 0.2, all H200 | 16410399, dependency on calibration | — | — |
| B sigma 0.3, all H200 | 16410400, dependency on calibration | — | — |
| B sigma 0.5, all H200 | 16410401, dependency on calibration | — | — |

## Interpretation

No new outcomes. Compare paired final episode identities and common-scale intervention metrics after completion. Training throughput, utilization and actual GPU provenance must be inspected when jobs begin.
