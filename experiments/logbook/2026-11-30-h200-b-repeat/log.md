---
id: 2026-11-30-h200-b-repeat
title: Five method variants repeated entirely on PACE H200
status: done
created: 2026-11-30
updated: 2026-12-01
hypothesis: Repeating the frozen B protocol on H200 throughout measures sensitivity to the execution platform.
key_metric: final test safe_SR and SR
key_value: All five H200 repeats complete; B SR47.33/60.67/48%; A66.67%; fixedlambda0.1 60%
baseline: pi0.5 + CBF H200 SR 68.0%, safe_SR 65.3% (150 episodes)
method: Mode B intervention-only cost; automatic lambda sigma 0.2/0.3/0.5 plus fixed lambda0.1 and off-lambda A controls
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
- `2026-12-01 00:12` 2026-12-01: BEFORE LAUNCH, user adds fixed lambda0.1 and A lambda0+CBF as fresh all-H200 repeats, bringing total to five training/evaluation variants plus shared B calibration. Preserve corresponding frozen configurations, sigma0.5 and seed7, 5000 decisions, development100 per checkpoint and final150. No old checkpoints copied. Fixed/off lambda does not use d, so these two train-eval jobs have no calibration dependency. Same H200/inferno/nice0/1GPU/6CPU/64GiB/4h and gts-jli741 account. Existing UCR runs remain intact.
- `2026-12-01 00:18` 2026-12-01 00:17 EST: added C lambda0.1 job16411950 and A lambda0 job16411951; fresh configurations verified and checkpoints not copied. User specifies paid for all. Five pending training/eval jobs changed in place to gts-jli741-paid (scontrol needs explicit TimeLimit). Running free calibration16410398 could not change account; archived and cancelled after switching B dependencies to new paid calibration16412009. New calibration started00:16:59. Verified all six live jobs paid, H200, inferno, nice0. B jobs wait on16412009; A/C queue without dependencies. Allocation upper estimate21 GPU hours /29.68USD excluding superseded free attempt. Exact account balances withheld from GitHub.
- `2026-12-01 10:58` Read-only diagnostic: at decision5000, B sigma.2/.3/.5 cost-Q batch means are613.639/3684.962/1472.734 versus finite-horizon true cost bound58.26374 (cost<=1,60decisions,gamma_c=.999). This establishes value miscalibration, not its cause; lambda uses observed episode cost, not Q. Last10 actual training costs7.39279/.62649/.54002 versus d1.40359/1.20826/.870523; final lambdas2.72494/0/.224513. A costQ4069.212 is unused by actor. B.3 has130episodes,26/task,88/150 unique training task-state pairs; onlyL1 online transitions, no demos. Raw150 versus baseline: seed/assets/weights matched, raw99/150 and safe75/150 on RTX6000Ada vs CBF102/150 and safe98/150 on H200. L0 raw42/50 vsCBF39/50,5discordant pairs,all50CBF episodes zero intervention. Cross-platform difference cannot be attributed to CBF or proven GPU-only. Evidence and detailed workflow: reports/h200-repeat-20261201/TRAINING-DIAGNOSIS.md and training-controls-audit.json. No scientific changes or new jobs.
- `2026-12-01 11:25` Read-only table/curve audit: W&B baseline task table has 5 rows, summary has 4, episodes 150; results scalar panels are empty because these keys have summary only, not history. B-s030 cloud history has 81 Q/loss records matching local journal exactly across four metrics. Cost Q at decisions 2000/5000 is 92.09/3684.96 vs true finite-horizon upper bound 58.26; cost TD MSE rises 17.07 to 22532.18. Development SR 2500→5000 improves B-s020 28→63%, B-s030 46→62%, B-s050 45→63%, A 60→74%; this is not stable convergence and two dev points cannot establish a plateau. Verified actor and critic are nonlinear 128x3 ReLU MLPs, without hidden LayerNorm; DSRL Appendix B discusses LayerNorm stability. L1 goals all bowls, L2 Lemon plate and other tasks bowls. Full tables/plots/evidence at reports/h200-repeat-20261201/{TABLES.md,CURVE-REVIEW.md,training-curves.png,curve-verification.json}. No training source/config changes or new jobs.
- `2026-12-01 17:08` 17:07 EST: final C-lambda0.1 H200 retry completed150 tests: SR60%,safeSR46.67%,levels68/66/46%;selected2500 afterdev68% versus32% at5000. All five requested H200 repeat variants completed. Latest comparison reports/h200-completion-20261201/ALL-RESULTS.md; separately LN B-s030 training finished,test81/150; dedicated8h debug still pendingPriority.

## Summary

| Arm | Status | Test SR | Test safe_SR |
|---|---|---:|---:|
| B-s020, all H200 | Complete final150 | 47.33% | 46.67% |
| B-s030, all H200 | Complete final150 | 60.67% | 53.33% |
| B-s050, all H200 | Complete final150 | 48.00% | 44.67% |
| A, all H200 | Complete final150 | 66.67% | 58.00% |
| C fixed lambda0.1, all H200 | SIGABRT during warmup; retry16424947 pending | — | — |

## Interpretation

B variants do not outperform the H200 baseline (SR68.0%, safeSR65.33%). Common intervention cost decreases but so does success. A also reduces intervention and has higher SR than all B variants; these results do not yet isolate a benefit of the intervention-cost objective. All four selected the5000 checkpoint by the registered development rule. One training seed only.

- 2026-12-01T10:31:56.435664-05:00 — BEFORE RETRY: fixed lambda0.1 job16411950 ended with worker SIGABRT (-6; Slurm250), after one completed warmup episode and last progress50 decisions, before parameter updates; no checkpoint. Native failure cause is not yet established, no OOM evidence. Archive attempts/16411950 before retry. Repeat identical registered config/source/seed on paid H200, inferno/nice0,1GPU/6CPU/64GiB,4h (estimated upper charge5.65USD). Enable PYTHONFAULTHANDLER=1 only for diagnostic stack capture; no learning changes.

- 2026-12-01T10:31:56.435664-05:00 — Retry submitted and released as 16424947; paid/H200/inferno/nice0/4h verified.

- 2026-12-01 10:35 EST — Four final150 results verified from raw episode files and W&B: B sigma.2 SR47.33/safe46.67, sigma.3 60.67/53.33, sigma.5 48.00/44.67, A66.67/58.00 percent. Paired baseline seeds/assets and dev100 per candidate verified (600test+800dev). All selected5000. B budgets1.40359/1.20826/0.870523. Training final rates2.25/1.98/2.19/1.87 decisions/sec; displayed GPU samples22/42/30/16 percent are instantaneous and insufficient to diagnose sustained utilization. No QP failures in these tests. Original frozen protocol retained; results and diagnostics archived.

- 2026-12-01 10:38 EST — Calibration-only W&B sidecar had shown crashed despite Slurm0 and complete50 local episodes. Added a truthful completed terminal journal event, synchronized once online; tracking_sync_ok=true and terminal_event_seen=true. No result values changed. Four final evaluation W&B runs already finished and match local records.
