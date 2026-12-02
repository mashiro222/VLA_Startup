---
id: 2026-12-02-mean-target-formal-B
title: Formal150 evaluation of development-selected repaired B
status: completed
created: 2026-12-02
updated: 2026-12-02
hypothesis: The numerical critic repair improves held-out task performance; this evaluation checks generalization of the development-selected policy without further tuning.
key_metric: Formal150 SR, safe_SR, collision and common-sigma intervention cost
key_value: "Formal150 SR65.33%, safeSR64.67%; L0/L1/L2 SR78/76/42%"
baseline: H200 frozen pi0.5+CBF SR68.00%; original B SR60.67%
method: Fixed repaired B sigma0.3 automatic lambda checkpoint5058 actual decisions; same clip-first CBF, stochastic policy and per-episode seeds; evaluation only.
tags: [H200, formal-evaluation, critic-repair]
code_commit: 5949d5a162b3598308fad89e59315a6a3157e700
artifacts:
  checkpoint: runs/rss-critic-target-ln-debug-20261202/checkpoints/decisions-05000.pt
  logs: runs/rss-critic-repair-formal-20261202-B-s030/
  report: reports/critic-target-debug-20261202/formal-B/
---

# Formal150 evaluation of development-selected repaired B

## Goal & Hypothesis
The numerical critic repair improves held-out task performance; this evaluation checks generalization of the development-selected policy without further tuning.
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
<!-- Recorded ONCE, before launch. Enough to reproduce from this table alone.
     Immutable: if something changes mid-run, add a line to the Results log, don't rewrite here. -->

These fields transcribe the immutable04:25 prelaunch entry and04:36 submission receipt; the source config and selection remain unchanged.

| Item | Value |
|---|---|
| Immutable configuration | `runs/rss-critic-repair-formal-20261202-B-s030/config.json`, SHA `09b892d01c4a53d5e3edc3694035258f0a01e5d10799e71de706e4eebb38a663`; source/checkpoint receipts in `runs/rss-critic-repair-formal-20261202-B-s030/manifest.json` |
| State population | Formal5tasks×L0/L1/L2×initial0–9×repeat0=150; selected solely on development40–49 |
| Hardware | One H200,6CPU,64G; paid gts-jli741-paid, inferno,nice0; actual job IDs in timestamped log |
| Training settings | No training in this job; reuse the immutable development-selected source checkpoint |
| Learner |128×3 hidden MLP;10 critics;actor/alpha lr1e-4,critic lr3e-4;gamma/gamma_c0.999;tau0.005;alpha initial0.1,target entropy−16 |
| Cost / budget | sigma0.3; d1.208255305998498 (inactive in A); control costs averaged per decision; decision costs discounted over episode |
| Frozen source / launch | Exact command and hashes in `reports/critic-target-debug-20261202/formal-B/`; failures/retries appended below |
| Throughput / utilisation | Measured timestamps, Slurm elapsed times and GPU snapshots retained with each run; startup and rollouts distinguished |

## Results log
<!-- APPEND-ONLY. Newest at the BOTTOM. Every line timestamped. Never edit or delete a past line;
     corrections are new lines. Log milestones, eval numbers WITH their breakdown, crashes+fixes,
     decisions. This is the audit trail. -->

- `YYYY-MM-DD HH:MM` started — <note: job id, node, initial loss>
-
- `2026-12-02 04:25` Prelaunch: select ONLY from completed100-episode L0/L1 development grids (init40–49), existing rule safe_SR/SR/lowerCC/lowerintervention. Milestone2500(actual2547):SR61%,safe61%; milestone5000(actual5058):SR79%,safe78%,L084%,L174%; selection=5000. Locked policy SHA d8daa3e7422d107f03429e8a11cbaf2b516c736722d5cc60dbd88c5b138bbc33. Formal grid5tasks×3levels×initial states0–9×repeat0=150; all source seeds, horizon300,K5 and stochastic deployment retained. No training, recalibration, reselection, or seed tuning. Adapt validated selected-policy wrapper to force CBF on; audit each episode executed actions equal projected CBF actions and source checkpoint identity. Paid gts-jli741-paid,inferno,nice0,1H200,6CPU,64G,90min maximum,$2.12 estimated;exclude failed node16. Wrapper regression and actual reference validation will pass before submission.
- `2026-12-02 04:35` 04:37 EST: explicit in-allocation regression receipt verified: 2 tests passed in 2.34s, JUnit XML saved. Earlier step16475900.1 completed0 but did not retain pytest stdout after local client interruption; this verification used Slurm-managed output and does not duplicate a running step. Formal policy remains development-selected milestone5000, actual5058, SHA d8daa3e7422d107f03429e8a11cbaf2b516c736722d5cc60dbd88c5b138bbc33. New formal evaluation will retain allocation on worker errors and run regression checks again before model startup.
- `2026-12-02 04:37` Submitted job16478421 at09:36:24UTC (04:36:24EST), paid/inferno/nice0, one H200,6CPU64G90min, excludes node16. Eval code5949d5a; config SHA09b892d01c4a53d5e3edc3694035258f0a01e5d10799e71de706e4eebb38a663; selected policy unchanged. Prior entry typed04:37 but the logbook timestamp04:35 is authoritative for that regression verification. Original raw Slurm logs retain whitespace verbatim.
- `2026-12-02 05:08` Attempt1 on node9 passed2 regressions, full weight/config checks and completed one formal episode; native SIGABRT in Robosuite read_pixels during second episode. Exit250 retained allocation16478421; no requeue. Completed record preserved and partial episode unscored. Same node just completed LN control, so previous node16 exclusion was practical recovery, not a complete root-cause explanation. Investigating actual GPU identity/device mapping and CUDA/EGL interaction; no scientific parameter or checkpoint change.
- `2026-12-02 05:14` Independent registered Arena+tinyCUDA probe also SIGABRTs on assigned node9 GPU-c0239183-b7f8-10aa-11ef-b7e9c10a4235,PCI3b,driver615.71.09; matching graphics Xid31. Next controlled probe isolates CUDA arithmetic in a separate process while the existing no-CUDA Arena probe renders2x500 steps. Keep allocation16478421 only for diagnosis; formal worker is stopped. Submit unchanged formal run on another H200, excluding node9 andnode16, continuing only valid completed episodes. No actor/filter/simulator/backend/seed/config change; all first-attempt files archived.
- `2026-12-02 05:18` Separate-process CUDA probe16478421.3 initialized both CUDA and EGL, then made no reported progress beyond first rendered step for over2min. This is not a passing isolation workaround. Stop only that auxiliary step (not allocation), preserve log, and run the already registered no-CUDA rendering control2x500 with240s external timeout. No driver reset or other users processes touched.
- `2026-12-02 05:25` Node9 bounded controls complete: same-process CUDA probe failed250; separate-process CUDA/render stalled, terminated3m39; no-CUDA control passed1000steps19s. Released obsolete job16478421 by job ID after preserving evidence. Unchanged recovery16479942 now RUNNING on atl1-1-03-020-11-0; completed episode retained and incomplete episode retried with same seed. No scientific settings changed.
- `2026-12-02 06:09` Completed recovery16479942,0:0,39m05s,150/150 execution audit. SR65.33%,safeSR64.67%; L0/L1/L2 SR78/76/42%; common intervention cost1.251916 vs baseline1.803509 (30.6% lower), collision-positive episodes15 vs21. Paired successes98 vs102:76both,26baseline-only,22B-only,26bothfail. Repaired A104successes/102safe; B98/97, so no across-metric improvement. B training cost remains above d; no convergence claim. W&B finished and4-row summary/5-row task tables verified after delayed-cloud-summary retry. Full report reports/critic-target-debug-20261202/formal-comparison/README.md.

## Summary
<!-- The scannable headline. Update as key numbers land. Bold the best. -->

| Variant | Formal150 SR | Notes | Status |
|---------|----------------|-------|--------|
| **this run** | TBD | | running |
| pi0.5+CBF | 68.00% | Existing matched H200 baseline | done |

## Interpretation
<!-- Filled as understanding forms. What the numbers mean, surprises, root causes, next steps.
     Keep it honest — a null/negative result recorded clearly is worth more than a buried one. -->
