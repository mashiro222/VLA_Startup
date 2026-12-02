---
id: 2026-12-02-mean-target-formal-A
title: Formal150 evaluation of matched repaired lambda=0 control
status: completed
created: 2026-12-02
updated: 2026-12-02
hypothesis: Compare repaired A and B under identical architecture, TD targets, budget, state splits and seed, isolating the intervention objective after numerical stabilization.
key_metric: Formal150 SR, safe_SR, collision and common-sigma intervention cost
key_value: "Formal150 SR69.33%, safeSR68%; L0/L1/L2 SR84/80/44%"
baseline: Matched repaired B; existing H200 pi0.5+CBF
method: Use only the existing development selection rule after both100-episode grids finish; no test-driven checkpoint or seed selection; shared clip-first inference CBF.
tags: [H200, formal-evaluation, lambda-zero, matched-control]
code_commit: fb935f4a70c296db6514beaa724a9c390cfbc8b0
artifacts:
  checkpoint: /storage/scratch1/1/gliu386/VLA_Startup_critic_targets/runs/rss-critic-target-ln-A-20261202/checkpoints/decisions-05000.pt
  logs: runs/rss-critic-repair-formal-20261202-A
  report: reports/critic-target-A-20261202/formal
---

# Formal150 evaluation of matched repaired lambda=0 control

## Goal & Hypothesis
Compare repaired A and B under identical architecture, TD targets, budget, state splits and seed, isolating the intervention objective after numerical stabilization.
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
| Immutable configuration | `runs/rss-critic-repair-formal-20261202-A/config.json`, SHA `271c310b650a427e94f66623ff988a4aef4b45a28fffb1db2ec04df8634c1793`; source/checkpoint receipts in `runs/rss-critic-repair-formal-20261202-A/manifest.json` |
| State population | Formal5tasks×L0/L1/L2×initial0–9×repeat0=150; selected solely on development40–49 |
| Hardware | One H200,6CPU,64G; paid gts-jli741-paid, inferno,nice0; actual job IDs in timestamped log |
| Training settings | No training in this job; reuse the immutable development-selected source checkpoint |
| Learner |128×3 hidden MLP;10 critics;actor/alpha lr1e-4,critic lr3e-4;gamma/gamma_c0.999;tau0.005;alpha initial0.1,target entropy−16 |
| Cost / budget | sigma0.3; d1.208255305998498 (inactive in A); control costs averaged per decision; decision costs discounted over episode |
| Frozen source / launch | Exact command and hashes in `reports/critic-target-A-20261202/formal/`; failures/retries appended below |
| Throughput / utilisation | Measured timestamps, Slurm elapsed times and GPU snapshots retained with each run; startup and rollouts distinguished |

## Results log
<!-- APPEND-ONLY. Newest at the BOTTOM. Every line timestamped. Never edit or delete a past line;
     corrections are new lines. Log milestones, eval numbers WITH their breakdown, crashes+fixes,
     decisions. This is the audit trail. -->

- `YYYY-MM-DD HH:MM` started — <note: job id, node, initial loss>
-
- `2026-12-02 04:47` Registered before matched A development selection and before repaired B formal results. Source run rss-critic-target-ln-A-20261202: lambda_mode off, lambda exactly0, mean reward/cost TD targets, critic-only LN, sigma0.3, same seed7 and5000 decision budget. Select milestone2500 or5000 solely via predeclared L0/L1 init40–49 safeSR/SR/lowerCC/lowerintervention rule. Evaluate selected policy once on static5tasks×3levels×init0–9×repeat0=150, unchanged assets/seeds/K5/horizon300/stochastic deployment and common reporting sigma0.5. Same rss_selected_cbf_eval.py wrapper5949d5a as B, same execution audit. Planned paid/inferno/nice0,1H2006CPU64G90min,exclude node16,estimated max$2.12. Submit only after completed source development and selection verification; no new parameters or calibration.
- `2026-12-02 05:19` Source development completed before any repaired formal150 result. Candidate2500 SR69%,safe67%; candidate5000(actual5022) SR85%,safe85%,L0/L1 SR90/80%,CC6.25,common cost0.722709. Existing rule selects5000, policy SHAd8699794b3c515459f387869739ff8cbdd53cad1e7398a2875fda7776205d7d8. Freeze this selection and submit unchanged150-state protocol. Exclude node9 as well as16 following independently reproduced native CUDA/graphics failure; same H200 hardware model, runtime and scientific settings.
- `2026-12-02 05:25` Submitted16480209 paid/inferno/nice0 H2006CPU64G90min after verifying selected5000 checkpoint; now RUNNING atl1-1-03-019-2-0. ConfigSHA271c310b650a427e94f66623ff988a4aef4b45a28fffb1db2ec04df8634c1793. W&B a36e22b251e0822d. Full submission receipt saved in reports/critic-target-A-20261202/formal/submission.json.
- `2026-12-02 06:09` Completed16480209,0:0,33m47s,150/150 execution audit. SR69.33%,safeSR68%; L0/L1/L2 SR84/80/44%; common cost1.861806; collision-positive episodes8/150. Baseline102successes/98safe versus A104/102, small single-seed gaps. W&B finished and4-row summary/5-row task tables source-SHA verified. Completed records, CSVs and publication receipt archived. No formal-test-based tuning or reselection.

## Summary
<!-- The scannable headline. Update as key numbers land. Bold the best. -->

| Variant | Formal result | Notes | Status |
|---|---|---|---|
| This run |Formal150 SR69.33%, safeSR68%; L0/L1/L2 SR84/80/44%|Full execution audit passed|completed|
| pi0.5+CBF |SR68%,safeSR65.33%|Same150 states/seeds|completed|

## Interpretation
<!-- Filled as understanding forms. What the numbers mean, surprises, root causes, next steps.
     Keep it honest — a null/negative result recorded clearly is worth more than a buried one. -->
