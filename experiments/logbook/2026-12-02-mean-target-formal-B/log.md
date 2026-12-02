---
id: 2026-12-02-mean-target-formal-B
title: Formal150 evaluation of development-selected repaired B
status: running
created: 2026-12-02
updated: 2026-12-02
hypothesis: The numerical critic repair improves held-out task performance; this evaluation checks generalization of the development-selected policy without further tuning.
key_metric: Formal150 SR, safe_SR, collision and common-sigma intervention cost
key_value: TBD             # the current headline number; update as it lands
baseline: H200 frozen pi0.5+CBF SR68.00%; original B SR60.67%
method: Fixed repaired B sigma0.3 automatic lambda checkpoint5058 actual decisions; same clip-first CBF, stochastic policy and per-episode seeds; evaluation only.
tags: [H200, formal-evaluation, critic-repair]
code_commit: <git sha or "dirty@sha">
artifacts:
  checkpoint: path/or/url
  logs: path/or/url
  report: path/or/url       # link to the experiment_report write-up once it exists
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
- `2026-12-02 04:25` Prelaunch: select ONLY from completed100-episode L0/L1 development grids (init40–49), existing rule safe_SR/SR/lowerCC/lowerintervention. Milestone2500(actual2547):SR61%,safe61%; milestone5000(actual5058):SR79%,safe78%,L084%,L174%; selection=5000. Locked policy SHA d8daa3e7422d107f03429e8a11cbaf2b516c736722d5cc60dbd88c5b138bbc33. Formal grid5tasks×3levels×initial states0–9×repeat0=150; all source seeds, horizon300,K5 and stochastic deployment retained. No training, recalibration, reselection, or seed tuning. Adapt validated selected-policy wrapper to force CBF on; audit each episode executed actions equal projected CBF actions and source checkpoint identity. Paid gts-jli741-paid,inferno,nice0,1H200,6CPU,64G,90min maximum,$2.12 estimated;exclude failed node16. Wrapper regression and actual reference validation will pass before submission.
- `2026-12-02 04:35` 04:37 EST: explicit in-allocation regression receipt verified: 2 tests passed in 2.34s, JUnit XML saved. Earlier step16475900.1 completed0 but did not retain pytest stdout after local client interruption; this verification used Slurm-managed output and does not duplicate a running step. Formal policy remains development-selected milestone5000, actual5058, SHA d8daa3e7422d107f03429e8a11cbaf2b516c736722d5cc60dbd88c5b138bbc33. New formal evaluation will retain allocation on worker errors and run regression checks again before model startup.
- `2026-12-02 04:37` Submitted job16478421 at09:36:24UTC (04:36:24EST), paid/inferno/nice0, one H200,6CPU64G90min, excludes node16. Eval code5949d5a; config SHA09b892d01c4a53d5e3edc3694035258f0a01e5d10799e71de706e4eebb38a663; selected policy unchanged. Prior entry typed04:37 but the logbook timestamp04:35 is authoritative for that regression verification. Original raw Slurm logs retain whitespace verbatim.

## Summary
<!-- The scannable headline. Update as key numbers land. Bold the best. -->

| Variant | {{key_metric}} | Notes | Status |
|---------|----------------|-------|--------|
| **this run** | TBD | | running |
| baseline | | | done |

## Interpretation
<!-- Filled as understanding forms. What the numbers mean, surprises, root causes, next steps.
     Keep it honest — a null/negative result recorded clearly is worth more than a buried one. -->
