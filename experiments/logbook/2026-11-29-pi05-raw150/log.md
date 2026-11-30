---
id: 2026-11-29-pi05-raw150
title: Matched raw pi0.5 static150 without applied CBF
status: running
created: 2026-11-29
updated: 2026-11-30
hypothesis: Measure the native frozen policy on exactly the same150 episode identities as the method sweep to separate the contribution of inference filtering and learned noise steering.
key_metric: SR/safe_SR/CC by task and level
key_value: TBD             # the current headline number; update as it lands
baseline: Paired with rss-method-20261129-baseline CBF control
method: Official frozen pi05 native Gaussian noise; no learned actor; no applied CBF; shadow QP diagnostic only.
tags: [rss, pi05, raw, static150, H200]
code_commit: <git sha or "dirty@sha">
artifacts:
  checkpoint: path/or/url
  logs: path/or/url
  report: path/or/url       # link to the experiment_report write-up once it exists
---

# Matched raw pi0.5 static150 without applied CBF

## Goal & Hypothesis
Measure the native frozen policy on exactly the same150 episode identities as the method sweep to separate the contribution of inference filtering and learned noise steering.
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
- `2026-11-29 19:03` Registered before submission: official pi05 weights unchanged; static5tasks xL0/L1/L2 xIDs0-9 xrepeat0=150, exact episode_seed identities paired with rss-method-20261129-baseline; native horizon10Gaussian/no learned actor; execute raw7D command with normal Arena controller clipping, no appliedCBF. ShadowQP diagnostics never applied and separately labelled. Same Arena commit/MuJoCo3.5.0/robosuite1.5.1, K5, horizon300,20Hz, images and normalization. H2001GPU/6CPU/64GiB, inferno/nice0,90min cap, accountgts-jli741-paid, maximum estimated2.12USD. Reuse frozen sweep eval/metrics via explicit raw-control wrapper; require executed-array==raw-array per episode. Config/source manifests and paired-episodes.json saved in runs/rss-method-20261129-raw150. Independent wrapper/pairing/execution tests running in existing allocation16349021. No other supplemental experiment authorized now.
- `2026-11-29 19:07` Submitted GPUjob16352340, H200/inferno/nice0/90min/6CPU/64GiB/accountgts-jli741-paid, no training dependency. Receipt reports/method-sweep-20261129/raw150-job.json records exact command. Focused compute-node tests passed4/4 (12deselected),255.65s including shared-filesystem import wait: raw-control enforcement, native-noise guard, paired150 config/seed population/referenceimmutability, and actual raw-vs-projected executed-cost behavior. All9 config/source manifests verified unchanged. No raw150 evaluation result yet.
- `2026-11-30 10:33` 2026-11-30 10:33 EST: job16352340 still PENDING with AssocGrpBillingMinutes, H200/inferno/nice0. No episodes or evaluation results yet. W&B initial configuration mirror succeeded at https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/598b26a41bba42df; terminal=false because run remains queued. No additional experiments submitted.

## Summary
<!-- The scannable headline. Update as key numbers land. Bold the best. -->

| Variant | {{key_metric}} | Notes | Status |
|---------|----------------|-------|--------|
| **this run** | TBD | | running |
| baseline | | | done |

## Interpretation
<!-- Filled as understanding forms. What the numbers mean, surprises, root causes, next steps.
     Keep it honest — a null/negative result recorded clearly is worth more than a buried one. -->

### Artifact paths

- Entrypoint: `scripts/rss_raw150_eval.py`; launcher: `slurm/rss-raw150.sbatch`.
- Run directory: `runs/rss-method-20261129-raw150/`; config/manifest/paired-episodes.json are frozen.
- Per-episode records, arrays and videos: `test/L*-t*-i*-r*/`.
- Final summary: `test/summary.json`, `comparison.json`, `execution-audit.json`.
- W&B uses the same cbf-dsrl project, separate run identity.
