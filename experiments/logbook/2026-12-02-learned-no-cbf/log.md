---
id: 2026-12-02-learned-no-cbf
title: B sigma0.3 selected policy without inference CBF
status: running
created: 2026-12-02
updated: 2026-12-02
hypothesis: Determine whether training with intervention cost improves unfiltered task success and safety versus raw pi0.5, and how much this learned policy depends on the inference filter.
key_metric: SR, safe SR, collision, per-level paired outcomes
key_value: TBD             # the current headline number; update as it lands
baseline: H200 raw pi0.5 SR64%; B with CBF SR60.67%
method: Same selected original no-LayerNorm B sigma0.3 automatic-lambda actor; disable only applied inference CBF; preserve episode seeds and sampling.
tags: [h200, ablation, no-cbf]
code_commit: <git sha or "dirty@sha">
artifacts:
  checkpoint: path/or/url
  logs: path/or/url
  report: path/or/url       # link to the experiment_report write-up once it exists
---

# B sigma0.3 selected policy without inference CBF

## Goal & Hypothesis
Determine whether training with intervention cost improves unfiltered task success and safety versus raw pi0.5, and how much this learned policy depends on the inference filter.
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
- `2026-12-02 00:13` Prelaunch: H200 paid/inferno/nice0, 90min limit, same150 static tests (5tasks x 3levels x IDs0-9); stochastic actor seeded per episode; selected decisions-05000.pt SHA38fa53162e64174746ed50e0a4df6013aeb9b1c298267ac54801c6955d1616dc. No training, calibration, or checkpoint reselection. Shadow QP diagnostic only; applied intervention zero by construction, not evidence of safer proposals. CPU validation gates GPU launch. Script: scripts/rss_learned_nocbf_eval.py; launcher: slurm/rss-learned-nocbf.sbatch.
- `2026-12-02 00:18` Submitted H200 eval16471291 after CPU validation16471289; both paid/inferno/nice0, eval90min/$2.12 upper bound. Implementation d555312. CPU running00:17EST. User explicitly requested continuous active debugging for about8h; persistent goal active until approximately08:15EST, with live inspection rather than report-only automation. No-CBF outputs pending.
- `2026-12-02 00:22` 4 no-CBF/raw execution regressions passed in112.92s; prepared config validated. H20016471291 now pendingPriority. Debug replay preflight separately passed24 tests and exact5012-transition resume matching; updated retained-allocation H200 retry16471464. Reports synced with corrected receipts; no new success result yet.
- `2026-12-02 00:36` Job16471291 started on H200 node atl1-1-02-012-23-0 at00:31EST. At00:33:40 GPU4MiB/0% during Python server imports; live server process observed cl_sync_io_wait. Startup phase, not episode throughput; continue checking readiness before treating as stalled. No formal result yet; config/checkpoint/grid unchanged.
- `2026-12-02 00:52` 00:51EST: first50 L0 episodes complete38/50=76%, exact per-initial-state agreement with SAME learned B+CBF checkpoint for seed,SR,steps,CC,policy identity. This confirms expected L0 control invariance for this ablation; no partial ranking or test tuning.55/150 total complete. Steady episode wall time observed5–13s (earlier mean7.34s); remaining wall estimate about20–30min including environment resets. H200 memory10197MiB/143771MiB and utilization68% at sampled probe. W&B online recovery confirmed at run2560b3b36ceceee2; canonical journal preserved.
- `2026-12-02 01:16` COMPLETED: H200 job16471291 exit0 in41m58s; all150 episodes, execution audit passed, exact same selected checkpoint and paired assets/seeds. SR L0/L1/L2=76/54/34%, overall54.67%, safeSR42.67%, collision episodes37/150. Same B with CBF60.67% SR and17 collisions: nine CBF-only successes, zero no-CBF-only successes. All50 L0 success/steps identical. Original raw pi0.5 SR64%, safeSR51.33%. W&B2560b3b36ceceee2 online mirrored terminal_event_seen=true. Complete reproducible snapshot/tables: reports/overnight-20261202/learned-no-cbf-comparison/. Single training seed; no new selection or test tuning.

## Summary
<!-- The scannable headline. Update as key numbers land. Bold the best. -->

| Variant | {{key_metric}} | Notes | Status |
|---------|----------------|-------|--------|
| **this run** | TBD | | running |
| baseline | | | done |

## Interpretation
<!-- Filled as understanding forms. What the numbers mean, surprises, root causes, next steps.
     Keep it honest — a null/negative result recorded clearly is worth more than a buried one. -->
