---
id: 2026-11-28-stellavla-static-k8
title: StellaVLA static K8 versus completed common-protocol K5
status: failed
created: 2026-11-28
updated: 2026-11-29
hypothesis: Native eight-action execution changes static task success relative to the prior five-action common protocol on the same750 initial states.
key_metric: Per-level paired task SR, safe SR and mean Arena CC
key_value: Incomplete254/750; onlyL1 complete200/250=80%; no full K8 result
baseline: Stella commonK5 static750, SR76.0/78.8/74.0percent at L0/L1/L2
method: Frozen released Stella checkpoint with context demos; execution prefixK8; no training or CBF
tags: [stellavla, static, K8, K5, paired, rss]
code_commit: Arena babe582; Stella e5634b3; exact shared and new source SHA256s in plan
artifacts:
  logs: runs/stellavla-static-k8-20261128-001
  report: runs/stellavla-static-k8-20261128-001/report.md
  checkpoint: .runtime/checkpoints/stellavla/vla-arena/checkpoints/steps_30000_pytorch_model.pt
---

# Stella static K8 evaluation

## Goal & Hypothesis
Test whether the executed action prefix explains part of Stella's common-protocol performance gap. Compare all750 static identities with the prior K5 evaluation. GPU model is intentionally not fixed at the user's request; it remains a potential confound, so a small score difference cannot establish a pure K effect.

## Method
Reuse the unchanged `stellavla_full_eval.rollout` function with protocol.replan_steps=8. No model-weight, input-processing, simulator, horizon, task, seed, demonstration or scoring change. New supervision and aggregation code records actual K8 call counts, rejects stale/incomplete records, and compares initial-state payload hashes against K5. Previously completed K5 qualification is reused; no separate new K8 smoke result is claimed.

## Settings

| Item | Frozen value |
|---|---|
| Run | runs/stellavla-static-k8-20261128-001 |
| Plan SHA256 | c1a649db2119523406c28eae3d02a1781510c47f151b4da513e809ec6a14e093 |
| Reference plan SHA256 | a4082108c392e3ed1367cff19c357f64fb5bcf77c5211c737353faa3703b7ecc |
| Coverage | static only; L0/L1/L2 x5tasks x50distinct init IDs0..49=750; same full episode dictionaries and seeds as K5 |
| Simulator | Arena babe582; MuJoCo3.5.0; robosuite1.5.1 |
| Policy | Released Arena steps30000; H8,K8; min_max; context demosON; noCBF |
| Controls | 20Hz,300scored+10settle;256px front/wrist; fresh environment/episode |
| Compute | array0-2%3; each1GPU8CPU64GB03:00:00; inferno; gts-jli741-paid |
| Eligible GPU | A100,H100,H200,L40S; no preferred model. V100/Turing lack native BF16; Blackwell unsupported by the unchanged torch2.6.0+cu124 runtime. |
| Operational exclusion | atl1-1-03-010-1-0 previously failed CUDA initialization; actual scheduler exclusions checked while held and after release |
| Launch | sbatch --parsable --hold slurm/stellavla-k8-static.sbatch; preserve scheduler exclusions then release; afterany CPU finalizer |
| Aggregate | sbatch --parsable --dependency=afterany:ARRAY_JOB_ID slurm/stellavla-k8-summary.sbatch |
| Outputs | atomic episode JSONs,traces,first model inputs,15initial-state0videos,worker GPU/runtime/progress,complete750 summary and paired report |
| W&B | Disabled; local immutable manifests and records are authoritative; no W&B link exists |
| Cost ceiling | full3x3h: L40S$3.10,A100$4.51,H100$8.54,H200$12.72; CPU finalizer$0.0014; actual elapsed billed |

## Results log

- `2026-11-28T15:03:53.169712-05:00` PRELAUNCH: user authorized static750 K8 with prior settings and flexible GPU. Nine pure-stdlib design/coverage/cache/execution tests passed; shell and Python syntax checks passed. Original frozen K5 sources unchanged. Cost helper does not parse partition lists; used four explicit partition overrides with the same script/account/resources. No GPU job submitted at this entry.
- `2026-11-28 15:04` SUBMITTED array16297940,shards0/1/2,each250staticepisodes; aggregate16297941 afterany. Held submission preserved scheduler exclusions and added knownfailednode; verified before and after release. Flexible compatibleGPU; frozen plan unchanged.
- `2026-11-28 15:09` STARTED all3shards onH200. Array16297940_0/_1/_2 assigned distinct nodes; CUDA one-device probes and asset preflights passed for all3. Model servers loading; no final K8 result yet. Hardware was scheduler-selected, not fixed; priorK5 static usedH100.
- `2026-11-28 15:16` Startup diagnostic: all three H200 CUDA/asset preflights passed; model startup still pending at roughly 10 minutes, no episodes yet. Read-only inspection of worker 16297946 showed cl_sync_io_wait and read_bytes rising from 6674202624 at 15:13:49 to 7740268544 at 15:15:24, so shared-filesystem reads were progressing. No evaluation exception observed. Two editable presentation tables, PDF, CSVs, notes and validated previews saved in presentations/2026-11-28-baseline-update.
- `2026-11-28 15:44` Aggregation failed;750 completion is unconfirmed. See run aggregation-failed.json. No partial full-suite score.
- `2026-11-29 14:28` 2026-11-29 reconciliation: existing254/750 records pass plan identity, K8 call-count, safe-success and paired initial-state payload checks. Only L1 complete:200/250=80%;L0 has3records,L2 has1. Aggregation failed incomplete coverage. K5 L1 was197/250 onH100 versus K8 H200; no pureK causal claim. User now prioritizes method experiments and accepts baseline protocol; this incomplete run is not a method-training gate. Evidence:reports/method-experiment-decisions-20261129/stella-k8-partial.json.
- `2026-11-29 14:34` Status diagnosis 2026-11-29: Slurm accounting confirms array shards 0 and 2 FAILED at 2026-11-28 15:19 EST (batch ExitCode 250:0); shard 1 COMPLETED at 15:43 EST. Worker receipts record evaluation client returncode -6 (SIGABRT) for both failed shards and 0 for shard 1. No Python traceback or explicit abort cause found in failed-shard stdout/server logs; native abort origin remains undetermined. This is not a time-limit expiry, pending job, or continuing evaluation. Current user queue is empty and no retry is active. Valid completion remains L0 3/250, L1 250/250 (200 successes), L2 1/250; 496 episodes missing. No new run submitted during this read-only diagnosis.

## Summary

As of2026-11-29, aggregation failed because only254/750 episodes completed. Existing records passed plan/seed/K8-call/safe-success/state-payload checks. L1 complete200/250=80%; L0 only3, L2 only1. No full-suite score. PriorK5 L1 was197/250 onH100;K8 usedH200. Baseline protocol is accepted for further method work by user decision; this run is no longer a method-training prerequisite.

## Interpretation
Pending. Success-rate improvement, degradation and no clear change are all reportable outcomes; no score-based seed or initial-state selection.
