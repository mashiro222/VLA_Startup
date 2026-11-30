---
id: 2026-11-30-isye-hardware-preflight
title: ISyE authenticated connection and GPU hardware preflight
status: done
created: 2026-11-30
updated: 2026-11-30
hypothesis: The authorized ISyE HTCondor account can allocate a compatible GPU and expose shared project storage, CUDA driver and EGL libraries for later experiment migration; this probe does not measure policy performance.
key_metric: Hardware preflight exit code
key_value: PASS; RTX A6000 48GB; exit0;2s
baseline: TBD
method: Infrastructure only; no model, policy training, or evaluation
tags: [infrastructure, isye, htcondor]
code_commit: a051451d1eb9c5f21f652748f9a89bf145c8b5ec
artifacts:
  checkpoint: path/or/url
  logs: path/or/url
  report: path/or/url       # link to the experiment_report write-up once it exists
---

# ISyE authenticated connection and GPU hardware preflight

## Goal & Hypothesis
Verify that the authorized ISyE account can submit a GPU job and that the execution node exposes shared project files, Python, CUDA and EGL. This is an infrastructure gate for experiment migration; it makes no policy-performance claim.

## Method
One short HTCondor hardware probe. No model loading, simulation, training, evaluation, or baseline comparison.

## Settings

| Item | Value |
|---|---|
| Scheduler | HTCondor23.10.28, submit via isye-compute01 |
| Resources requested | 1GPU with capability>=8.0 and VRAM>=30000MiB;2CPUs;4GiBRAM |
| Bound | Worker timeout180s; scheduler removal after300s running |
| Priority | 0; no email notification |
| Launch | `condor_submit -terse /home/gliu386/2026/rss-cbf-dsrl/infra/gpu-preflight.submit` |
| Input identity | Exact script and submit hashes in timestamped preflight records below |
| Throughput / utilization | Not applicable to training; hardware inspection only; total execution2s |

## Results log
<!-- APPEND-ONLY. Newest at the BOTTOM. Every line timestamped. Never edit or delete a past line;
     corrections are new lines. Log milestones, eval numbers WITH their breakdown, crashes+fixes,
     decisions. This is the audit trail. -->

- `YYYY-MM-DD HH:MM` started — <note: job id, node, initial loss>
-
- `2026-11-30 11:45` PRELAUNCH: 1 GPU, capability>=8.0, VRAM>=30000MiB; 2 CPUs,4GiB RAM; timeout180s, scheduler removal after300s running; priority0; no email notifications. Runtime checks: nvidia-smi, shared home, Python3.11.13, libcuda/libEGL loading. Exact launch: condor_submit -terse /home/gliu386/2026/rss-cbf-dsrl/infra/gpu-preflight.submit via isye-compute01. Local immutable input files in reports/migration-isye-20261130; no existing experiment configuration or PACE job modified.
- `2026-11-30 11:47` SUBMITTED: HTCondor103114.0 on isye-compute01 (actual isye-hps0401), receipt103114.0 - 103114.0. Dry-run requirements verified: Linux8+, x86_64, one matched GPU capability>=8 and memory>=30000MiB; shared filesystem domain=isye.gatech.edu. ScriptSHA256=63a77a207dae638a5139d8709b977a2d7ecef9ceb41d322c03540f6a7caf02c8; submitSHA256=128dd1ab20ce41fae1ef735c9301b5de9e5f7724285e2b153474839a033c8b27. No model inference or scientific evaluation in this probe.
- `2026-11-30 11:49` PASS:103114.0 allocated RTX A6000 48GB on isye-hpc0460 immediately at11:47:26EST; finished2s later,exit0. Shared home visible, Python3.11.13,glibc2.28,driver535.104.12,CUDA/EGL/GL loadable. Peak process RSS3700KB; no GPU computation beyond hardware inspection, so training throughput/utilization ETA not applicable. No model inference validated. Source, receipts and stdout/stderr/event logs archived in reports/migration-isye-20261130.

## Summary

| Check | Result |
|---|---|
| Job | 103114.0, completed, exit0 |
| Allocation | RTX A6000 48GB on isye-hpc0460 |
| Timing | 2026-11-30 11:47:26–11:47:28 EST |
| Libraries | libcuda,libEGL,libGL loadable |
| Shared project files | Visible on execution node |
| Software | Python3.11.13;glibc2.28;NVIDIA535.104.12 |

## Interpretation
ISyE authentication, submission, GPU allocation and basic graphics/driver libraries work. Next gate is deploying the pinned model/runtime and validating actual inference, simulator rollout and checkpoint reload. Successful library loading alone does not establish those capabilities. The allocation was released after the probe.

Artifacts: `reports/migration-isye-20261130/README.md`, `connection-preflight.json`, `gpu-preflight.103114.0.out`, `gpu-preflight.103114.0.err`, and `gpu-preflight.103114.events.log` in the PACE project.
