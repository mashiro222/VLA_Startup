---
id: 2026-11-23-rss-official-default-reference
title: Native official-default pi05 L0 reference50
status: done
created: 2026-11-23
updated: 2026-11-23
hypothesis: Repeating the current public recipe through native transport and unchanged evaluator establishes a reference against earlier82percent and the self-reported90percent leaderboard value.
key_metric: L0 SR and CC,50 episodes with per-task counts
key_value: 43/50 (86.0%)
baseline: Earlier A100 official-loop audit41/50,per-task9,7,10,6,9
method: Native official JAX policy and WebsocketPolicyServer, native WebsocketClientPolicy and eval_vla_arena, passive logging only
code_commit: Arena babe582 plus exact source SHA256 in run manifest
artifacts:
  run: runs/rss-official-default-reference-20261123-001
  report: reports/rss-official-default-reference-20261123
---

# Native official-default L0 reference50

## Goal & Hypothesis

Measure the current public default recipe with native inference transport and unchanged official evaluator. The earlier official-loop audit on A100 already scored41/50 (82%), with per-task successes9,7,10,6,9; it used ArenaClient and observation-recording wrappers. This run uses H200 and native transport, so any difference cannot isolate one of those changes. It is not the first default-protocol test.

The public leaderboard links the same pi05 checkpoint and reports L0 SR90%, but historical counts/seeds/config are unpublished. Its upload process accepts locally measured JSON. This experiment is an **official-default reference**, not a claim to reproduce an undocumented historical run. No stopping or tuning at90%.

## Settings (registered before benchmark launch)

- Arena commit babe582ebffc82b979b77964a7e56417d02f63a4, official `openpi.yaml`; choose pi05 and the verified fresh checkpoint at pinned HF revision31bbab4bcdeee70c99797ef50c083d24f1def528.
- Native `eval_vla_arena`, `run_task`, `run_episode`, `WebsocketClientPolicy`, native `Policy`, and `WebsocketPolicyServer`.
- L0 StaticObstacles tasks0..4 in native order, ten trials of init0 each, one reused environment per task; NumPy seed7 once, native persistent JAX key0. No per-episode RNG override, probe, or warmup inference.
- K5, H10,10 flow steps,10 settling steps,300 control steps,20Hz; image224; all perturbation flags and safety flag false.
- Native first-success/first-failure video rule. Passive official log capture supplies episode and per-task SR/CC/counts. Logged infrastructure errors abort and never become policy failures.
- Checkpoint/source/task hashes verified before launch; actual imported module paths and package versions recorded. No partial resume because native RNG is continuous.
- Evaluator uses existing arena environment with MuJoCo3.5.0,robosuite1.5.1,NumPy1.26.4,Torch2.5.1+cpu; policy server uses JAX/JAXLIB0.5.3,Torch2.7.1. Published lock agrees with listed physics/NumPy/JAX versions but pins Torch2.7.1. Server environment has old MuJoCo2.3.7 and no robosuite, so cannot replace simulation environment.
- Native config resolution requires JAX/Flax dependencies absent from arena. CPU preflight tests appending server site-packages at the END of evaluator sys.path for missing packages only, preserving arena physics/Torch; evaluator-only JAX_PLATFORMS=cpu. No environment files/installations changed.
- GPU launch after existing250 finishes successfully and source review; existing authorized job16051488,H200,6CPU,2h step. Planned command: `srun --jobid=16051488 --overlap --exact --nodes=1 --ntasks=1 --cpus-per-task=6 --gres=gpu:1 --time=02:00:00 bash runs/rss-official-default-reference-20261123-001/launch.sh`.
- Estimated wall time15–30min including native dependency imports and50 episodes; revise from measured runtime.

## Results log

- 2026-11-23 ~18:40EST: Script prepared; four native-log regression tests pass, including exact50/task order, missing metrics rejection, infrastructure-error exclusion and partial/disagreeing task summary rejection. Benchmark not launched. Source review pending.
- 2026-11-23 18:41:33EST: One-CPU preflight started in existing job16051488, session92331, with CPU-only JAX. This performs imports and policy-target resolution only, no model loading/inference or simulator rollouts.

## Summary

Complete: 43/50 (86.0%), mean CC 0; detailed report at reports/rss-official-default-reference-20261123/report.md. Shared INDEX is maintained by parent.

- 2026-11-23T18:46:00.832930-05:00: Parent reviewed native source and approved freeze/serial launch after successful CPU preflight. Six tests pass in0.063s, including native t309→300steps (t310 rejected), infrastructure errors unscored, and rejection of shadowed/wrong-version evaluator NumPy/Torch/MuJoCo/robosuite. Strict path/version checks run again in actual evaluator. JAX/XLA flags set before child startup. No GPU reference started. User explicitly canceled external leaderboard submission; all work stays local on PACE.

- 2026-11-23T18:49:16.844187-05:00: CPU preflight failed before benchmark launch. Official config import loads transformers, which discovers fallback server torchvision against arena Torch2.5.1 and raises RuntimeError: operator torchvision::nms does not exist. Full preflight.log retained. No environment files changed and no score generated. Parent notified; isolated compatible torchvision overlay or a separate lock-matched Torch view is under review. Current250 evaluation remains active.

- 2026-11-23T18:52:51.956781-05:00: Recovery preflight2 registered: isolated torchvision0.20.1+cpu wheel from official CPU index, SHA256 a4153bcc9f6219596c65761aa00588704e91e3db91d911c251e614f6140ed047, extracted into .runtime/reference_torchvision0201_cpu_20261123. Official compatibility reference: https://pytorch.org/get-started/previous-versions/ lists Torch2.5.1 + torchvision0.20.1 CPU. No pip dependency resolution and no existing environment changes. Strict arena NumPy/Torch/MuJoCo/robosuite version/path checks retained; torchvision must import from the isolated overlay. Failed first preflight retained; new artifacts preflight2.py/sh/log/json. CPU-only target-resolution preflight starts next; benchmark remains unlaunched.

- 2026-11-23 ~18:54EST: preflight2 successfully imported native evaluator and resolved pi05 target with isolated torchvision, confirming the original nms conflict was removed. Its final provenance guard import failed because the standalone report-directory probe did not expose scripts/ on sys.path. This probe-only wiring error is preserved in preflight2.log; preflight3 adds scripts/ explicitly and repeats the same strict path/version gates. Native benchmark source already runs from scripts/. No scientific configuration or existing environment changed.

- 2026-11-23T18:56:52.688792-05:00: CPU preflight3 PASSED. Actual arena NumPy1.26.4/Torch2.5.1+cpu/MuJoCo3.5.0/robosuite1.5.1 paths preserved, isolated torchvision0.20.1+cpu verified. Eight regression tests pass. Immutable native001 prepared and all source hashes revalidated; manifest SHA256 79dc5d3251a7d0911e2df701bd83489a9c225c164d2c27f2eae07ca5585cbf21. Registering after250_waiter.py now: no GPU srun until prior250 finished exit0 after cleanup, complete250 summary and exact250 episode records. Existing allocation16051488,6CPU/1GPU,2h; command recorded in waiter-intent.json before launch. No concurrent GPU inference.

- 2026-11-23T18:58:04.905429-05:00: ACTUAL native reference start confirmed by started.json: job16051488 step39, atl1-1-03-020-18-0.pace.gatech.edu, 2026-11-23T18:57:12.197811-05:00. Prior250 finished exit0 at18:56:52; full17 checkpoint-file rehash and task/source integrity gates passed before native startup. Serial GPU launch, no overlap. Awaiting native policy server initialization.

- 2026-11-23T19:03:45.705027-05:00: Native server ready, checkpoint restore7.27s after shared-filesystem dependency imports. Actual native policy rng_key_data=[0,0], sample_kwargs={}, no warmup inferences or RNG overrides. Automatic checkpoint asset fallback selected the verified norm_stats.json. All11 recorded server modules match frozen source path/hash. Native evaluator has started imports.

- 2026-11-23T19:05:44.277854-05:00: First scored native episode complete: apple/init0/trial0, successTrue, 131 controlsteps, cost0.0, 48.64s including first compile/video. All11 server and9 evaluator imported module paths/hashes match; evaluator runtime verifies original arena NumPy/Torch/MuJoCo/robosuite and isolated torchvision paths with JAX_PLATFORMS=cpu. At this check 10/50 valid native episodes; no partial aggregate score.

- 2026-11-23T19:10:22.654085-05:00: COMPLETE native50 exit0: 43/50=86.0%, per-task 9/10, 7/10, 10/10, 7/10, 10/10; mean CC0, infrastructure errors0. All recorded imports matched, native RNGkey0/no warmup verified; all50 records agree with native JSON. Complete report/CSVs/videos index written. No historical90% reproduction claim and no external submission.

- 2026-11-23T19:11:48.843723-05:00: Slurm confirms step16051488.39 COMPLETED0:0, elapsed12:54. Supervisor duration12.60min; summed native episode execution335.29s. Post-completion read-only nvidia-smi with GPU visibility returned no compute processes; original allocation remains intact. The earlier CPU-only nvidia-smi could not see devices due to the step device allocation and is preserved separately; it was not a benchmark failure. Both experiment reports and own log summaries are complete; shared INDEX left for parent regeneration.
