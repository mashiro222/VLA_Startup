---
id: 2026-11-26-rss-smoke-checkpoint-eval
title: Paired150 evaluation of the313-decision ModeB smoke checkpoint
status: done
created: 2026-11-26
updated: 2026-11-26
hypothesis: Assess initial learned-noise behavior against raw and CBF-only controls; improvement is not assumed.
key_metric: SR and safe SR,150 distinct episodes per arm
key_value: base_raw:SR0.6600,safeSR0.5000,CC39.3733; base_cbf:SR0.6800,safeSR0.6600,CC18.2533; learned_cbf:SR0.4133,safeSR0.3800,CC4.1067
baseline: official pi05 raw and official pi05 plus CBF
method: Frozen pi05 with ModeB learned initial noise and CBF; intervention-only constrained SAC; automatic lambda from original training
code_commit: dirty@a051451d1eb9c5f21f652748f9a89bf145c8b5ec
tags: [pi05, cbf, modeB, evaluation, smoke, routine150]
artifacts:
  run: /storage/scratch1/1/gliu386/VLA_Startup/runs/rss-smoke-checkpoint-eval-20261126-001
  checkpoint: /storage/scratch1/1/gliu386/VLA_Startup/runs/rss-dsrl-smoke-20261123-004/checkpoints/latest.pt
  manifest: /storage/scratch1/1/gliu386/VLA_Startup/runs/rss-smoke-checkpoint-eval-20261126-001/manifest.json
  report: /storage/scratch1/1/gliu386/VLA_Startup/runs/rss-smoke-checkpoint-eval-20261126-001/report.md
---

# Preliminary checkpoint evaluation

## Goal & Hypothesis
The user requests an evaluation of the existing method checkpoint before deciding further experiments. Measure task success, collision-free success and CBF interventions against two paired controls. This is a smoke-training artifact, not a converged-policy result; no minimum improvement is assumed.

## Method
Evaluate raw official pi05, official pi05+CBF, and deterministic learned-noise pi05+CBF. The base stays frozen. The checkpoint used ModeB, intervention-only cost with collision weight0, and automatic Lagrange updates. This job runs inference only; it does not train or recalibrate.

## Settings

| Item | Frozen value |
|---|---|
| Population | Static obstacles,5 tasks x3 levels x10 distinct states40–49,150/arm,450 total |
| Pairing | Same episode identities/seeds/physics/K5 and physical GPU, interleaved arms |
| Training provenance | L1 apple only,8 episodes,313 decisions; warmup256,UTD20,batch256,seed7 |
| Checkpoint SHA256 | 6c91b143742ffca315f5f1998c48d4b0f2f2a853b1d5aa83d616f8b7aa7adea7 |
| Training config SHA256 | 64e4f92266d12708c74ea2a82cd062c72cf973e2741f77e50c338daa8c9d2974 |
| Evaluation config SHA256 | 3a06685c0446050d07ed13caaaab5d4563b4a70bc4eb96c4c08c9168d15fe928 |
| Plan SHA256 | 3ba68a6d77c92ee5342027586c192ffcab0fc4bbf78b6067ed12c1f786c8d638 |
| Source identity | Full per-file SHA256 manifest; original implementation verified unchanged |
| pi05 revision | 31bbab4bcdeee70c99797ef50c083d24f1def528 |
| Runtime | Arena commit babe582ebffc82b979b77964a7e56417d02f63a4,MuJoCo3.5.0,robosuite1.5.1; existing CUDA learner overlay |
| Rollout | H10,K5,10 flow steps,300 control steps,10 settle steps,20Hz,render256,policy224 |
| CBF | gamma0.3,gripper radius0.05m,margin0.01m,action scale0.011192421322018087m |
| Cost | sigma0.0022384842644036173m,gamma_c0.999,budget1.0344309182628988; all inherited unchanged |
| Budget provenance |0.5 times one L1 apple init0 CBF calibration episode; not a calibrated multi-task budget |
| Hardware request |1GPU,6CPU,64GB,4h,inferno;A100/H100/H200/L40S,first available |
| Account / cost | gts-jli741-paid;H200 upper bound $5.65 at $1.41324/GPU-hour; estimator run before submission |
| Launch command | `sbatch --parsable --output=/storage/scratch1/1/gliu386/VLA_Startup/runs/rss-smoke-checkpoint-eval-20261126-001/slurm-%j.out slurm/rss-checkpoint-eval.sbatch /storage/scratch1/1/gliu386/VLA_Startup/runs/rss-smoke-checkpoint-eval-20261126-001` |
| Completion gate | Exactly450 valid records; no partial-population aggregate; checkpoint/source/asset/protocol hashes checked |
| Offline artifacts | Every episode atomic JSON+trace;45 videos;progress throughput/GPU telemetry;automatic final comparison/report/logbook update |
| Verification |8 stdlib coverage/provenance rejection tests passed; bash syntax passed; prepare+validate passed |

## Results log

- `2026-11-26T11:53:18.862098-05:00` Prepared and validated before submission. Actual GPU feature/checkpoint boundary probe will run before scoring. No evaluation score yet.
- `2026-11-26 11:53` Submitted Slurm16184813:1GPU,6CPU,64GB,4h,inferno,gts-jli741-paid. Independent of laptop/SSH; scoring/summary/log update automatic.8 focused tests passed; checkpoint and input hashes validated.
- `2026-11-26 12:03` Evaluation incomplete; no full450 score; inspect /storage/scratch1/1/gliu386/VLA_Startup/runs/rss-smoke-checkpoint-eval-20261126-001/infrastructure-error.json
- `2026-11-26 16:18` Job16184813 FAILED after9m01s on H100 atl1-1-03-010-1-0; zero scored episodes. JAX cuInit CUDA_ERROR_NO_DEVICE before loading weights; Slurm NVML Not Supported starts in prolog. Exact root cause unconfirmed. Recovery prepared in run002: all scientific config/episode/source/checkpoint hashes identical; exclude this node and add90s stdlib CUDA driver preflight in unchanged server environment. Same1GPU/6CPU/64GB/4h paid request. Launcher hashes and exact command saved in retry-launch.json.
- `2026-11-26 16:19` Evaluation incomplete; no full450 score; inspect /storage/scratch1/1/gliu386/VLA_Startup/runs/rss-smoke-checkpoint-eval-20261126-002/infrastructure-error.json
- `2026-11-26 16:19` Retry submitted as16192173. Cost estimator before launch:paid account gts-jli741-paid,4h H200 ceiling$5.65 at$1.41324/GPU-hour. Frozen450 evaluation and checkpoint unchanged. Success/failure, GPU preflight and summary logs persist automatically; no result yet.
- `2026-11-26 16:21` Retry16192173 FAILED in6s on same H100 node; zero episodes. Driver preflight cuInit=100 CUDA_ERROR_NO_DEVICE confirms failure without JAX/model loading. Scheduler ExcNodeList omitted explicitly requested bad node and instead listed L40S nodes; exact rewriting source unconfirmed. Prepare run003 with identical scientific manifests and launcher. Submit held; preserve scheduler exclusion list, union failed node, verify then release. Same paid account and4h ceiling$5.65.
- `2026-11-26 16:23` Latest recovery16192201 submitted held. Captured scheduler actual exclusions, preserved all8 scheduler-excluded L40S nodes, added failed H100 atl1-1-03-010-1-0 using scontrol, verified held exclusion and GPU feature constraint, released, and verified exclusion still present afterward. PENDING; no scored episodes. Receipts:scheduler-held.txt,scheduler-exclusion-verified.txt,scheduler-released.txt in run003.
- `2026-11-26 16:44` Early throughput (includes startup probe; ETA excludes queue): {"partial_progress_only": true, "complete": false, "completed": 3, "expected": 450, "elapsed_seconds": 243.22056857601274, "episodes_per_minute": 0.7400689878074408, "eta_seconds": 36239.8647178259, "last_episode": [0, 0, 40, 0], "last_arm": "learned_cbf", "gpu": "0 %, 9766 MiB"}
- `2026-11-26 16:50` Early throughput (includes startup probe; ETA excludes queue): {"partial_progress_only": true, "complete": false, "completed": 30, "expected": 450, "elapsed_seconds": 584.2124424010399, "episodes_per_minute": 3.0810709758289736, "eta_seconds": 8178.974193614558, "last_episode": [0, 3, 40, 0], "last_arm": "learned_cbf", "gpu": "0 %, 9766 MiB"}
- `2026-11-26 18:19` Complete450/450. base_raw:SR0.6600,safeSR0.5000,CC39.3733; base_cbf:SR0.6800,safeSR0.6600,CC18.2533; learned_cbf:SR0.4133,safeSR0.3800,CC4.1067. Only313 training decisions on L1 apple; not a converged method result. /storage/scratch1/1/gliu386/VLA_Startup/runs/rss-smoke-checkpoint-eval-20261126-003/report.md
- `2026-11-26 23:45` Parent audit PASS450/450: source/config/assets/checkpoint/GPU/episode identities verified; aggregate regenerated exactly in original episode order. Raw99/150=66%,safe75/150=50%;CBF102/150=68%,safe99/150=66%;learned62/150=41.33%,safe57/150=38%. Learned vsCBF SR -26.67pp,safeSR -28pp;interventionfrequency5.11%to2.85%,meanCC18.253to4.107. Lower intervention/collision burden is accompanied by substantially worse task completion, not an efficacy improvement. Checkpoint only313decisions,58actorupdates,1160criticupdates,8appleL1episodes. Formaltraining unlaunched. H200 job16192201 completed1h49m15s;Stella dynamicL1/L2 pending. Initial parent checker changed floating reduction order(max3.55e-15); restoring original order yields exact equality, no result changes.

## Summary

| Arm | N | SR | Safe SR | Status |
|---|---:|---:|---:|---|
| raw |150|66.0%|50.0%|done|
| base+CBF |150|68.0%|66.0%|done|
| learned+CBF |150|41.3%|38.0%|done|

## Interpretation

Completed result: the early learned policy performs worse than CBF-only in both task success and safe success. Intervention and mean CC fall, but this does not establish improved safe task completion. It received only58actor updates and is not a converged-method test.
Only task0 was used for short training; other four tasks measure transfer. States40–49 are excluded from noise-policy training, but repeated validation use does not constitute a blind final test. Original base training-state overlap is unknown. Raw-arm intervention metrics are counterfactual. No formal-method efficacy claim is supported before this result or by short training alone.
