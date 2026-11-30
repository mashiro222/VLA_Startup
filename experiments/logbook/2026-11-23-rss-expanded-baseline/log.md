---
id: 2026-11-23-rss-expanded-baseline
title: Fresh official pi05 checkpoint on all250 L0 initial states
status: done
created: 2026-11-23
updated: 2026-11-28
hypothesis: The earlier12/15 L0 result may reflect small state coverage and stochastic variation; a fresh verified checkpoint and full250-state census will determine whether the observed deficit persists.
key_metric: L0 raw-policy success rate with per-task counts and Wilson95% intervals
key_value: 195/250 (78.0%); Wilson95 72.5–82.7%
baseline: paired diagnostic12/15 for K5 on initial states0,1,2
method: Frozen official pi05 raw inference; no CBF, no noise-policy adaptation, no training
tags: [pi05, arena, baseline, provenance, full-state]
code_commit: a051451 plus exact source SHA256 in run manifest
artifacts:
  run: runs/rss-baseline-l0-fresh250-20261123-001
  report: reports/rss-expanded-baseline-20261123
  provenance: reports/pi05-checkpoint-provenance-20261123/provenance.json
---

# Fresh official pi05 checkpoint, full L0 state census

## Goal & Hypothesis

Measure the released pi05 checkpoint across every distinct initial state of the five L0 StaticObstacles tasks. The previous paired diagnostic had only15 L0 episodes per K and achieved12/15. This run tests whether that result persists with broader state coverage after an independently downloaded, verified official snapshot. A score below90% is a measured outcome, not an execution failure.

## Method

Frozen official JAX pi05 factory and unchanged upstream episode loop; raw actions execute without CBF or learned noise. A standalone recorder reuses the previously audited observation, controller, trace, and error checks. Fresh checkpoint provenance must pass before preparation and launch. The model path is explicitly overridden in the standalone process and recorded before loading. No original checkpoint or frozen source is edited.

## Settings

- Arena revision: babe582ebffc82b979b77964a7e56417d02f63a4.
- Model: VLA-Arena/pi05-vla-arena-finetuned, revision31bbab4bcdeee70c99797ef50c083d24f1def528, config pi05_vla_arena.
- Fresh path: .runtime/checkpoints/pi05_vla_arena-official-redownload-20261123; each file content hash rechecked on allocation before loading.
- Coverage: L0, tasks0..4, each initial state0..49 once =250 episodes. Verify50 finite and unique state payloads per task before launch and again at runtime.
- Sampling: exact seeds from reports/rss-pilot-20261123/full-evaluation-episodes.csv; Python/NumPy/Torch/environment reset per episode; JAX key [0,seed] with returned-key continuation per inference. Tasks interleaved by initial-state index.
- Temporal: H10, K5, default10 flow steps,20Hz,300 control steps plus10 settle steps;224×224 official camera preprocessing.
- Artifacts: atomic record and trace for every episode; first success and first failure video per task. All250 required before final scoring. Infrastructure errors are separate and never counted as task failures.
- Summary: overall and five per-task success/failure counts, descriptive Wilson95% confidence intervals, timeout counts, full failure identities, trace/video links. The fixed state census with one policy seed per state does not measure repeated-seed uncertainty.
- Existing allocation:16051488, node atl1-1-03-020-18-0, H200, account gts-jli741; step uses1 task,6CPU,1GPU within the already authorized8CPU/64GB allocation. Allocation ends23:11EST. No new allocation requested.
- Planned command (after verification and preparation): `srun --jobid=16051488 --overlap --exact --nodes=1 --ntasks=1 --cpus-per-task=6 --gres=gpu:1 --time=03:00:00 bash runs/rss-baseline-l0-fresh250-20261123-001/launch.sh`.
- Launch environment explicitly sets SLURM_SUBMIT_DIR to the repository, PYTHONPATH=src, PYTHONUNBUFFERED=1.
- Initial runtime estimate:50–70min after verification, based on prior K5 mean8.03s/episode plus startup/shared-filesystem overhead. Replace with measured live rate and GPU utilization after launch.

## Results log

- 2026-11-23 17:42EST: Before launch, inspected prior complete60-episode diagnostic. Three L0/K5 failures were300-step timeouts: mango init2; onion init0 and1. All had zero collision cost and maximum adapter-state discrepancy4.44e-16; no infrastructure or image-equality failures were scored. K1 andK5 each12/15 L0, with different failure identities, so this does not isolate a checkpoint defect.
- 2026-11-23 17:45EST: Existing allocation confirmed RUNNING with5h26min left; GPU idle0%/0MiB. Fresh HF verification is pending with the independent provenance worker. Expanded evaluator preparation and fail-closed coverage tests are in progress. Shared logbook INDEX is left for the parent to regenerate to avoid concurrent rewrites.

- `2026-11-28 13:30 EST` Focused retrospective comparison of completed250 L0 records: pi05 195/250 versus Stella190/250; both-success147,pi05-only48,Stella-only43,both-fail12. Task counts pi05[43,34,43,29,46],Stella[43,44,49,21,33]. Episode completion/IDs/seeds/prompts checked. Native Stella K8 versus commonK5 and simulator differences remain unresolved; no general ranking or exact leaderboard reproduction claimed. Analysis: reports/baseline-confidence-20261128.md. No new GPU run launched.

## Summary

| Run | Coverage | Successes | Status |
|---|---|---|---|
| Previous paired K5 L0 | five tasks × three states |12/15| complete diagnostic |
| Fresh official full L0 | five tasks ×50 states | 195/250 (78.0%) | complete, all integrity gates passed |

## Interpretation

Complete: 195/250 (78.0%), all55 failures were300-step timeouts, collision cost0. This unique-state protocol differs from the upstream YAML default of ten repeats of the first state and from any paper table whose suites or protocol have not been matched.

- 2026-11-23T17:48:25.727983-05:00: Four focused stdlib tests passed in0.007s using python -S -B: exact250 coverage/formal seeds; incomplete/duplicate/error scoring refusal; known Wilson interval; failed/wrong-path/wrong-revision provenance rejection. Ordinary Python site startup stalled on shared filesystem; -S avoided it. No model-runtime settings were changed.

- 2026-11-23T17:53:17.008013-05:00: Before freezing, hardened provenance to exact17 inference paths plus independent official-file inventory and official digest/size comparison. Added non-scored replay of preserved original input/RNG before the250 episodes; identical original/fresh bytes require exactly equal10x7 actions and continuation RNG. Added actual imported module path/SHA256 records on policy/evaluator startup without importing alternate implementations. Four tests pass. CPU-only preparation waiter started inside16051488 with1CPU/session94167; it waits for passed fresh provenance before writing immutable run and performs no inference.

- 2026-11-23T18:04:56.423403-05:00: Provenance worker reports13/17files and8,569,738,549bytes original=fresh=official at18:03:22EST; final receipt remains closed. Its remote publisher continues in step17 despite local tool session143. Independent sacct confirmed step17 RUNNING; this worker sent no termination signals. CPU preparation is step18, fully loaded and waiting.

- 2026-11-23T18:08:24.711004-05:00: Fresh provenance completed 17/17 files, 12,439,994,645 bytes, original=fresh=official; receipt SHA256 cea19e73e0c26c7e56a6417acb3b493541f5d336d6648e3c0b131a94998f8a9e. First preparation failed before writing a run because receipt has official_digest but no git_blob_sha1 field. Validator now independently computes Git blob hashes from the small local files against official_files; no integrity condition relaxed. Five regression tests pass (0.017s), including corruption rejection. Preparation retried inside existing allocation, CPU session88078, log prepare-final.log.

- 2026-11-23T18:09:25.268205-05:00: Prepared immutable fresh250 manifest d15000fa9472c220decc2c30f85cc701d109d1b4cd833f86ebaa50c1a213f6a7 with all250 unique state payloads verified (50/task). Launching existing allocation with6CPU/1GPU: `srun --jobid=16051488 --overlap --exact --nodes=1 --ntasks=1 --cpus-per-task=6 --gres=gpu:1 --time=03:00:00 bash runs/rss-baseline-l0-fresh250-20261123-001/launch.sh`. Runtime rehashes17 checkpoint files, records imported module hashes, and requires same-input action/RNG equality before scored episodes.

- 2026-11-23T18:14:39.942032-05:00: Step27 started18:09:32, existing H200 allocation,6CPU. Runtime full17-file rehash and all250 state payload verification passed18:09:49. Server PID786325 targets fresh snapshot and matching norm. At18:13 it was alive in cl_sync_io_wait reading torch/_refs/special/__pycache__/__init__.cpython-311.pyc; GPU0MiB/0%. This is startup shared-filesystem latency, not an inference failure; no episode has been scored yet.

- 2026-11-23T18:17:06.763939-05:00: User clarified to continue without pausing. No stop or signal was sent. Purpose is complete L0 five-task×50-state performance measurement; checkpoint corruption is already excluded. Same-input probe remains a loading-consistency check. Server import still progressing slowly through Lustre; if startup ultimately fails, preserve artifacts and recover with hash-verified node-local identical dependencies rather than repeated shared-path restarts.

- 2026-11-23T18:20:48.690807-05:00: Server became ready18:18:53. Model restore took7.27s; earlier delay was dependency import I/O. All10 actual imported server module file paths/hashes match frozen sources. Automatic and checkpoint-explicit norm arrays are exactly equal; norm SHA256493863de57fd3bf73359be2c4f75128e652e35c304e941986ad55f4d26dce514. Actual JAX model H10/actionwidth32/pi05, default10 samplingsteps, quantile normalization. Evaluator process has started importing its simulation dependencies.

- 2026-11-23T18:22:09.121018-05:00: Clean-load real-observation probe passed: original/fresh10×7 actions exactly equal, max difference0, next RNG equal. Probe is unscored. Both actual evaluator imports (official evaluator and image_tools) match frozen source paths/hashes. Evaluation entered first environment construction. Runtime: numpy1.26.4, torch2.5.1+cpu, mujoco3.5.0, robosuite1.5.1, EGL.

- 2026-11-23T18:23:50.230258-05:00: First scored episode completed18:22:18EST, L0-t0-i000-K5: success,122controlsteps/25inferences,cost0; image adapter exact, maximum state diagnostic difference4.44e-16. Initial-state hash matches manifest. At18:23:05,7/250 valid outcomes and0infrastructure errors. Full250 evaluation continues; no partial benchmark score.

- 2026-11-23T18:28:43.611419-05:00: Progress50/250 at18:28:19, exactly10 states/task, no infrastructure errors. Recent20 mean6.43s/episode. Live GPU sample18:23:27:43% utilization,9343MiB,278.86W. Remaining estimate22–30min; no partial benchmark score.

- 2026-11-23T18:48:17.651948-05:00: Progress182/250; no infrastructure errors. Updated current Summary status while preserving historical entries. Native default50 is prepared separately and will run only after complete250 success, under the same existing allocation.

- 2026-11-23T18:57:10.646564-05:00: COMPLETE250/250, step27 exit0. Overall195/250=78.0%, Wilson95%72.5%–82.7%; per-task successes t0=43/50, t1=34/50, t2=43/50, t3=29/50, t4=46/50. Failures55, horizon timeouts55, infrastructure errors0; image mismatches0; max state delta8.88e-16; all temporal/state/source gates passed. Results and every failure trace indexed in reports/rss-expanded-baseline-20261123/report.md and CSVs. No90% threshold was applied.
