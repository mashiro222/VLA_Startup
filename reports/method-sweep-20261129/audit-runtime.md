# Runtime / multi-stage prelaunch audit — 2026-11-29

Scope: experiment-audit-robot-learning phases 6b and 7, read-only inspection of the v2 pipeline, runtime isolation, hardware, provenance and past measured resource usage. No new GPU job, simulator rollout, or ML import was performed by this auditor. Parent is implementing the sweep concurrently; findings describe the inspected code before those fixes, not a post-fix certificate.

## Verdict

The frozen-model server and environment runtime already completed a 450-episode H200 run. The proposed one-allocation calibration → online RL → evaluation sequence is feasible. Before the new eight-job sweep is prepared, its new entry point must enforce H200 and provenance, override the inherited disabled W&B environment, and remove unnecessary per-training-run full baseline evaluations. This audit does not certify new long-training results or reopen the accepted baseline reproduction question.

## Confirmed configuration and stage agreement

| Boundary | Evidence inspected | Finding |
|---|---|---|
| Frozen VLA | `src/cbf_dsrl/server.py:build_policy` | JAX pi05, action horizon 10, internal width 32, output 10×7; explicit checkpoint normalization is compared elementwise with automatic resolution and its SHA256 checked. Original official `Policy.infer` is used. |
| Normalization | `config/cbf_static/experiment.yaml`, historical `checkpoint-eval-preflight.json` | `assets/VLA_Arena_L0_L_lerobot_openpi/VLA_Arena/norm_stats.json`; historical hash `493863de57fd3bf73359be2c4f75128e652e35c304e941986ad55f4d26dce514`. |
| Frozen feature input | server metadata + learner env | 6152 frozen observable feature values plus remaining control budget = 6153 learner inputs; no simulator obstacle coordinates passed to actor. |
| Noise | `noise_chunk` + worker | 32-dimensional bounded noise repeated along 10 action positions; worker executes up to 5 actual actions before replan. |
| Server runtime | package metadata / source files | JAX/JAXlib 0.5.3; CUDA only; no JAX preallocation; deterministic XLA and cuBLAS settings. |
| Learner runtime | `.runtime/dsrl_gpu_deps/overlay.json` + symlink destinations | Worker must prepend GPU overlay. Overlay Torch is 2.7.1+cu126; underlying arena environment Torch is 2.5.1+cpu. Package-metadata discovery alone can report CPU distribution despite importing overlay Torch: record `torch.__version__` and `torch.__file__` on the compute node. |
| Simulator | dist-info files | MuJoCo 3.5.0, robosuite 1.5.1, accepted configuration. |
| Arena / assets | `upstream_check`, catalog validation | Requires pinned `babe582ebffc82b979b77964a7e56417d02f63a4`, clean tracked upstream tree, and task BDDL/initial-state hashes. |
| EGL | runtime env + installed robosuite renderer | `MUJOCO_GL=egl`, `PYOPENGL_PLATFORM=egl`; v2 removes hard-coded `MUJOCO_EGL_DEVICE_ID`. Installed renderer consumes `CUDA_VISIBLE_DEVICES`. Do not force physical GPU zero on shared nodes. |
| Policy liveness | server `audit` RPC | Checks same supplied noise + different RNG equivalence, changing noise changes actions, official-vs-RPC parity, finite/deterministic features and prompt responsiveness. Failure raises. One-observation audit is not a task competence guarantee. |
| Resume | v2 learner checkpoint/save/load | Stores actor/critics/targets/optimizers/alpha/lambda, replay and RNG; version 2; runner checks config, effective learner config, budget, feature schema. Episode-boundary restart intentionally replays any progress after last saved checkpoint. |
| Evaluation completeness | `eval_group`, `require_record` | Expected count and per-episode identity/provenance checks precede full summary; completed episode JSON is written after compressed trace. Do not substitute partial summaries for full-suite results. |

## Concrete prelaunch work

1. **H200 enforcement and allocation probe.** Inspected `run_job` only checks Slurm presence and `torch.cuda.is_available`; `gpu_snapshot` reports utilization/memory for `nvidia-smi` devices, not allocated CUDA device identity. Require a Slurm H200 partition/constraint and, inside the allocation, exactly one CUDA-visible GPU whose name contains H200. Record name, UUID where available, driver, Slurm GPU fields, CUDA_VISIBLE_DEVICES, Torch/JAX versions and device names. `reports/evaluation-status-20261126/cuda_probe.py` is the proven lightweight CUDA driver probe; add expected-name enforcement to the new launch path. A same-model H200 requirement does not imply same physical GPU or identical floating-point trajectories.
2. **Full official weight identity.** Inspected v2 `validate` checks weight file existence and size, not contents. The successful `scripts/rss_checkpoint_eval.py:run_job` hashes all official shards on the allocated node. Reuse that guard for each new job; keep heavy 12.44 GB reads on compute nodes. This is provenance protection, not a new baseline-reproduction experiment.
3. **Source snapshot.** Inspected v2 source manifest hashes new and historical Python packages plus adapter/transport/runtime, but still hashes `slurm/rss-dsrl.sbatch`, whose command invokes OLD `cbf_dsrl.runner` and A100/default account. Do not use that launcher. Add the actual new H200 launcher, tracking code, preflight and preparation/sweep driver to source provenance before preparing all runs. Editing any hashed source after preparation will intentionally stop queued jobs.
4. **W&B environment.** `arena_startup.runtime.environment()` unconditionally sets `WANDB_MODE=disabled`. A shell export alone will be overwritten. v2 worker environment or tracker must set the agreed mode explicitly after the base environment is built; model server can remain disabled. Preserve local metrics regardless of online tracking availability.
5. **Per-job stage scope.** Inspected worker still performs calibration + raw150 + CBF150 + train + learned150. With one dedicated baseline job, each trained branch should perform its needed calibration/diagnostics + training + learned150, avoiding 300 duplicate pre-training evaluation episodes. Baseline-only path must bypass learner construction and positive-budget constraints.
6. **Record package and GPU checks in completed artifacts.** The historical evaluation worker checks exact simulator versions; v2 currently lacks those runtime assertions. Add them at worker startup before calibration. Store hardware identity at run level and reference it in stage/episode outputs, including resumed workers.

## Measured resource evidence and projections

Historical evidence: `runs/rss-smoke-checkpoint-eval-20261126-003/` and `runs/rss-dsrl-smoke-20261123-004/`. These use the previous cost/initial-state protocol; timings are planning evidence only, not v2 performance measurements.

| Item | Measured evidence | Planning implication |
|---|---|---|
| H200 full paired eval | Job 16192201, 450/450 episodes, exit 0; start 1795728646.4770775, finish 1795735191.295044 = **6544.82 s / 109.08 min** including startup/reset/other overhead | One 150-episode arm projected roughly 30–45 min, dependent on trajectory length and startup. |
| Base+CBF active episode time | 150 episodes, total 1315.35 s, 26,876 executed steps | ~8.77 s active per episode; excludes startup/reset overhead. |
| Learned active episode time | 150 episodes, total 1893.81 s, 36,641 executed steps | ~12.63 s active per episode; worse policy can run longer. |
| Old short training | 313 decisions / 8 Apple-L1 episodes; only 58 actor updates and 1160 critic updates | Do not extrapolate its 2.82 decisions/s average as a fully warmed-up 5k training rate; most of it was warmup. |
| Old GPU memory snapshot | At decision300, 12,065 MiB used out of 143,771 MiB, reported utilization61% | One H200 comfortably fits this observed model/learner footprint; new long-run peak remains unmeasured. |
| Replay plan | 20,000 × (2×6153 +32 +3) float32 = **941.54 MiB** arrays, calculated | 64 GiB host allocation has ample replay headroom relative to this array estimate; checkpoint loading/copying adds overhead. |

Proposed allocation: 1 H200, 6 CPUs, 64 GiB host memory per job. A trained branch with 50 calibration episodes + 5k decisions + 150 final eval episodes is provisionally **1.5–3 hours**; reserve **4 hours or more** for initial sweep jobs rather than old 2-hour script. This estimate is low-confidence because no comparable 5k/UTD20 multi-task run exists yet. Report an updated ETA after a few hundred post-warmup decisions. Baseline-only 150 episodes is provisionally 30–45 minutes plus optional calibration/diagnostics. Queue wait is separate and unestimated.

## Not checked / needs runtime evidence

- No new allocation, actual CUDA/Torch/JAX import, EGL creation or v2 rollout was performed in this audit. Existing 29 CPU tests do not substitute for the in-job runtime gate.
- Parent's concurrent final code changes and new Slurm script require a final review/test before submission.
- No new successful/failing rollout videos were generated. This is a narrow runtime audit, not a complete image/data audit; historical videos are available in the 450-episode evaluation directory. New stage videos should be retained by normal evaluation logging.
- New 5k-run peak host/GPU memory, post-warmup throughput, and cross-H200-driver repeatability remain unmeasured.
- The accepted reference evaluation and baseline settings remain fixed by user decision; no leaderboard-reproduction gate is reintroduced.
