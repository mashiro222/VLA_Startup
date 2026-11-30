# RSS pilot: baseline protocol audit and paired diagnostic

Date: 2026-11-23. Scope: experiment-audit-robot-learning phases 4, 5 and 7, with controller, image and normalization boundary checks. Status: implementation and CPU plumbing tests complete; the new GPU diagnostic has not yet produced experiment evidence in this report.

## Visual context and evidence limits

These are **previous official-policy L0 evaluation clips**, not the new paired diagnostic and not training data:

- [Apple success, previous run](../../runs/arena-baseline-official-20261119-001/rollouts/openpi/2026_11_19/2026_11_19-16_19_35--episode=1--success=True--level=0--task=pick_the_apple_and_place_it_on_the_plate.mp4)
- [Apple failure, previous run](../../runs/arena-baseline-official-20261119-001/rollouts/openpi/2026_11_19/2026_11_19-16_19_35--episode=9--success=False--level=0--task=pick_the_apple_and_place_it_on_the_plate.mp4)

Their existence and prior artifact checks are verified; this subaudit did not independently classify their visual failure modes. New clips will be stored per episode as `episodes/L*-t*-i*-K*/video.mp4`, selecting the first success and first failure for each level/task/K. They show the official evaluator's 224 × 224 image after rotation and resize, at the actual 20 Hz control rate. Raw and policy-input front/wrist images are also preserved in each trace. Training clips and training-vs-evaluation distribution comparisons are **not available from this subaudit**; those audit gates remain unresolved.

## Frozen identity and actual protocol

| Field | Existing official audit | New paired diagnostic |
|---|---|---|
| Checkpoint | `pi05_vla_arena`, HF revision `31bbab4bcdeee70c99797ef50c083d24f1def528` | Same; every declared weight-file SHA256 recomputed on allocated node |
| Arena | `babe582ebffc82b979b77964a7e56417d02f63a4` | Same; 175 relevant source/data files frozen by default preparation |
| Suite/levels | Static obstacles L0 | Static obstacles L0 and L1 |
| Task/state coverage | Five tasks, init0 repeated ten times | Five tasks, init0/1/2, one paired seed each |
| Model horizon / environment action width | H=10, internal width 32, output width 7 | Same; H=10 × 7 checked at every inference |
| Executed actions before replanning | K=5 | K=1 and K=5 |
| Control / episode length | 20 Hz; 10 settling + at most 300 task steps | Same, with actual controller checked |
| Policy factory / transforms | Official | Same official factory; only explicit RNG wire wrapper added |
| NumPy / environment RNG | NumPy seed7 once; environment reused within each task | Python/NumPy/Torch/environment reseeded identically before both arms; fresh environment each episode |
| Policy RNG | JAX key(0), continuous across all episodes | Per-pair key `[0, hash(seed, level, task, init)]`; explicit returned-key continuation within each episode |
| Episode loop | Official `run_task` and `run_episode` | Official `run_episode` unchanged; external paired task/state enumeration |
| Success / cost | Official `is_success_done` and timeout cost; `safety=False` | Same; no CBF or training in this diagnostic |

The new protocol is a controlled **K diagnostic**, not an exact reproduction of the paper or the previous current-default YAML run. K is excluded from all environment and policy seed derivation. Alternating arm order reduces warm/cold execution alignment. Fresh environments also make episode resume independent of past simulator state.

## Structured findings

| Phase / verdict | What was checked and found | Evidence | Confidence |
|---|---|---|---|
| 4 / verified eval ordering | Inference consumes current observation and actions are then executed; no eval-side temporal inversion found. New trace stores state-before/action/state-after for every control step. | Official `evaluator.py:514–541`; synthetic integration test verifies the recorded state transition ordering. | High for loop ordering, not evidence of training alignment |
| 4 / verified protocol difference | Model predicts H=10; official YAML and prior CBF rollout execute K=5. K=1 is a deliberate treatment to test feedback frequency, not a discovered loading bug. Both arms remain 20 Hz. | Official evaluation YAML; `config/cbf_static/experiment.yaml`; upstream `run_episode`; existing `policy-audit.json`. | High |
| 4 / verified settling | Both existing CBF rollout and official loop send ten zero-pose/open-gripper dummy actions, then permit 300 task actions. | `src/cbf_static/rollout.py:39–42,64`; official `evaluator.py:475–492`. | High |
| 4 / unresolved training seam | Dataset action/observation timestamp alignment, data recording rate, chunk padding at episode boundaries and multicamera recording sync were not established here. | No training samples inspected in this scope. | Skip, not pass |
| 5 / confirmed confound in historical comparison | Previous 82% uses state0 × ten stochastic repetitions; old C0 78.6% uses 50 initial states × two repeats per task. RNG reset and environment lifetime also differ. The difference cannot identify a repaired defect. | Previous official `config.json`, `manifest.json`, `episodes.json`; old CBF rollout and `config/cbf_static/experiment.yaml`. | High |
| 5 / explicit paired design | New 60-episode design has 30 matched pairs, balanced across K, levels and tasks. First initial-state hash, first complete policy-input hash and first full predicted-action-chunk hash must agree within every pair. | `make_episodes`, `check_pair`, `run_one` in new script; broken-pair tests. | High for implemented design; actual paired gate awaits GPU |
| 5 / limited precision | Only three pairs per task/level and one stochastic seed per initial state; large changes can guide the pilot, but final claims require expanded state coverage and repeated seeds. No aggregate task exclusion is performed. | Prepared episode list. | High |
| 5 / unresolved item qualification | No pretraining task-ID intersection or training-action autocorrelation is available in this subaudit. No held-out/generalization claim is justified. Per-task scores are mandatory in the output. | No pretraining index audited here. | Skip, not pass |
| 7 / confirmed upstream error hazard, guarded | Upstream `run_episode` catches exceptions and returns `success=False`; scoring that return alone can turn infrastructure errors into failed tasks. New wrapper detects upstream `Episode error:` logs, records an unscored error and exits nonzero. | Official `evaluator.py:563–569`; `EpisodeErrors`; negative test. | High |
| 7 / guarded partial results | Atomic episode records are published only after traces and selected videos close. Completion requires exact manifest coverage and valid pair checks; corrupt traces or missing records refuse summary. | `load_records`, `complete_summary`; missing/duplicate/extra/error/corrupt fixtures. | High |
| 7 / limited trust gate | Existing official-policy audit completed 41/50 = 82%, zero cost. It validates that this eval path runs a known checkpoint, but is not exact published-number reproduction and does not certify training. | Prior `summary.json`, `verification.json`, `policy-audit.json`, run manifest. | High for recorded outcome; published reproduction unresolved |
| Boundary / previously measured input agreement | Prior audit recorded 1,459 matching inference inputs: 2,918 camera comparisons, state maximum absolute difference 0. New wrapper rechecks exact front/wrist/state equality on every query. | Prior verification; adapter and upstream preprocessing; `ObservedClient.infer`. | High for prior checked sample and static implementation |
| Boundary / previously measured normalization agreement | Prior automatic checkpoint fallback stats equal explicitly selected official stats; quantile normalization is enabled. New server recomputes equality and refuses mismatch before serving. | Prior `policy-audit.json`; `_resolve_policy_norm_stats`; new `serve`. | High for prior run; new runtime gate awaits GPU |
| Boundary / controller audit | Existing and new evaluators use Arena's same default Panda controller. New runtime requires OSC delta, achieved-goal update, input translation bounds ±1, output translation bounds ±0.05 m, 20 Hz; records rotation bounds and reference frame. | Arena `env_wrapper.py`; existing `Scene` assertions; new `controller_audit`. | High for code; actual new episode check awaits GPU |

No checkpoint bug has been established by these findings. The K comparison may explain a performance difference, but it cannot prove that other code paths or the training seam are correct.

## Artifacts and error behavior

`manifest.json` freezes checkpoint identity, config, source hashes, selected BDDL/init files, all episode IDs and the RNG protocol. `checkpoint-verification.json` records recomputed content hashes of all checkpoint files on the allocated node. `started.json`, `policy-audit.json` and `evaluation-runtime.json` record job/device, actual library versions, sampling signature, normalization decision, resolved data roots and selected rendering environment variables.

Each `episode.json` includes task/state/K/seed, success, cost, steps, termination, inference count, first-input/first-chunk hashes, controller settings and action/state/chunk distributions (`min/p01/p50/p99/max`). `trace.npz` contains actual executed actions, state-before/state-after, inference states, complete predicted chunks, RNG inputs, inference time, and initial raw/post-transform camera frames. These distributions are **evaluation-only**; they must not be described as a training/evaluation match.

`progress.json` reports coverage only, never a partial score. `summary.json` exists only for a complete run with matched pairs, and contains per-task/level/K, per-level/K and per-K scores plus paired success/cost differences. A stopped job can resume the same prepared manifest: completed records are validated and incomplete episodes restart from their recorded seed. The run directory must have only one active writer; no concurrent workers are supported.

The official runtime, image transformations, transport and policy factory are reused. These gates inspect what is actually loaded and sent. They do not replace a GPU rollout inspection, simulator-to-training camera geometry check, or sample-level training data audit.

## Validation and launch

Seven CPU tests passed on 2026-11-23 using the existing Arena isolated Python and `runtime_env()`. Tests include negative cases for incomplete/duplicate/error coverage, unequal pair seeds/inputs/actions, nonfinite distributions, intercepted evaluator exceptions, explicit RNG restart after unrelated requests, and trace corruption. The integration test calls the real upstream `run_episode` with **synthetic fixture dynamics/images/policy**, records seven task steps, observes seven K1 calls versus two K5 calls, and checks matched first actions. It is software validation only, not robot-learning evidence.

A temporary default `prepare` + `validate_inputs` produced 60 unique episodes and 175 source/data hashes; attempting a score at 0/60 correctly raised an error. No Slurm job was submitted by this subagent.

```bash
python scripts/rss_baseline_audit.py prepare runs/RUN_NAME
# Inside the authorized Slurm GPU allocation:
python scripts/rss_baseline_audit.py run runs/RUN_NAME
# Re-check completed records without launching inference:
python scripts/rss_baseline_audit.py summary runs/RUN_NAME
```

Defaults: `--levels 0 1 --task-ids 0 1 2 3 4 --init-state-ids 0 1 2 --replan-steps 1 5 --seed 0`. The supervisor selects the existing server and Arena environments itself. Preparation uses a fresh directory; run can resume that directory. Source/config edits after preparation are rejected.
