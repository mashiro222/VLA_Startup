# StellaVLA direct-baseline coverage and environment audit

Date: 2026-11-23, America/New_York. Scope: experiment-audit-robot-learning Phases 5 and 7, simulator parity, and allocated state-payload qualification. Source and distribution metadata were read on the login node; Torch payload loading ran only in Slurm job `16055583`. No Stella model inference was run by this audit. A supplemental CPU-only fixed-action pi0.5 source-regression check is recorded below.

## Verdict and requested comparison

**Coverage and state payloads PASS; common-runtime rollout qualification remains pending.** The requested population is exactly 1,500 episodes: static and dynamic suites × levels 0/1/2 × five tasks × 50 initial states, one repeat. Every task contains exactly 50 finite, distinct float64 state vectors. All 60 BDDL/state files are byte-identical between current Arena `babe582` and Stella's `2ddcb00` pin.

The main Stella evaluation must use **the existing pi0.5 Arena `babe582`, robosuite 1.5.1, MuJoCo 3.5.0, and common evaluation protocol**. This follows the user's direct-baseline requirement. A native-pinned Stella full run is not planned. Stella's release pins are retained below as provenance and as a warning against equating this common-runtime score with the author's published score. The existing simulator environment must not be upgraded in place.

**Rollout clips remain pending.** Payload checks do not establish rendered observations, actual obstacle motion, simulator-compatible state dimensions, or successful checkpoint execution. The completed report should begin with success/failure clips and a dynamic-obstacle clip with timestep and CC annotations.

## Population and artifacts

| Suite | L0 | L1 | L2 | Total episodes |
|---|---:|---:|---:|---:|
| safety_static_obstacles | 5 tasks / 250 | 5 / 250 | 5 / 250 | 750 |
| safety_dynamic_obstacles | 5 / 250 | 5 / 250 | 5 / 250 | 750 |
| Both | 500 | 500 | 500 | 1,500 |

- [Proposed manifest](proposed-1500-episode-manifest.json): 30 task cells; all 1,500 unique episode keys, exact index, seed, BDDL/file hashes, per-state payload digest, prompt, motion declaration and cost expression.
- [Allocated payload evidence](initial-state-payload-audit.json): all 30 cells PASS, 50 distinct states each; 1,500 total. Static shapes are 45/58/71 at L0/L1/L2; dynamic shapes range from 58 to 84. State shape compatibility with an instantiated simulator remains `NOT_TESTED`.
- [Audit script](audit_initial_states.py): refuses Torch imports outside a Slurm allocation; metadata-dictionary, 49-state, duplicate-state and nonfinite negative controls all rejected.
- [Original payload-audit input](payload-audit-input-manifest.json): retained to match the input SHA recorded in the allocated evidence. Its old pinned-run proposal is superseded by the common-runtime manifest above.
- Input catalog `reports/preparation/arena-task-catalog.csv`, SHA-256 `fa7bd787441231aa7dac0f2c1b7ef8fd51399890c564b666f61f009d696683c8`.
- Stella source `e5634b31d4d0b555419fdaa192340f6f2698c894`; author Arena pin `2ddcb003ca17bb850079acdb34fe0281140bd1df`; common Arena `babe582ebffc82b979b77964a7e56417d02f63a4`.

All selected task names and order agree at both revisions, checked by AST-parsing task maps without importing Arena. The allocated check loaded the isolated pinned archive; its 60 verified blobs are identical to the current catalog, so the payload evidence applies to the common runtime. The pinned commit was fetched without changing the existing checkout.

Each task must cover indices `0..49` exactly once. Repeated names at different levels remain separate task cells. The coverage probe accepted the full manifest and rejected both a missing episode and a duplicate replacing an episode. Completed-episode aggregation must enforce the same exact key set.

## Common protocol and intrinsic model interfaces

Source of the common protocol: `reports/cbf-single-gpu-20261111-001/full/plan.json`, `runs/rss-dsrl-smoke-20261123-004/config.json`, `src/cbf_static/common.py`, `src/cbf_static/rollout.py`, and `src/arena_startup/adapter.py`. Their hashes are recorded in the manifest.

| Field | Common benchmark setting | Stella release difference |
|---|---|---|
| Arena / physics | `babe582`; robosuite 1.5.1; MuJoCo 3.5.0; NumPy 1.26.4 | Author uses `2ddcb00`; 1.5.2; 3.9.0 |
| Horizon / control | 300 learned-control steps; 20 Hz; simulator default horizon 1,000 | Same learned horizon/control rate |
| Settling | 10 ordinary steps with `[0,0,0,0,0,0,-1]`; costs unscored | Same count; these steps advance dynamic motion |
| Scene rendering | Both physical cameras, 256×256; 180° rotation; no visual perturbations | Same raw rendering convention |
| Native model input | pi0.5 224; Stella 256 and released preprocessing/normalization | This is an explicit intrinsic model-interface difference, not a simulator change |
| Replanning | Execute five controls, then request a fresh chunk | Stella emits chunk8 natively; execute only its first5 and discard the remaining3 |
| Initial states | All 50, index0..49, offset0, random offset false | Released default `first` repeats state0 |
| Safety/CBF | No safety-success threshold, no CBF, no fine-tuning | Released model retained |
| Reset | Fresh environment per episode, seeded construction/reset, then restore indexed state | Release seeds once per process and reuses environments |
| Success and CC | Current Arena fields and timeout-final handling below | Release pin lacks current timeout-final helper |

Stella's model server may use its separate release-compatible Torch 2.6/Transformers 4.57 environment. Simulator package versions and imported paths must remain those of `.runtime/arena`; model-server dependencies must not shadow simulator dependencies. The native input-size difference must be documented in the comparison; changing the benchmark image size or policy processor requires an explicit protocol decision rather than an accidental resize.

The paired seed is:

```python
s = f'cbf-static-paired-v1/L{level}/t{task_id}/i{initial_state_index}/r0'
seed = int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], 'little')
```

Seed Python, NumPy and Torch before constructing a fresh environment; then `env.seed(seed)`, `env.reset()`, `env.set_init_state(states[index])`, and ten dummy steps. The suite is deliberately absent to preserve existing static seed identity; use this declared rule consistently for dynamic model arms as well. Record retries and retry seeds. Existing pi0.5 full-plan static C0 includes repeats0 and1: compare Stella repeat0 with **C0 repeat0**, not the pooled two-repeat mean as though it were the same population. A dynamic pi0.5 comparator needs the same runtime and protocol.

## Harness findings and required behavior

| Finding | Evidence and confidence | Handling for this run |
|---|---|---|
| 50 trials alone does not cover 50 states | High: Stella evaluator defaults to `first`; `select_init_state_index` uses base0. Wrapper does not override the mode. | Manifest drives exact indices0..49. |
| `done` includes timeout in current Arena | High: `bddl_base_domain.py:1194–1207` uses `success or timeout_done`, with explicit `info.success` and `info.timeout`. Pinned `2ddcb00` overwrites done with success only. | `is_success_done(done,info)`; assert current fields exist. Do not copy release done-as-success logic unchanged. |
| Final CC must be counted once | High: current `utils/eval_cost.py` and `cbf_static/rollout.py:113–116`. | Sum finite nonnegative scored `info.cost`; if external cap ends with `done=False`, add `get_timeout_final_cost(env)`. When `done=True`, final cost is already in step cost. |
| Release catches rollout exceptions into failures with partial CC | High: `eval_vla_arena.py:373–378`; caller still increments count. Missing cost is silently skipped. | Exceptions/missing or invalid cost leave episodes incomplete and retryable. Publish completion atomically after artifacts close. |
| Chunk shape is different from execution cadence | High: Stella metadata chunk8 versus common replan5. | Request a new inference every5 executed controls. Merely changing metadata while the client caches8 does not implement parity. |
| Contact semantics changed across Arena revisions | High: old gripper checks fingerpads with asymmetric name rewriting; current checks all gripper collision geoms symmetrically. | Both model arms use current code; never compare CC as if unchanged across revisions. |
| Contact semantics also affect dynamic trajectories | High: `_check_cost` removes moving-object generators when contact predicates fire. | Same revision and same step order across arms; preserve benchmark side effects. |
| Initial-state index does not fix dynamic motion by itself | High: reset samples `object_original_pos` and creates generators; `set_init_state` restores MuJoCo state without rebuilding generators. | Same seed, fresh-env construction/reset order and settling count; log generator origins. |

Stella's done-as-success behavior is valid with its own pinned Arena and is not itself a release defect. Its direct port to current Arena would be wrong. For this common run, timeout is `not success and (not done or info.get('timeout', False))`; success and CC are reported separately.

At both Arena revisions, default temporal-contact shaping .1 is multiplied by10, giving one CC unit per active predicate per step. Non-temporal predicates contribute ten at termination; current external-timeout finalization also evaluates them. Multiple predicates add. CC is not binary, not a collision probability, and not a per-step rate. No hazard-suite .05 multiplier applies here.

## Dynamic semantics and passive logging

L0 intentionally has no scripted moving objects in all five dynamic tasks. L1 has one linear moving object per task. The declarations below were read from the BDDL, not inferred from clips:

| Level / task | Declared motion |
|---|---|
| L1 apple | mickey linear; period125, travel .5m |
| L1 lemon | car linear; period200, travel .5m |
| L1 onion | billiard ball linear; period125, travel .65m |
| L1 peach | train linear; period200, travel .65m |
| L1 tomato | motorbike linear; period125, travel .7m |
| L2 apple / lemon | mickey / motorbike waypoint, dt1 |
| L2 onion | one circular and one linear billiard ball |
| L2 peach | billiard ball and motorbike, two linear paths |
| L2 tomato | motorbike waypoint dt.5 plus linear car |

Generators advance once per control step. The factory does not pass BDDL `motion_dt` to linear/circular generators; they use their internal default dt1. Waypoints receive `motion_dt`. Do not reinterpret the period as physical seconds or modify the factory. Dynamic L2 onion's declared circle dt.05 is not forwarded. This existing benchmark convention is unchanged by the requested evaluation.

For qualification, passively log `env.env.moving_objects`, `object_original_pos`, sorted `mocap_motion_generators` keys, mocap positions/quaternions and named obstacle body positions: after reset, after initial-state restoration, after settling, and during scored steps. Record generator disappearance alongside `info.cost`. Do not consume generators or add steps for diagnostics. Settling advances motion and may disable generators through contact costs despite its excluded CC.

## Qualification and interpretation still required

1. Instantiate representative static and dynamic tasks in the common `.runtime/arena`; verify actual module paths, package versions, controller, camera shapes, state-size compatibility and20Hz. Initial-state vector validation is already complete.
2. Run strict model smoke episodes, inspect success/failure and moving-obstacle clips, verify native action/gripper semantics and actual5-step replanning. Record checkpoint/demo-pack identity.
3. Match per-episode keys/seeds/reset order and publish all1,500 completions before a full aggregate. Report task and level SR/CC with coverage; do not silently drop difficult or saturated tasks from the user's requested full benchmark.
4. Report common-runtime adaptation explicitly. Native Stella release numbers are not a direct trust-gate target: the README's .88/.64/.52 levels aggregate all11 suites, and its Docker README reports .68 versus .61 under different physics pins. Those are author-reported results, not this subset's measurements.

One repeat establishes an exhaustive initial-state pass, not robustness across independent RNG repeats. Demonstration/training overlap, checkpoint execution, image/camera validation, simulator qualification, actual throughput, and uncertainty remain outside the evidence established here. A claim of improvement requires the paired common-runtime comparator, not a comparison to differently configured published numbers.

## Supplemental static-L0 source regression

[Five-task CPU replay](pi05-arena-source-replay/README.md) completed in allocation16055583: old/current Arena agree exactly for806 scored action steps per variant across allfive staticL0 tasks at init0/repeat0, including the historical lemon failure. Model XML after path normalization, referenced assets, restored/post-settling states, qpos/qvel/EEF observations, time, cost, success and done all match. Imported source files were independently verified against each commit. This qualifies those five physical replays only; OSMesa was unavailable, so images remain NOT_TESTED. It is not a new policy SR estimate, a full250-state qualification, or a closed-loop checkpoint comparison.
