# Evaluation cost, routine150 protocol, and default50 score differences

## Measured cost (queue excluded)

| Run | Episodes | Episode execution | Process/job wall time |
|---|---:|---:|---:|
| pi05 H200 all-state L0 | 250 |28.30min|47.45min including imports/loading/checks |
| pi05 H200 native defaultL0 |50|5.59min|12.60min supervisor;12m54s Slurm step |
| Stella H100 StaticL0 |250|not recomputed here|67m11s Slurm allocation |
| Stella H100 StaticL1 |250|not recomputed here|56.11min worker lifecycle |

For a future150-episode pi05 run, linear extrapolation from the measured250-state L0 rollout rate gives about17min of rollout work;750 would give85min. Startup is additional and is not divided by5. These are extrapolations, not measurements of L1/L2, CBF or learned-noise evaluation. Keep a model process alive across levels/checkpoints where possible and preserve RNG reset semantics; no runtime changes were made by this note.

## Routine evaluation revision

User requests fewer episodes for subsequent repeated experiments. Registered config/plans/rss-static-routine150-evaluation.json and reports/rss-pilot-20261123/routine150-evaluation-episodes.csv:5tasks x3levels x10distinct states=150episodes per arm,450 for the three pi05 deployment arms. Use the pre-existing reserved IDs40-49 with the exact prior paired seeds, and keep noise training onL1 IDs0-39. Selection of these IDs follows the earlier split, not observed outcomes.

Use a fresh environment and independent simulator/policy seed per episode, continue policy RNG only within the episode, and match the pi05 arms' GPU model/runtime. Repeated checkpoint/parameter selection makes this a validation set. Ten trials/cell means one outcome changes that cell by10percentage points. Larger coverage or independent repetitions are recommended for final selected main comparisons; no new750 evaluation is launched here. Existing immutable full-Stella jobs remain unchanged; their compatible subset can be reused instead of rerunning identical baseline records.

## Clarification of the recorded numbers

-80% was12/15 in the small pairedK1/K5 L0 diagnostic, not the50-episode public-default run.
-82% was41/50 in the Nov19 public-default loop onA100.
-86% was43/50 in the Nov23 native public-default loop onH200.
-78% was195/250 over all50distinct states/task with independent episode seeds, a different population.

The two50-run scientific YAMLs match; only checkpoint/output paths differ, and original/fresh weights are byte-identical. Arena/policy sources and key JAX versions match. Hardware changedA100→H200 and evaluator/transport/instrumentation changed legacy→native; native evaluator config imports also use the documented isolated dependency overlay. Therefore these are not a same-runtime repeatability test.

## Mechanism evidenced by code and outcomes

NativePolicy initializes jax.random.key(0) and splits its persistent key once on each inference. Neither50-run resets it at episode boundaries. K5 uses ceil(control_steps/5) inference calls.

The first episode ended at129steps in the old run and131steps in the native run, consuming26 and27calls. Thus episode1 already starts at different RNG-stream offsets; episode2 offsets are50 and52. Offsets keep changing with trajectory lengths. Eight trial outcomes differ:5fail→success and3success→fail, net+2successes. All entries are preserved in prior-comparison.json.

This proves downstream trials are not matched for sampling noise even though the initial key was the same. It does not identify why the first trajectory diverged. Hardware-dependent computation/rendering or entrypoint/runtime effects remain candidates, not established causes. The earlier exact fresh/original action probe was H200-to-H200 and does not rule out cross-GPU differences.

## Controlled follow-up

A single50-episode legacy-loop run on the same allocatedH200 is registered under runs/rss-legacy-loop-h200-20261123-001. All legacy source hashes, all17 weight hashes, and scientific configuration must match Nov19; only output paths and allocated hardware differ. Compare its full episode outcome/step vector with both previous runs. No score-based stopping or repeated attempts to reach90%.

- A100 + legacy:41/50, complete.
- H200 + native:43/50, complete.
- H200 + unchanged legacy: original step16051488.44 was killed before results. On2026-11-26 recovery job16184039 was submitted in a fresh run on a new H200 allocation; no new score yet. See ../evaluation-status-20261126/submission.json.

This control narrows attribution but cannot separate every host/library/hardware effect or prove bytewise equality of native actions, which were not recorded in native50.
