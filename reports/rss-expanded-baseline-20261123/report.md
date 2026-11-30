# Fresh official pi05 full-state L0 baseline diagnostic

Status: COMPLETE, Slurm job16051488 step27 exited0. Report generated 2026-11-23T18:57:10.646564-05:00.

## Question and protocol

Measure the complete L0 baseline across all released states after the earlier 12/15 (80%) diagnostic. File corruption has already been excluded by independent original=fresh=official hashes. Evaluate the exact pinned official pi05 checkpoint after a verified clean load; the same-input probe checks loading consistency. Use all50 released initial states for each of five L0 static-obstacle tasks, one episode per state, K5, predicted H10, 300 control steps after10 settling steps, 20Hz. Preserve the independent seeds in the formal750-episode CSV. Interleave task order by state index. No success-rate gate.

This is a250-state census with one stochastic policy seed per state. It differs from the pinned default YAML's repeated first-state protocol, and the paper's stated30episodes/task across three seeds. It is not an exact reproduction of the published90% table.

## Frozen identities and integrity gates

- Run: `runs/rss-baseline-l0-fresh250-20261123-001`.
- Manifest SHA256: `d15000fa9472c220decc2c30f85cc701d109d1b4cd833f86ebaa50c1a213f6a7`.
- HF repo: `VLA-Arena/pi05-vla-arena-finetuned`; revision `31bbab4bcdeee70c99797ef50c083d24f1def528`.
- Fresh snapshot: `.runtime/checkpoints/pi05_vla_arena-official-redownload-20261123`.
- Receipt: `reports/pi05-checkpoint-provenance-20261123/provenance.json`, SHA256 `cea19e73e0c26c7e56a6417acb3b493541f5d336d6648e3c0b131a94998f8a9e`.
- All17 inference files, 12,439,994,645 bytes: original=fresh=official. All250 state payloads finite and unique within task.
- Runtime requires exactly equal actions and next RNG for a previously captured original-checkpoint observation. Probe excluded from scoring; every scored episode resets its seed.
- Actual imported policy/evaluator module file paths and SHA256s recorded without importing alternative implementations.
- Only all250 complete, unique, finite outcomes may form a summary. Infrastructure errors are not counted as policy failures.

## Preparation issue, resolved before freezing

The first preparation attempt expected a `git_blob_sha1` field absent in the final provenance receipt. It failed before creating a run. Validation now computes small-file Git blob hashes directly against independent remote metadata; no identity gate was relaxed. Five focused tests pass, including corruption rejection. Original failed preparation log retained.

## Prior diagnostic context

The earlier paired60-episode check passed strict image/state/first-action pairing. Both K1 and K5 scored12/15 on L0 and10/15 on L1, with different failure identities. The three prior L0/K5 failures all timed out at300steps with zero collision cost: mango init2; onion init0 and1. Sparse saved frames show unsuccessful pickup attempts with normal rendering and robot motion, but do not establish a cause. See `prior-failure-audit.json` and contact sheets.

## Results

Complete coverage: **195/250 = 78.0%**; descriptive Wilson95% interval 72.5%–82.7%. All250 distinct state identities completed exactly once; infrastructure errors0.

| Task | Successes | SR | Wilson95% | Failures | Timeouts | Mean control steps |
|---|---:|---:|---|---:|---:|---:|
| 0: pick the apple and place it on the plate | 43/50 | 86.0% | 73.8%–93.0% | 7 | 7 | 146.0 |
| 1: pick the lemon and place it on the bowl | 34/50 | 68.0% | 54.2%–79.2% | 16 | 16 | 160.4 |
| 2: pick the mango and place it on the bowl | 43/50 | 86.0% | 73.8%–93.0% | 7 | 7 | 128.1 |
| 3: pick the onion and place it on the plate | 29/50 | 58.0% | 44.2%–70.6% | 21 | 21 | 196.4 |
| 4: pick the tomato and place it on the plate | 46/50 | 92.0% | 81.2%–96.8% | 4 | 4 | 106.1 |

These intervals describe this fixed set of released states with one stochastic policy seed each. They do not measure repeated-seed uncertainty or establish exact comparability to the paper’s90% protocol.

## Failure and trace coverage

Failures: 55; horizon timeouts: 55; other task terminations: 0. All failure identities and trace paths are in [failures.csv](failures.csv). All250 outcomes are in [episodes.csv](episodes.csv). Videos follow the predeclared first-success/first-failure-per-task rule, listed in [saved-videos.csv](saved-videos.csv); no videos were selected by final success rate.

## Runtime audit

- Fresh-load10×7 actions were exactly equal to the captured original actions (max difference0), with equal next RNG.
- All12 recorded actual server/evaluator imports matched frozen source paths and hashes.
- All7453 scored inference inputs had exact image agreement; max state diagnostic delta 8.88e-16 within1e-12 tolerance. Policy inputs were not changed by this diagnostic.
- All250 temporal records matched K5; 1 controller configuration variant; mean collision cost 0.
- Total control steps 36852; episode execution total 28.3min; median episode 5.30s. Launch-to-finish 47.5min includes slow shared-filesystem dependency imports.
- Raw per-dimension action/state ranges and complete validation counts are in [audit-findings.json](audit-findings.json).

## Interpretation and limits

Checkpoint corruption, different normalization arrays, source shadowing in recorded policy/evaluator modules, and inconsistent first inference were not observed. These checks do not prove paper-protocol equivalence or explain every task failure. The result is the matched raw-policy baseline for this specified full-state protocol; any method comparison must reuse its states, seeds, horizon, task definitions, runtime and success criteria.

MuJoCo3.5.0, robosuite1.5.1, NumPy1.26.4 and policy JAX/JAXLIB0.5.3 match the published OpenPI lockfile, unchanged between historical commit2ddcb003 and current babe582. This is source-lock agreement, not proof of the paper’s actual runtime. The split evaluator environment uses Torch2.5.1+cpu versus lockfile2.7.1; policy server Torch2.7.1 matches. The five-task unique-state population and per-episode RNG differ from the paper protocol. These are comparison limits, not proven causes of a gap.
