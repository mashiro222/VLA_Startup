# pi0.5 normalization and inference-source audit

Checked: 2026-11-23. Scope: normalization PRs #29/#30, released checkpoint statistics, actual loading path, and local source integrity. Read-only audit using stdlib probes; no model, statistics, simulator, or runtime changes.

## Verdict

**No local modification of the official pi0.5 inference implementation was found. Neither PR29 nor PR30 triggers for the normalization statistics shipped with this checkpoint.** A separate, credible provenance question remains: the released action statistics resemble statistics computed after subtracting the current state, although the public pi0.5 recipe disables that transform. This is not sufficient to infer an inference bug or justify changing the released decoding convention.

| Check | Finding | Confidence |
|---|---|---|
| Degenerate q01/q99 spans | None in all 8 state + 7 action dimensions | High |
| PR29/PR30 applicability | Both leave current scalar arithmetic unchanged | High |
| Official OpenPI local changes | 78/78 tracked Python files byte-match pinned Git; empty diff | High |
| Recorded paired-run source agreement | Same 78/78 files match the recorded run manifest | High |
| Automatic vs explicit norm selection | Recorded GPU audit says identical; configuration-provided statistics absent | High |
| Public pi0.5 extra-delta setting | False since initial pi0.5-support commit, before checkpoint save date | High |
| Actual training stats-generation command | Not supplied by checkpoint metadata; unresolved | Unknown |
| Whether shifted stats cause present SR gap | Not established; consistent training/inference can use these affine stats | Unknown |

## Artifact and numerical checks

Checkpoint: `.runtime/checkpoints/pi05_vla_arena`, HF repository `VLA-Arena/pi05-vla-arena-finetuned`, pinned revision `31bbab4bcdeee70c99797ef50c083d24f1def528`.

Selected statistics: `assets/VLA_Arena_L0_L_lerobot_openpi/VLA_Arena/norm_stats.json`. SHA256:
`493863de57fd3bf73359be2c4f75128e652e35c304e941986ad55f4d26dce514`.

Every mean/std/q01/q99 entry is finite. All standard deviations are positive. The JSON has no min/max fields.

| Field | Dimensions | Minimum q99−q01 | Maximum q99−q01 | Minimum std |
|---|---:|---:|---:|---:|
| state | 8 | 0.0359825132 | 4.4387809482 | 0.0101949954 |
| actions | 7 | 1.2375774821 | 4.4396108663 | 0.2342386544 |

The stdlib probe compares the old arithmetic with the applicable PR branches on 90 scalar cases; maximum absolute difference is zero. Negative controls detect an injected zero span and reject missing q99/nonfinite input. This verifies branch applicability and scalar arithmetic, not execution of a patched ML runtime.

Evidence: [probe](normalization_probe.py), [numerical evidence](normalization-evidence.json), [full PR metadata/diffs](normalization-upstream-prs.json).

## What upstream PR29/PR30 fix

[PR29](https://github.com/PKU-Alignment/VLA-Arena/pull/29) is open and unmerged. It adds optional min/max statistics and changes degenerate quantile handling when those extra statistics exist. It preserves legacy behavior without min/max. Its motivating report uses sparse L1 actions, but the code is general rather than L1-specific. This released checkpoint has neither the extra fields nor degenerate spans.

[PR30](https://github.com/PKU-Alignment/VLA-Arena/pull/30) is an open draft. It uses existing mean/std only when a quantile span is at most 1e-6; other dimensions retain quantile scaling. None of this checkpoint's dimensions takes the new branch.

The fixes therefore do not explain the present checkpoint's evaluation result. Recomputing L0 statistics or globally substituting z-score normalization would be a different intervention, not application of these no-op fixes.

## Actual selected inference path

The active RSS paired harness creates the policy through the Arena namespace, using `pi05_vla_arena`. The active C0 and DSRL servers also import `vla_arena.models.openpi...`; they do not select the standalone OpenPI model implementation.

The loader's order is explicit caller statistics, configuration statistics, then checkpoint assets. The completed run's [policy audit](../../runs/rss-baseline-paired-20261123-002/policy-audit.json) records:

- `auto_vs_explicit_norm_equal=true`, `stats_from_train_config=false`, and the expected norm SHA256.
- pi05=true; action dimension 32; model horizon 10; max token length 200; discrete state input false.
- Quantile normalization enabled; default sampler signature has 10 flow steps.

The configured input path applies Libero input mapping, state quantile normalization, 224 image preparation/tokenization, and padding to 32 dimensions. Output unnormalization applies the 7 recorded action dimensions and preserves the padded tail until LiberoOutputs selects the first 7 controls. No extra DeltaActions/AbsoluteActions pair is inserted for this config. The quantile arithmetic is not clipped.

The separate legacy `src/arena_startup/server.py` references standalone OpenPI/pi05_libero. It is **not the server launched by the audited RSS/C0 paths**; its presence should not be mistaken for evidence that the current evaluation uses that configuration.

## Upstream versus local source

Pinned Arena: `babe582ebffc82b979b77964a7e56417d02f63a4`.

The audit compares each of all 78 tracked Python files below `vla_arena/models/openpi` against its pinned Git blob, then against the completed paired-run manifest. Both comparisons pass for every file, including pi0.py, pi0_config.py, transforms.py, tokenizer.py, policy.py, policy_config.py, libero_policy.py, config.py, serve_policy.py, and vendored camera utilities. This is independent of a local wrapper-versus-wrapper comparison.

- [Per-file hashes and import-path evidence](normalization-policy-source-evidence.json)
- [Recorded upstream diff: empty, 0 bytes](normalization-policy-upstream.diff)
- [Completed run manifest](../../runs/rss-baseline-paired-20261123-002/manifest.json)

Reconstructed launcher search paths resolve all model modules to the pinned Arena checkout. The paired harness resolves `openpi_client.image_tools` to Arena's vendored client; C0/DSRL resolve it to standalone OpenPI commit `215abfb217dbac7d5f1273282331b9b1866c0479`. The three image functions have identical ASTs despite different source-file hashes. Both repositories' inspected working trees are clean.

Local adapters explicitly flip both image axes, preserve front/wrist ordering, and use the official 224 resize/pad and state construction. These adapters, RNG seeding, and transport are declared local code; they are not patches to the official model. Parent audit owns the already-completed observation/action parity checks and the fresh-checkpoint run. Reconstructed import resolution is not live `module.__file__` evidence; record live paths/hashes in the fresh GPU audit as an additional check. The tokenizer asset was independently verified against its official source in the follow-up below.

## Follow-up: tokenizer asset identity

Completed 2026-11-23 22:52 UTC. The pinned tokenizer constructor requests `gs://big_vision/paligemma_tokenizer.model`. The actual launcher's `OPENPI_DATA_HOME` selects `/storage/scratch1/1/gliu386/VLA_Startup/.runtime/cache/openpi`; the downloader maps that URL to `/storage/scratch1/1/gliu386/VLA_Startup/.runtime/cache/openpi/big_vision/paligemma_tokenizer.model`.

The existing 4,264,023-byte cache file was read and hashed without importing the model. SHA256 is `8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6`, matching the pre-existing `config/tokenizer.json` record. Independent [official object metadata](https://storage.googleapis.com/storage/v1/b/big_vision/o/paligemma_tokenizer.model) identifies generation `1711547605575873`, created/updated 2024-03-27 13:53:25.598 UTC, with matching size and MD5 `FCCtyYVnIKVZ6KhyhLGV4g==`.

The full [immutable official generation](https://storage.googleapis.com/big_vision/paligemma_tokenizer.model?generation=1711547605575873) was then fetched into memory and compared: same SHA256 and byte-for-byte equality. This is independent remote evidence rather than only comparison to a local manifest. The upstream code uses an unversioned URL; the observed generation predates the checkpoint and is now explicitly recorded. No asset was replaced and no GPU/Slurm work was needed for this small stdlib-only check. Evidence: [tokenizer-asset-evidence.json](tokenizer-asset-evidence.json).

## Shifted action statistics: unresolved training provenance

The released norm's action means look like raw action minus state. The comparison statistics from StarVLA are useful independent evidence, but their estimator and exact dataset revision are not proven identical to OpenPI's chunked-data estimator.

| Dimension | Released action mean | Released state mean | Sum | StarVLA raw action mean |
|---|---:|---:|---:|---:|
| z | −1.031032 | 1.001436 | −0.029596 | −0.062261 |
| roll | −3.102757 | 3.105508 | 0.002751 | 0.003257 |
| pitch | 0.075580 | −0.072882 | 0.002699 | 0.002699 |
| yaw | 0.098606 | −0.100474 | −0.001868 | −0.003067 |

Pitch agrees after addition within 1.82e-7; roll's action std (0.23424) is also close to state std (0.23348), rather than StarVLA raw action std (0.03858). This strengthens the extra-delta **origin hypothesis**. It does not identify the transform used to train the released weights.

The official norm-generation path applies repack and data transforms before collecting statistics. When enabled, DeltaActions subtracts the current state's first six values from every action in the chunk; the corresponding output transform adds state back. With pi0.5's public False setting, these transforms are absent. The state/action aggregation over chunks, endpoint padding, dataset filtering and data revision can change means relative to a frame-wise raw dataset summary. Evidence: [numeric comparison](normalization-delta-clue.json), [historical source snapshots](normalization-history-evidence.json).

The initial public pi0.5 recipe already sets extra_delta_transform=False in [52abcae, 2026-02-24](https://github.com/PKU-Alignment/VLA-Arena/commit/52abcaea39ce824e7e9352c08018c268c628aea1), and keeps it False in [e50fbf5, 2026-03-07](https://github.com/PKU-Alignment/VLA-Arena/commit/e50fbf598a6c256f81e94f0930024b519bce688d). The earlier recipe's dataset ID `VLA_Arena_L0_L_lerobot_openpi/VLA_Arena` matches the checkpoint's asset directory spelling; later public recipes use the Hugging Face namespace. This is historical compatibility evidence, not proof of the actual training command. The pi0 and pi0-fast recipes use True. Current default assets are separated by config name; there is no proof that their statistics were automatically shared.

The checkpoint metadata records save timestamps on 2026-03-28 and empty custom metadata/metrics. It does not certify the training commit, norm-generation config, dataset revision, or actual optimization hyperparameters. The current public recipe specifies horizon 10, batch 256, 30,000 steps, LR 5e-5 and extra delta False; these are recipe values, not verified training-run values.

A shifted affine normalization remains invertible. For example zero OSC roll encodes as approximately +3.38469 with these statistics; the official transform permits that value. If training used False with these same statistics, inference with False is internally consistent even if the statistics originally came from another transform. Adding state only at inference would then shift decoded roll by roughly +3.1 and break that contract. Conversely, if the weights were trained with True, public False would be inconsistent; the currently available metadata does not establish that premise.

## What this audit does and does not settle

The checkpoint's degenerate-quantile explanation is ruled out for the inspected statistics; recent local changes to the official model source are also ruled out. The shifted-statistics provenance needs historical training logs/configuration or author confirmation. The fresh weight-byte verification and allocated policy audit remain separate work owned by the parent run.

The published 90% static-L0 result is an external reference, not automatically a matched protocol. The current public evaluator default selects the first initial state for each of its 10 trials; our broad C0 coverage uses 50 initial states. This source default alone does not prove the paper's actual invocation. Preserve the published number and label this protocol uncertainty rather than calling the paper's number unverified.

Next decisive evidence would be the released run's actual transform list and stats-generation command, or an independently labeled controlled extra-delta ablation with the existing stats. Do not silently change normalization, add delta decoding, or replace statistics in the main baseline. If an ablation is authorized, record pre/post-normalized model actions and compare both branches on the same observations/seeds before interpreting any success-rate change.

