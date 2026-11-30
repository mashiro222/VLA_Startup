---
id: 2026-11-23-pi05-checkpoint-provenance
title: Verify original pi0.5 Arena checkpoint against a fresh official HF snapshot
status: done
created: 2026-11-23
updated: 2026-11-23
hypothesis: The installed pi0.5 Arena weights, metadata and normalization are byte-identical to the official pinned Hugging Face release; if true, remaining performance differences arise beyond checkpoint file integrity.
key_metric: Original/fresh/official inference file identity
key_value: 17/17 PASS; 0 mismatches; 12.44 GB
baseline: Existing pi05_vla_arena revision31bbab4bcdeee70c99797ef50c083d24f1def528
method: Independent fresh official metadata and force-download snapshot; SHA256 comparison of original and isolated files; no model training, CBF, or checkpoint modification
tags: [pi05, checkpoint, provenance, audit]
code_commit: dirty@a051451d1eb9c5f21f652748f9a89bf145c8b5ec
artifacts:
  checkpoint: .runtime/checkpoints/pi05_vla_arena-official-redownload-20261123
  logs: reports/pi05-checkpoint-provenance-20261123/events.jsonl
  report: reports/pi05-checkpoint-provenance-20261123/provenance.json
---

# Verify original pi0.5 Arena checkpoint against a fresh official HF snapshot

## Goal & Hypothesis
The installed pi0.5 Arena weights, metadata and normalization are byte-identical to the official pinned Hugging Face release; if true, remaining performance differences arise beyond checkpoint file integrity.
<!-- 2-4 sentences, written BEFORE running. The question, why it matters, the expected outcome,
     and the decision that hinges on the result. Link the prior experiment if this is a follow-up. -->

## Method

Fresh official Hugging Face metadata at the pinned commit, followed by one-CPU streamed hashing of installed files and an isolated force-download inference snapshot. Compare large files to official LFS SHA256, small files to official Git blob SHA1, and both local copies to each other with SHA256. No training, CBF, model inference or changes to the installed checkpoint. Optimizer/train_state is excluded because inference loads params/assets/checkpoint metadata.

## Settings

| Item | Value |
|------|-------|
| Model/revision | VLA-Arena/pi05-vla-arena-finetuned @31bbab4bcdeee70c99797ef50c083d24f1def528 |
| Official endpoint | https://huggingface.co/api/models/VLA-Arena/pi05-vla-arena-finetuned/revision/31bbab4bcdeee70c99797ef50c083d24f1def528?blobs=true |
| Scope | 17 inference files, approximately12.4GB; assets/**, params/**, _CHECKPOINT_METADATA |
| Original | .runtime/checkpoints/pi05_vla_arena; preserve unchanged |
| New snapshot | .runtime/checkpoints/pi05_vla_arena-official-redownload-20261123 |
| New cache | .runtime/cache/pi05-provenance-20261123; force_download=True, one download worker |
| Hardware | Existing H200 allocation16051488, CPU-only overlapping step1CPU/4GB, no additional GPU allocation |
| Launch command | `srun --jobid=16051488 --overlap --exact --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=4G --time=02:00:00 env HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=120 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .runtime/server/bin/python reports/pi05-checkpoint-provenance-20261123/verify_official_snapshot.py` |
| Code commit | dirty@a051451d1eb9c5f21f652748f9a89bf145c8b5ec; standalone audit script SHA256 recorded in receipt |
| Throughput | Measure download MiB/s and original hashing seconds in events/receipt |
| GPU utilisation | Not applicable to this CPU/network identity check; GPU reserved for independent diagnostic |

## Results log
<!-- APPEND-ONLY. Newest at the BOTTOM. Every line timestamped. Never edit or delete a past line;
     corrections are new lines. Log milestones, eval numbers WITH their breakdown, crashes+fixes,
     decisions. This is the audit trail. -->

- `YYYY-MM-DD HH:MM` started — <note: job id, node, initial loss>
-
- `2026-11-23 17:42` Goal/settings recorded before launch. Starting fresh official pinned metadata, original17-file hash, isolated force-download inference snapshot and full fresh-vs-original comparison on1CPU in existing allocation16051488; optimizer/train_state excluded from inference scope.
- `2026-11-23 17:49` Initial step16051488.11 stalled in Lustre cl_sync_io_wait during Python site initialization; terminated only that step. It recovered briefly and matched first8 original files before TERM. Restarted17:48:58EST using node-local /usr/bin/python3 -u -S -, stdlib fresh HTTPS downloads into /tmp/pi05-official-provenance-20261123-16051488/checkpoint; no local HF cache consulted. New command: srun --jobid=16051488 --overlap --exact --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=4G --time=02:00:00 /usr/bin/python3 -u -S - < /tmp/pi05_provenance_http.py. Source archived as reports/pi05-checkpoint-provenance-20261123/verify_official_snapshot_http.py; initial evidence preserved in attempt1/.
- `2026-11-23 17:50` Throughput observation17:49:30EST: first large shard downloaded796,917,760bytes at25.05MiB/s; ~33.6s remaining for that1.68GB shard, implying roughly8min for12.44GB total if sustained. OneCPU streaming/HTTP step; no model/GPU imports or inference. First7 small files already independently match official remote digest.
- `2026-11-23 17:52` 17:51:38EST: first3 large shards (~6.00GB) freshly downloaded and verified against official SHA256. Current shard throughput54.22MiB/s; retaining the existing single writer because dynamic concurrency change would require interrupt/restart and carries duplicate-writer risk. All remaining original files will be separately rehashed against official remote digests during publish, in addition to fresh/original equality.
- `2026-11-23 17:57` 17:55:58EST process probe: auditPID780754 uses25.3%CPU and waits in poll_schedule_timeout (network), RSS/local operations not the bottleneck; no GPU inference. Penultimate2.24GB shard completed with correct official SHA256 after201s. Final1.63GB shard at1.01GB by17:56:49EST, ~15.96MiB/s, ~37s estimated remaining before publication/hash checks.
- `2026-11-23 18:02` 17:57:15EST all17 fresh HTTP files passed official digest/size,12,439,994,645bytes at23.89MiB/s average. Local tool session33819 returned143 during shared publication; allocated-node inspection18:01:04EST confirms Slurm step16051488.17 and PythonPID780754 still RUNNING,10/17 original+fresh+official comparisons saved. Therefore no second writer or re-download was started; monitoring saved progress. Initial under2min publish estimate was optimistic because shared storage copying/hashing is slower than node-local reads.
- `2026-11-23 18:06` Completed18:05:30EST: Slurm step16051488.17 COMPLETED0:0 after16m32s; all17 inference files(12,439,994,645bytes) independently match official metadata for both original and fresh snapshots and match each other; zero mismatches. Normalization SHA256493863de57fd3bf73359be2c4f75128e652e35c304e941986ad55f4d26dce514. Final immutable provenance.json SHA256cea19e73e0c26c7e56a6417acb3b493541f5d336d6648e3c0b131a94998f8a9e. Baseline agent notified of isolated fresh snapshot and receipt to proceed with captured-observation/RNG action equality probe then250episodes. File integrity passes; no model quality or evaluator correctness claim follows from identity alone.

## Summary

| Check | Result | Status |
|---|---|---|
| Original checkpoint against freshly fetched official inventory | **17/17 files; zero mismatches** | done |
| Isolated fresh download against official inventory | **17/17 files; 12,439,994,645 bytes** | done |
| Original vs fresh SHA256/size | **Byte-identical across all inference files** | done |
| Normalization provenance | Official file confirmed | done |

## Interpretation

The installed inference checkpoint is intact and identical to the released pinned Hugging Face snapshot, including its normalization. Local weight corruption, incomplete download, and locally altered normalization are excluded within this17-file inference scope. This does not establish correctness of the published training pipeline, observation/action interface, or evaluation protocol.

The isolated fresh copy is available at `.runtime/checkpoints/pi05_vla_arena-official-redownload-20261123`. The immutable receipt is `reports/pi05-checkpoint-provenance-20261123/provenance.json` with SHA256 `cea19e73e0c26c7e56a6417acb3b493541f5d336d6648e3c0b131a94998f8a9e`; the narrative report is `checkpoint-integrity.md` in that directory. The separately owned expanded baseline now gates fresh model loading and250scored episodes on this receipt and a captured-observation/RNG action equality probe. No inference was performed by this audit.
