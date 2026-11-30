# pi0.5 Arena checkpoint identity audit

**PASS: all 17 inference files (12,439,994,645 bytes) match the freshly fetched official pinned Hugging Face inventory.** The installed checkpoint and the isolated fresh download are byte-identical. Zero mismatches were found.

- Official repository: https://huggingface.co/VLA-Arena/pi05-vla-arena-finetuned/tree/31bbab4bcdeee70c99797ef50c083d24f1def528
- Pinned revision: `31bbab4bcdeee70c99797ef50c083d24f1def528`.
- Original snapshot (read only): `/storage/scratch1/1/gliu386/VLA_Startup/.runtime/checkpoints/pi05_vla_arena`.
- Fresh snapshot: `/storage/scratch1/1/gliu386/VLA_Startup/.runtime/checkpoints/pi05_vla_arena-official-redownload-20261123`.
- Final machine-readable receipt: `provenance.json`; SHA256 `cea19e73e0c26c7e56a6417acb3b493541f5d336d6648e3c0b131a94998f8a9e`.
- Official metadata payload SHA256: `93006614521f297bdc6b0b487f40c25752873f92dae9cdd36b4239b7193d7612`.
- Audit implementation: `verify_official_snapshot_http.py`; SHA256 `77eb2ba5a8fe01c75815888405ecc0139ce392ca46874047755feacf23266ba7`.
- Runtime: existing Slurm allocation `16051488`, host `atl1-1-03-020-18-0.pace.gatech.edu`, one CPU, no model forward pass or GPU computation.

## Checks and evidence

Fresh HTTPS requests retrieved official metadata and every inference byte from the pinned revision without consulting the local Hugging Face cache. The downloaded bytes were checked against the API inventory before publication. During publication, both the new shared snapshot and every original file were read independently and compared directly with the official digest and size. Large LFS files use official SHA256; ordinary Git files use Git blob SHA1. SHA256 was additionally measured for all files in both local copies.

`official-hf-metadata.json` and `official-hf-metadata-receipt.json` preserve the remote inventory and HTTP response evidence. `fresh-download.json` preserves the independently verified fresh download. `events.jsonl` records timestamps and per-file verification. `integrity-summary.json` is a compact derived gate; `provenance.json` remains the immutable source receipt.

The normalization file is included in both remote and local comparisons. Its SHA256 is `493863de57fd3bf73359be2c4f75128e652e35c304e941986ad55f4d26dce514`. The installed normalization contents therefore come from this official release; changing them would be a separate experimental intervention.

The inference selection is `assets/**`, `params/**`, and `_CHECKPOINT_METADATA`. Excluded: 24 repository files totaling 32,398,999,207 bytes, comprising optimizer/train-state files and `.gitattributes`; these are not loaded for inference.

Fresh HTTP transfer completed in 496.5 seconds (23.89 MiB/s). Negative controls rejected both an incorrect digest and an incorrect byte count. The original checkpoint was not modified.

## Operational observations

The first Python environment startup stalled on shared-storage I/O and its step was canceled; its partial evidence is preserved under `attempt1/`. The successful audit used node-local `/usr/bin/python3 -S` with only the standard library. Its local tool connection later returned 143, but allocated-node inspection confirmed the original Slurm step and publisher continued normally. No duplicate publisher or second download was started. Shared-storage publication and independent rereading took longer than node-local hashing; completion is established by the final receipt, not the client-session exit status.

## Scope and remaining uncertainty

Confidence is high for file identity at the measured pinned revision. This excludes incomplete download, locally corrupted weights, or locally altered normalization as explanations for the observed baseline. It does not certify the release training data, training correctness, model quality, evaluator preprocessing/action conventions, or task success rate. The independently owned expanded baseline must still load the fresh copy, compare a captured observation/RNG action output, and run its scored episodes. No inference or task-success result is claimed by this file audit.

## File results

| File | Bytes | Original vs official | Fresh vs official | Original vs fresh |
|---|---:|---|---|---|
| `_CHECKPOINT_METADATA` | 454 | PASS | PASS | PASS |
| `assets/VLA_Arena_L0_L_lerobot_openpi/VLA_Arena/norm_stats.json` | 1,948 | PASS | PASS | PASS |
| `params/_METADATA` | 23,497 | PASS | PASS | PASS |
| `params/_sharding` | 18,152 | PASS | PASS | PASS |
| `params/array_metadatas/process_0` | 9,070 | PASS | PASS | PASS |
| `params/d/ac3b887f69d93ce3c57fcf63e3a37832` | 43,186 | PASS | PASS | PASS |
| `params/manifest.ocdbt` | 120 | PASS | PASS | PASS |
| `params/ocdbt.process_0/d/2a9e81dc6c5961907c7f5aedd7671314` | 1,679,856,000 | PASS | PASS | PASS |
| `params/ocdbt.process_0/d/3a74b1b886f0b634e9e41e06a274cbb9` | 2,484,952,709 | PASS | PASS | PASS |
| `params/ocdbt.process_0/d/4dbf013ffa0c6dd24f8b1b7c6b2fc7b2` | 1,835,021,486 | PASS | PASS | PASS |
| `params/ocdbt.process_0/d/6c8735054d8bef939029784508a2e8cd` | 2,272,443,185 | PASS | PASS | PASS |
| `params/ocdbt.process_0/d/b3a517ba2330826f2b80ec574aeeca45` | 297,367,674 | PASS | PASS | PASS |
| `params/ocdbt.process_0/d/cd77ccaedf1b562d1dc098409035fb03` | 1,068 | PASS | PASS | PASS |
| `params/ocdbt.process_0/d/d7a270aa79abbd57bc4b315de46729a4` | 2,239,768,994 | PASS | PASS | PASS |
| `params/ocdbt.process_0/d/e5fce47cda9934429d14b0bf959c4079` | 1,630,485,593 | PASS | PASS | PASS |
| `params/ocdbt.process_0/d/e7bab3ad3aafd0283c4b7bd9a137e949` | 1,083 | PASS | PASS | PASS |
| `params/ocdbt.process_0/manifest.ocdbt` | 426 | PASS | PASS | PASS |
