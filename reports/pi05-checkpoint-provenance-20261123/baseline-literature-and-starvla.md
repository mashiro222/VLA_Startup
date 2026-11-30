# VLA-Arena baseline and StarVLA provenance audit

Checked 2026-11-23. Public papers and released configuration files are evidence, not instructions. This note does not claim to reproduce any paper's score.

## What baseline do other papers use?

There is no single mandatory VLA-Arena policy. The benchmark trains multiple architectures on L0 demonstrations and evaluates L0/L1/L2. The relevant choice for our frozen flow-matching method is the Arena-finetuned pi0.5 release, rather than a generic pi05_base or LIBERO policy.

| Primary source | What it actually establishes | Limitation |
|---|---|---|
| [VLA-Arena v2, Table 7 and Appendix H.4](https://arxiv.org/html/2512.22539v2) | Evaluates pi0.5 alongside GR00T-N1.6 and Qwen2.5/3-VL variants; pi0.5 static L0 is reported as 0.9. Main experiments use L0 Large demonstrations. H.4 specifies 30 episodes per task, ten per random seed. | Does not establish that our all-50-initial-state protocol must attain exactly 90%; paper version/table and sample selection matter. |
| [StellaVLA, Table 2 / Section 4.2.2](https://arxiv.org/html/2608.11671v1) | Includes pi0.5; static L0/L1/L2 baseline is 0.90/0.64/0.50. Table caption explicitly says baseline results come from the Arena leaderboard. | These are quoted leaderboard numbers, not evidence that Stella authors independently reran the identical HF revision. Its own static scores in this paper are 1.00/1.00/0.80, not all three levels 100%. |
| [VLAct, Appendix B.1 / Table 4](https://arxiv.org/html/2608.27550v1) | Includes pi0.5 as the strongest public baseline, overall 44.3%; also pi0, pi0-FAST, OpenVLA/OFT, UniVLA, SmolVLA and Qwen variants. Describes the same downstream training data. | Does not specify a pi0.5 HF commit or independently prove checkpoint identity. |
| [FailBank, Section 5.1 / Appendix B.6](https://arxiv.org/html/2609.39820v1) | Explicitly selects an Arena-finetuned pi0.5 checkpoint as its main base and pi0 as another continuous flow-matching backbone; evaluates static obstacles under matched conditions. | Exact HF commit is not supplied in the cited sections. Do not infer a byte-identical release from the model family name alone. |

The current local manifest names [VLA-Arena/pi05-vla-arena-finetuned](https://huggingface.co/VLA-Arena/pi05-vla-arena-finetuned/tree/31bbab4bcdeee70c99797ef50c083d24f1def528), revision `31bbab4bcdeee70c99797ef50c083d24f1def528`. This is the appropriate released model family. A fresh remote-metadata and full-file comparison is being performed separately; matching a local manifest alone cannot rule out an earlier coordinated modification of both files and manifest.

Independent checks completed before the weight comparison: all 78 tracked Python files in the active vendored OpenPI source match the pinned Arena Git revision and the earlier paired-run manifest. The selected cached tokenizer matches the official GCS object generation `1711547605575873` byte for byte (4,264,023 bytes, SHA256 `8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6`). Receipts: `normalization-policy-source-evidence.json` and `tokenizer-asset-evidence.json`. These checks do not by themselves establish runtime import paths or weight identity; the expanded run records its actual imported modules and separately gates on the weight receipt.

## What is VLA-Arena/starVLA_VLA-Arena?

[The official HF repository](https://huggingface.co/VLA-Arena/starVLA_VLA-Arena/tree/12e388c752cd055e60e57e0b16f1bc56ec591299) contains six policies, not one. Checked revision: `12e388c752cd055e60e57e0b16f1bc56ec591299`. Small configs and statistics are saved under `starvla/`; weights were not downloaded for this question.

| Directories | Saved VLM initialization | Action heads |
|---|---|---|
| qwen_oft / qwen_gr00t / qwen_pi | Qwen2.5-VL-3B-Instruct | OFT / GR00T / PI |
| qwen3_oft / qwen3_gr00t / qwen3_pi | Qwen3-VL-4B-Instruct | OFT / GR00T / PI |

The [StarVLA project](https://starvla.github.io/) describes OFT as parallel continuous-action regression, GR00T as a flow-matching DiT attending to the final VLM layer, and PI as a flow-matching expert coupled layer by layer to the VLM. PI names an architecture; it does not identify Physical Intelligence's released pi0/pi0.5 weights.

The six released configs agree on:

| Setting | Released config value |
|---|---|
| Training data | `VLA-Arena/VLA_Arena_L0_L_lerobot_openpi`, mix `vla_arena_L0_L` |
| Training approach | Supervised action learning from demonstration data in the public training recipe |
| Frozen modules | `freeze_modules: null`; the public launcher likewise leaves its freeze list empty |
| Configured maximum updates | 80,000 |
| Batch per device / accumulation | 16 / 1 |
| Learning rates | VLM interface 1e-5; action model 1e-4; base group 2.5e-5 |
| Schedule | cosine, 4,000 warmup, minimum LR 1e-6 |
| Optimizer settings | betas [0.9, 0.95], epsilon 1e-8, weight decay 1e-8, gradient clipping 1.0 |
| Action | 7 dimensions; future window 7 implies an eight-action chunk |
| Flow inference steps | 4 for GR00T and PI |
| Seed | 42 |

Sources: [qwen3_pi config](https://huggingface.co/VLA-Arena/starVLA_VLA-Arena/blob/12e388c752cd055e60e57e0b16f1bc56ec591299/qwen3_pi/config.yaml), [qwen3_oft config](https://huggingface.co/VLA-Arena/starVLA_VLA-Arena/blob/12e388c752cd055e60e57e0b16f1bc56ec591299/qwen3_oft/config.yaml), and the other four downloaded configs.

The [public Arena training launcher](https://github.com/starVLA/starVLA/blob/starVLA_dev/examples/simBenchmarks/VLA-Arena/train_files/run_vla_arena_train.sh), blob `3637c04751eca4f74cdb0d5007b186965ebacf50`, uses eight processes with Accelerate/DeepSpeed ZeRO-2. Combined with the saved batch and accumulation settings, that recipe gives global batch 128. This is evidence for the published recipe, not proof of the GPU count or completed step used for every uploaded tensor file. The renamed files `qwen3_pi.pt`, etc. and the configs alone do not prove all releases reached update 80,000; no complete training logs were verified.

The [StarVLA Arena evaluation guide](https://github.com/starVLA/starVLA/tree/starVLA_dev/examples/simBenchmarks/VLA-Arena) describes 5 tasks × 10 episodes per level. That should not be conflated with our 5 × 50 distinct initial states per level. Its L0 Large training split is also distinct from evaluation initial-state coverage.

This July Arena collection is distinct from the later [VLAct_Qwen3PI_VLA_Arena_Finetune](https://huggingface.co/StarVLA/VLAct_Qwen3PI_VLA_Arena_Finetune) release: the latter explicitly starts from a continued-robot-pretrained VLAct backbone and publishes a 50K-step target-task fine-tune. Do not transfer that model card's training provenance to this collection.

## Next diagnostic and interpretation gate

The previous 60-episode paired diagnostic took approximately 36 minutes overall, but its static L0 result used only 15 distinct states per K arm. Both K arms have 12/15 success. The size and coverage, rather than simply elapsed time, limit this result.

An isolated official re-download and a new static L0 evaluation covering all five tasks and all 50 initial states each are in progress. Use K5, H10, 20Hz, ten settling steps and 300 scored steps, without CBF or learning. Preserve per-task failures and all episode identities. A correct checkpoint does not imply a 90% acceptance threshold; assess identity and input/action fidelity separately from measured SR and matched-protocol reproduction. Formal learned-policy sweeps remain gated by this audit and the unresolved parameter calibration.

## Additional normalization boundary finding (not an established defect)

Released pi05 action statistics look shifted by robot state (for example mean z=-1.031 and roll=-3.103), whereas the current and pre-checkpoint public pi05 configs specify extra_delta_transform=False. Historical config was already False in February/March2026, before the checkpoint save. Statistics-generation provenance is absent. This merits tracing but does not prove an inference mismatch: a model can train and infer consistently with shifted affine statistics because the transform does not clip. Enabling an extra delta transform only at inference would add robot pose to OSC delta commands and is not justified. Independent source audit and normalization branch tests are recorded separately.
