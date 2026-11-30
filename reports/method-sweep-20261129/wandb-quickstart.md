# Connect this sweep to W&B

1. Sign into https://wandb.ai and create/open a project. Its URL identifies `entity/project`.
2. In your PACE terminal, run `/storage/scratch1/1/gliu386/VLA_Startup/.runtime/server/bin/wandb login` and paste the API key into that interactive prompt. Do not place it in chat, repository files, or a job script.
3. Provide the project URL. Existing local runs can be mirrored after authentication; there is no need to rerun training.

The journal is local and authoritative: each run has `tracking/events.jsonl`, `tracking/summary.json`, per-phase episode JSON/CSV tables, and a stable W&B run ID. Every calibration, development, and final-test episode is saved separately. `checkpoints/` contains immutable candidates and the resumable `latest.pt` bundle.

The normal GPU jobs run the mirror as a separate process. Without a destination/authentication, it writes offline. For a later authenticated replay, invoke this on a CPU allocation (replace ENTITY, PROJECT and RUN_DIR):

```bash
cd /storage/scratch1/1/gliu386/VLA_Startup
PYTHONPATH="$PWD/src" .runtime/server/bin/python -m cbf_dsrl_v2.tracking sync RUN_DIR --entity ENTITY --project PROJECT --mode online
```

Do not upload every overlapping offline spool with `wandb sync`; replay the canonical journal so the single logical run resumes with its stable identity. Evaluation tables, aggregate metrics and summaries are supported, in addition to training curves.

Official reference: https://docs.coreweave.com/products/wandb/track/log/log-tables
