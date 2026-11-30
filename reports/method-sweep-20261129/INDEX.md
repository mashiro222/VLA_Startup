# RSS method sweep — 2026-11-29

Shared frozen-policy calibration: H200, five L1 tasks × IDs10–14 × two seeds = 50 episodes. Each B sigma recomputes its own d from these identical trajectories.
Training: five L1 tasks, IDs10–39, 5000 decisions, seed7. Candidate checkpoints at the first episode boundary at/after2500 and5000.
Development: L0/L1 × five tasks × IDs40–49 =100 episodes per candidate. Selection: safe_SR, SR, lower CC, lower correction, earlier milestone.
Final test: L0/L1/L2 × five tasks × IDs0–9 × one seed =150 episodes, H200. One training seed: exploratory comparison.
Training hardware is flexible; every calibration/development/test uses H200. All jobs inferno, nice0. See jobs.json for exact commands and dependencies.
W&B is an optional mirror. Local episode JSON/NPZ, tracking JSONL, CSV and checkpoint receipts are authoritative.

| Variant | σ | λ | Status | Jobs | Safe SR | SR | CC | Artifacts |
|---|---:|---:|---|---|---:|---:|---:|---|
| B-s020 | 0.2 | auto | stage_failed:train | calibrate:16349004; train:16349007; evaluate:16349008 |  |  |  | [run](/storage/scratch1/1/gliu386/VLA_Startup/runs/rss-method-20261129-B-s020) |
| B-s030 | 0.3 | auto | submitted | train:16349009; evaluate:16349010 |  |  |  | [run](/storage/scratch1/1/gliu386/VLA_Startup/runs/rss-method-20261129-B-s030) |
| B-s050 | 0.5 | auto | submitted | train:16349012; evaluate:16349013 |  |  |  | [run](/storage/scratch1/1/gliu386/VLA_Startup/runs/rss-method-20261129-B-s050) |
| C-l010 | 0.5 | 0.1 | submitted | train:16352308; evaluate:16352309 |  |  |  | [run](/storage/scratch1/1/gliu386/VLA_Startup/runs/rss-method-20261129-C-l010) |
| C-l100 | 0.5 | 1.0 | training_complete | train:16349016; evaluate:16349017 |  |  |  | [run](/storage/scratch1/1/gliu386/VLA_Startup/runs/rss-method-20261129-C-l100) |
| C-l1000 | 0.5 | 10.0 | training_complete | train:16349018; evaluate:16349019 |  |  |  | [run](/storage/scratch1/1/gliu386/VLA_Startup/runs/rss-method-20261129-C-l1000) |
| baseline | 0.5 | 0.0 | completed | evaluate:16349020 | 0.6533333333333333 | 0.68 | 16.26 | [run](/storage/scratch1/1/gliu386/VLA_Startup/runs/rss-method-20261129-baseline) |
| A | 0.5 | 0.0 | training_complete | train:16349021; evaluate:16349022 |  |  |  | [run](/storage/scratch1/1/gliu386/VLA_Startup/runs/rss-method-20261129-A) |

Refresh: `python scripts/rss_method_sweep.py index`. This reads saved results; Slurm states are queried separately.
