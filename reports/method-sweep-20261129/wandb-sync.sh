#!/usr/bin/env bash
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
export PYTHONPATH="$PWD/src"
export WANDB_ENTITY=gliu386-georgia-institute-of-technology
export WANDB_PROJECT=cbf-dsrl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for variant in B-s020 B-s030 B-s050 C-l010 C-l100 C-l1000 baseline A; do
    .runtime/server/bin/python -m cbf_dsrl_v2.tracking sync "runs/rss-method-20261129-${variant}" --mode online
done
python scripts/rss_method_sweep.py index
