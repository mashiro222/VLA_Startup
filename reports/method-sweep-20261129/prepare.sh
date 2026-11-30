#!/usr/bin/env bash
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
export PYTHONPATH="$PWD/src:$PWD/.runtime/cbf_deps"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.runtime/arena/bin/python scripts/rss_method_sweep.py prepare
