#!/usr/bin/env bash
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
export SLURM_SUBMIT_DIR="$PWD"
export PYTHONPATH="$PWD/src:$PWD/scripts"
export PYTHONUNBUFFERED=1
exec /usr/bin/python3 -S -B reports/pi05-repeatability-20261123/run_legacy_h200.py
