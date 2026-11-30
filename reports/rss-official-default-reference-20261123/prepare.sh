#!/usr/bin/env bash
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
export SLURM_SUBMIT_DIR="$PWD"
export PYTHONPATH="$PWD/src:$PWD/scripts"
export PYTHONUNBUFFERED=1
exec .runtime/arena/bin/python scripts/rss_official_default_reference.py prepare runs/rss-official-default-reference-20261123-001
