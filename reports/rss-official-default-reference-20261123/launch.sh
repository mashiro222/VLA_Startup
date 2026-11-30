#!/usr/bin/env bash
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
export SLURM_SUBMIT_DIR="$PWD"
export PYTHONPATH="$PWD/src:$PWD/scripts"
export PYTHONUNBUFFERED=1
printf 'Native default reference launch %s job=%s step=%s account=%s partition=%s node=%s\n' "$(date -Is)" "$SLURM_JOB_ID" "$SLURM_STEP_ID" "$SLURM_JOB_ACCOUNT" "$SLURM_JOB_PARTITION" "$(hostname)"
exec .runtime/arena/bin/python scripts/rss_official_default_reference.py run runs/rss-official-default-reference-20261123-001
