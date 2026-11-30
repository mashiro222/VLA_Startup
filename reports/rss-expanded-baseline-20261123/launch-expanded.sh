#!/usr/bin/env bash
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
export SLURM_SUBMIT_DIR="$PWD"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD/scripts"
printf 'Expanded baseline launch %s job=%s step=%s account=%s partition=%s node=%s\n' "$(date -Is)" "$SLURM_JOB_ID" "$SLURM_STEP_ID" "$SLURM_JOB_ACCOUNT" "$SLURM_JOB_PARTITION" "$(hostname)"
exec .runtime/arena/bin/python scripts/rss_expanded_baseline.py run runs/rss-baseline-l0-fresh250-20261123-001
