#!/usr/bin/env bash
#SBATCH --job-name=rss-baseline-audit
#SBATCH --account=gts-jli741
#SBATCH --partition=gpu-a100
#SBATCH --qos=inferno
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --signal=B:TERM@90
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
exec .runtime/arena/bin/python scripts/rss_baseline_audit.py run "$1"
