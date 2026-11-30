#!/usr/bin/env bash
#SBATCH --job-name=stella-eval
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=gpu-a100,gpu-h100,gpu-h200,gpu-l40s
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@120
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
exec /usr/bin/python3 scripts/stellavla_job.py "$@"
