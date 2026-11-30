#!/usr/bin/env bash
#SBATCH --job-name=rss-dsrl
#SBATCH --account=gts-jli741
#SBATCH --partition=gpu-a100
#SBATCH --qos=inferno
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@120
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
printf 'Job %s account %s partition %s node %s\n' "$SLURM_JOB_ID" "$SLURM_JOB_ACCOUNT" "$SLURM_JOB_PARTITION" "$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec .runtime/arena/bin/python -m cbf_dsrl.runner run "$1"
