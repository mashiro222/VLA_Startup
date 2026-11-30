#!/usr/bin/env bash
#SBATCH --job-name=rss-dsrl-v2
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=gpu-h200
#SBATCH --qos=inferno
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@120
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
printf 'Job %s account %s partition %s node %s phase %s\n' "$SLURM_JOB_ID" "$SLURM_JOB_ACCOUNT" "$SLURM_JOB_PARTITION" "$(hostname)" "$2"
exec .runtime/arena/bin/python -m cbf_dsrl_v2.runner run "$1" --phase "$2"
