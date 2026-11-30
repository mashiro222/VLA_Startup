#!/usr/bin/env bash
#SBATCH --job-name=stella-static-k8
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=gpu-a100,gpu-h100,gpu-h200,gpu-l40s
#SBATCH --constraint=A100|H100|H200|L40S
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-2%3
#SBATCH --exclude=atl1-1-03-010-1-0
#SBATCH --signal=B:TERM@120
#SBATCH --output=runs/stellavla-static-k8-20261128-001/slurm-%A_%a.out
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
export PYTHONUNBUFFERED=1
exec /usr/bin/python3 -B scripts/stellavla_k8_job.py runs/stellavla-static-k8-20261128-001
