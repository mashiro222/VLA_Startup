#!/usr/bin/env bash
#SBATCH --job-name=rss-method-retry
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=gpu-a100,gpu-h100,gpu-h200,gpu-l40s
#SBATCH --constraint=A100|H100|H200|L40S
#SBATCH --exclude=atl1-1-03-010-1-0
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --signal=B:TERM@120
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
export PYTHONPATH="$PWD/src:$PWD/scripts"
export PYTHONUNBUFFERED=1
exec /usr/bin/python3 -S -B reports/evaluation-status-20261126/run_method_retry.py "$1"
