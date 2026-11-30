#!/usr/bin/env bash
#SBATCH --job-name=pi05-recover
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=gpu-h200
#SBATCH --constraint=H200
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=reports/evaluation-status-20261126/pi05-%j.log
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
export SLURM_SUBMIT_DIR="$PWD"
export PYTHONPATH="$PWD/src:$PWD/scripts"
export PYTHONUNBUFFERED=1
exec /usr/bin/python3 -S -B reports/evaluation-status-20261126/run_legacy_h200_retry.py
