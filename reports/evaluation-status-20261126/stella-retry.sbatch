#!/usr/bin/env bash
#SBATCH --job-name=stella-recover
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=gpu-h100
#SBATCH --constraint=H100
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=4-5%2
#SBATCH --signal=B:TERM@120
#SBATCH --output=reports/evaluation-status-20261126/stella-%A_%a.log
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
export SLURM_SUBMIT_DIR="$PWD"
exec bash slurm/stellavla-full.sbatch runs/stellavla-common-20261123-002
