#!/usr/bin/env bash
#SBATCH --job-name=plot-reward-bootstrap
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=cpu-small
#SBATCH --qos=inferno
#SBATCH --nice=0
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup_critic_ln
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.runtime/arena/bin/python scripts/plot_reward_bootstrap_diagnostics.py
