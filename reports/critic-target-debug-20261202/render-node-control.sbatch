#!/usr/bin/env bash
#SBATCH --job-name=render-node-control
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=gpu-h200
#SBATCH --constraint=H200
#SBATCH --qos=inferno
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --exclude=atl1-1-02-012-16-0
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup_critic_targets
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
.runtime/arena/bin/python scripts/probe_render_context.py --cycles 2 --steps 500
