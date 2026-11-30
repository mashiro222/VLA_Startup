#!/usr/bin/env bash
#SBATCH --job-name=rss-raw150
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=gpu-h200
#SBATCH --qos=inferno
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --signal=B:TERM@120
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
exec .runtime/arena/bin/python scripts/rss_raw150_eval.py run "$1"
