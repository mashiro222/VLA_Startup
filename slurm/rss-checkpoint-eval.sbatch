#!/usr/bin/env bash
#SBATCH --job-name=rss-method-eval
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=gpu-a100,gpu-h100,gpu-h200,gpu-l40s
#SBATCH --constraint=A100|H100|H200|L40S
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
/usr/bin/python3 -S -B -m unittest discover -s tests -p test_rss_checkpoint_eval.py -v
exec /usr/bin/python3 -S -B scripts/rss_checkpoint_eval.py run "$1"
