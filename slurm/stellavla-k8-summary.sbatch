#!/usr/bin/env bash
#SBATCH --job-name=stella-k8-summary
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=cpu-small
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=runs/stellavla-static-k8-20261128-001/summary-%j.out
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
exec /usr/bin/python3 -S -B scripts/stellavla_k8_static.py finalize runs/stellavla-static-k8-20261128-001
