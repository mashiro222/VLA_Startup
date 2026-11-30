#!/usr/bin/env bash
#SBATCH --job-name=stella-summary
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=cpu-small
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=reports/evaluation-status-20261126/stella-summary-%j.log
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
exec /usr/bin/python3 -S -B reports/evaluation-status-20261126/finalize_stella.py
