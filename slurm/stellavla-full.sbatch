#!/usr/bin/env bash
#SBATCH --job-name=stella-full
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=gpu-a100,gpu-h100,gpu-h200,gpu-l40s
#SBATCH --constraint=A100|H100|H200|L40S
#SBATCH --qos=inferno
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --array=0-5
#SBATCH --signal=B:TERM@120
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONUNBUFFERED=1
# Qualify the common baseline on protocol integrity, never on its success rate.
# The six-episode Stella smoke is a separate afterok scheduler dependency.
/usr/bin/python3 - <<'PY'
import json
from pathlib import Path
import sys
sys.path.insert(0,'scripts')
from rss_baseline_audit import complete_summary,load_records
from cbf_static.common import digest
baseline=Path('runs/rss-baseline-paired-20261123-002')
if digest(baseline/'manifest.json')!='7d5f0d1bdacaf8513b118b7858f6c8965f26d83fa714e825e39c6df8254d1f9b':
    raise RuntimeError('Unexpected baseline qualification identity')
manifest=json.loads((baseline/'manifest.json').read_text())
summary=json.loads((baseline/'summary.json').read_text())
checked=complete_summary(manifest,load_records(baseline,manifest))
if summary!=checked or checked['coverage']!='complete' or checked['episodes']!=60:
    raise RuntimeError('Full baseline qualification is incomplete')
audit=json.loads((baseline/'policy-audit.json').read_text())
if audit['auto_vs_explicit_norm_equal'] is not True:
    raise RuntimeError('Baseline normalization audit failed')
print('Common baseline gate passed:60 paired diagnostic episodes; no SR threshold',flush=True)
PY
exec /usr/bin/python3 scripts/stellavla_job.py "$1"
