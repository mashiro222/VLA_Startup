#!/usr/bin/env bash
#SBATCH --job-name=reward-ln-bootstrap-probe
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=gpu-h200
#SBATCH --qos=inferno
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:30:00
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup_critic_ln
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
probe_label="${1:-long}"
case "$probe_label" in probe|long) ;; *) exit 2 ;; esac
probe_run="$PWD/runs/rss-reward-ln-bootstrap-$probe_label-20261202"
.runtime/server/bin/python -m cbf_dsrl_v2.tracking sync "$probe_run" \
  --entity gliu386-georgia-institute-of-technology --project cbf-dsrl --mode online --follow \
  > "$probe_run/tracking.log" 2>&1 &
tracking_pid=$!
trap 'kill "$tracking_pid" 2>/dev/null || true' EXIT
.runtime/arena/bin/python - "$probe_label" <<'PY'
import subprocess,sys
from cbf_dsrl_v2.runner import runtime_env
subprocess.run(['.runtime/arena/bin/python','scripts/probe_reward_ln_bootstrap.py','run','--label',sys.argv[1]],env=runtime_env(),check=True)
PY
wait "$tracking_pid"
