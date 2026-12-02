#!/usr/bin/env bash
#SBATCH --job-name=critic-bootstrap-audit
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=cpu-small
#SBATCH --qos=inferno
#SBATCH --nice=0
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup_critic_ln
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
.runtime/arena/bin/python - <<'PY'
import subprocess
from cbf_dsrl_v2.runner import runtime_env
subprocess.run(['.runtime/arena/bin/python', 'scripts/audit_bootstrap_terms.py'], env=runtime_env(), check=True)
PY
