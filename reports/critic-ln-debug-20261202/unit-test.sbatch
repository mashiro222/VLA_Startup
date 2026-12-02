#!/usr/bin/env bash
#SBATCH --job-name=critic-ln-tests
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=cpu-small
#SBATCH --qos=inferno
#SBATCH --nice=0
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup_critic_ln
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.runtime/arena/bin/python - <<'PY'
import subprocess
from cbf_dsrl_v2.runner import runtime_env
subprocess.run(['.runtime/arena/bin/python','-m','pytest','-q','tests/test_layernorm.py','tests/test_dsrl_v2.py'],env=runtime_env(),check=True)
subprocess.run(['.runtime/arena/bin/python','scripts/debug_critic.py','preflight'],env=runtime_env(),check=True)
PY
