#!/usr/bin/env bash
#SBATCH --job-name=nocbf-validation
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=cpu-small
#SBATCH --qos=inferno
#SBATCH --nice=0
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.runtime/arena/bin/python - <<'PY'
import subprocess
from cbf_dsrl_v2.runner import runtime_env
subprocess.run(['.runtime/arena/bin/python','-m','pytest','-q','tests/test_rss_learned_nocbf.py','tests/test_rss_raw150.py'],env=runtime_env(),check=True)
subprocess.run(['.runtime/arena/bin/python','scripts/rss_learned_nocbf_eval.py','validate','runs/rss-learned-no-cbf-20261202-B-s030'],env=runtime_env(),check=True)
PY
