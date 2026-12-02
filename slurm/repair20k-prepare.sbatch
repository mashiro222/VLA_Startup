#!/usr/bin/env bash
#SBATCH --job-name=repair20k-validate
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=cpu-small
#SBATCH --qos=inferno
#SBATCH --nice=0
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:20:00
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup_critic_targets
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.runtime/arena/bin/python - <<'PY'
import subprocess
from cbf_dsrl_v2.runner import runtime_env
python='.runtime/arena/bin/python'
subprocess.run([python,'-m','pytest','-q','tests/test_training_extension.py',
    'tests/test_target_reduction.py','tests/test_layernorm.py','tests/test_dsrl_v2.py'],env=runtime_env(),check=True)
for variant in ['B','B-actorLN','C-l001','A']:
    for command in ['prepare','preflight']:
        subprocess.run([python,'scripts/extend_critic_training.py',command,'--variant',variant],
                       env=runtime_env(),check=True)
PY
