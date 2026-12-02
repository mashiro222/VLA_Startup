#!/usr/bin/env bash
#SBATCH --job-name=critic-ln-debug
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=gpu-h200
#SBATCH --constraint=H200
#SBATCH --qos=inferno
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@120
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup_critic_ln
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export WANDB_ENTITY=gliu386-georgia-institute-of-technology WANDB_PROJECT=cbf-dsrl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run="$PWD/runs/rss-critic-ln-debug-20261202"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$run/allocation-gpu.txt"
python - "$run" <<'PY'
import json,os,socket,sys,time
from pathlib import Path
p=Path(sys.argv[1])/'allocation.json'
p.write_text(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],account=os.environ['SLURM_JOB_ACCOUNT'],
    partition=os.environ['SLURM_JOB_PARTITION'],host=socket.gethostname(),time=time.time()),indent=2)+'\n')
PY
.runtime/arena/bin/python - <<'PY' > "$run/unit-tests.log" 2>&1
import subprocess
from cbf_dsrl_v2.runner import runtime_env
subprocess.run(['.runtime/arena/bin/python','-m','pytest','-q','tests/test_layernorm.py','tests/test_dsrl_v2.py'],env=runtime_env(),check=True)
PY
exec .runtime/arena/bin/python scripts/debug_critic.py run
