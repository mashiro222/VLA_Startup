#!/usr/bin/env bash
#SBATCH --job-name=critic-target-debug
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=gpu-h200
#SBATCH --constraint=H200
#SBATCH --exclude=atl1-1-02-012-16-0
#SBATCH --qos=inferno
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --signal=B:TERM@120
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup_critic_targets
export PYTHONPATH="$PWD/src"
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export WANDB_ENTITY=gliu386-georgia-institute-of-technology WANDB_PROJECT=cbf-dsrl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run="$PWD/runs/rss-critic-target-ln-debug-20261202"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$run/allocation-gpu.txt"
python - "$run" <<'PY'
import json,os,socket,sys,time
from pathlib import Path
p=Path(sys.argv[1])/'allocation.json'
p.write_text(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],account=os.environ['SLURM_JOB_ACCOUNT'],
    partition=os.environ['SLURM_JOB_PARTITION'],host=socket.gethostname(),time=time.time()),indent=2)+'\n')
PY
# A diagnostic worker failure must not release this dedicated debug allocation.
# The agent can inspect with srun --jobid=<id> --overlap and request a verified
# rerun by creating retry-request. Successful completion releases resources.
child=''
stop_debug() {
  if [[ -n "$child" ]]; then kill -TERM "$child" 2>/dev/null || true; wait "$child" || true; fi
  exit 143
}
trap stop_debug TERM INT
attempt=0
while true; do
  attempt=$((attempt + 1))
  set +e
  (
    set -e
    .runtime/arena/bin/python - <<'PYTEST' > "$run/unit-tests-attempt-$attempt.log" 2>&1
import subprocess
from cbf_dsrl_v2.runner import runtime_env
subprocess.run(['.runtime/arena/bin/python','-m','pytest','-q','tests/test_target_reduction.py','tests/test_layernorm.py','tests/test_dsrl_v2.py'],env=runtime_env(),check=True)
PYTEST
    exec .runtime/arena/bin/python scripts/debug_critic_targets.py run
  ) > "$run/worker-attempt-$attempt.log" 2>&1 &
  child=$!
  wait "$child"
  code=$?
  child=''
  set -e
  python - "$run" "$attempt" "$code" <<'PYSTATE'
import json,os,sys,time
from pathlib import Path
run=Path(sys.argv[1]);code=int(sys.argv[3])
state=dict(job_id=os.environ['SLURM_JOB_ID'],attempt=int(sys.argv[2]),exit_code=code,time=time.time(),
           status='completed' if code==0 else 'worker_failed_allocation_retained')
(run/'allocation-status.json').write_text(json.dumps(state,indent=2)+'\n')
with (run/'worker-attempts.jsonl').open('a') as f:f.write(json.dumps(state)+'\n')
print(json.dumps(state),flush=True)
PYSTATE
  if [[ "$code" == 0 ]]; then exit 0; fi
  echo "Diagnostic failed (exit=$code); H200 allocation retained for agent debugging."
  while [[ ! -e "$run/retry-request" ]]; do
    if [[ -e "$run/release-allocation" ]]; then exit "$code"; fi
    sleep 30
  done
  mv "$run/retry-request" "$run/retry-request-$attempt-consumed"
done
