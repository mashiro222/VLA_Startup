#!/usr/bin/env bash
#SBATCH --job-name=repair20k
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=gpu-h200
#SBATCH --constraint=H200
#SBATCH --qos=inferno
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --exclude=atl1-1-02-012-16-0,atl1-1-02-014-9-0
#SBATCH --signal=B:TERM@120
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup_critic_targets
export EXTEND_VARIANT="${1:?variant required}"
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export WANDB_ENTITY=gliu386-georgia-institute-of-technology WANDB_PROJECT=cbf-dsrl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
run="$PWD/runs/rss-repair20k-20261202-$EXTEND_VARIANT"
nvidia-smi --query-gpu=name,uuid,pci.bus_id,memory.total,driver_version --format=csv > "$run/allocation-gpu.txt"
python - "$run" <<'PY'
import json,os,socket,sys,time
from pathlib import Path
(Path(sys.argv[1])/'allocation.json').write_text(json.dumps(dict(job_id=os.environ['SLURM_JOB_ID'],
    account=os.environ['SLURM_JOB_ACCOUNT'],partition=os.environ['SLURM_JOB_PARTITION'],
    host=socket.gethostname(),time=time.time()),indent=2)+'\n')
PY
child=''
stop_job() {
  if [[ -n "$child" ]]; then kill -TERM "$child" 2>/dev/null || true; wait "$child" || true; fi
  exit 143
}
trap stop_job TERM INT
attempt=0
while true; do
  attempt=$((attempt + 1))
  set +e
  .runtime/arena/bin/python scripts/extend_critic_training.py run > "$run/worker-attempt-$attempt.log" 2>&1 &
  child=$!
  wait "$child"
  code=$?
  child=''
  set -e
  python - "$run" "$attempt" "$code" <<'PY'
import json,os,sys,time
from pathlib import Path
run=Path(sys.argv[1]);code=int(sys.argv[3])
state=dict(job_id=os.environ['SLURM_JOB_ID'],attempt=int(sys.argv[2]),exit_code=code,time=time.time(),
           status='completed' if code==0 else 'worker_failed_allocation_retained')
(run/'allocation-status.json').write_text(json.dumps(state,indent=2)+'\n')
with (run/'worker-attempts.jsonl').open('a') as f:f.write(json.dumps(state)+'\n')
print(json.dumps(state),flush=True)
PY
  if [[ "$code" == 0 ]]; then exit 0; fi
  echo "Worker failed; allocation retained for diagnosis; no automatic scientific-setting changes."
  while [[ ! -e "$run/retry-request" ]]; do
    if [[ -e "$run/release-allocation" ]]; then exit "$code"; fi
    sleep 30
  done
  mv "$run/retry-request" "$run/retry-request-$attempt-consumed"
done
