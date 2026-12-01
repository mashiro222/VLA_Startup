#!/usr/bin/env bash
#SBATCH --job-name=ln-B-s030
#SBATCH --account=gts-jli741-paid
#SBATCH --partition=gpu-h200
#SBATCH --constraint=H200
#SBATCH --qos=inferno
#SBATCH --nice=0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --signal=B:TERM@120
set -euo pipefail
cd /storage/scratch1/1/gliu386/VLA_Startup_critic_ln
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export WANDB_ENTITY=gliu386-georgia-institute-of-technology
export WANDB_PROJECT=cbf-dsrl
run="$1"
mode="$2"
case "$mode" in calibrate|train-eval) ;; *) exit 2 ;; esac
/usr/bin/python3 - "$run" "$mode" <<'PY'
import ctypes, hashlib, json, os, socket, sys, time
from pathlib import Path
run = Path(sys.argv[1])
manifest = json.loads((run/'manifest.json').read_text())
for rel, expected in manifest['launcher_sha256'].items():
    assert hashlib.sha256(Path(rel).read_bytes()).hexdigest() == expected, rel
cuda = ctypes.CDLL('libcuda.so.1')
assert cuda.cuInit(0) == 0, 'CUDA initialization failed'
count = ctypes.c_int()
assert cuda.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value == 1
name = ctypes.create_string_buffer(256)
assert cuda.cuDeviceGetName(name, len(name), 0) == 0
assert 'H200' in name.value.decode(), 'Every phase requires H200'
record = dict(gpu_name=name.value.decode(), host=socket.gethostname(), time=time.time(),
              job_id=os.environ['SLURM_JOB_ID'], account=os.environ['SLURM_JOB_ACCOUNT'],
              partition=os.environ['SLURM_JOB_PARTITION'], mode=sys.argv[2])
(run/f'h200-allocation-{sys.argv[2]}.json').write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record), flush=True)
PY
child=''
stop() {
  if [[ -n "$child" ]]; then kill -TERM "$child" 2>/dev/null || true; wait "$child" || true; fi
  exit 143
}
trap stop TERM INT
phase() {
  .runtime/arena/bin/python -m cbf_dsrl_v2.runner run "$run" --phase "$1" &
  child=$!
  wait "$child"
  child=''
}
if [[ "$mode" == calibrate ]]; then
  phase calibrate
else
  phase train
  phase evaluate
fi
