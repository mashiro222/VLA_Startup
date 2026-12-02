"""Compare rendering with CUDA arithmetic isolated in a separate process."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cbf_dsrl_v2.runner import runtime_env

if not os.environ.get('SLURM_JOB_ID'):
    raise RuntimeError('Requires existing GPU allocation')
python = str(ROOT / '.runtime/arena/bin/python')
code = '''
import torch,time,json
torch.set_num_threads(1)
x=torch.arange(256,device='cuda',dtype=torch.float32)
print(json.dumps(dict(ready=True,gpu=torch.cuda.get_device_name(0))),flush=True)
while True:
    x.square().sum().item()
    time.sleep(.01)
'''
child = subprocess.Popen([python, '-u', '-c', code], env=runtime_env(), stdout=subprocess.PIPE, text=True)
try:
    line = child.stdout.readline()
    if not line or not json.loads(line).get('ready'):
        raise RuntimeError('CUDA child did not initialize')
    print('separate_cuda_child ' + line.strip(), flush=True)
    result = subprocess.run([python, str(ROOT / 'scripts/probe_render_no_cuda.py'),
                             '--cycles', '2', '--steps', '500'], env=runtime_env())
    if child.poll() is not None:
        raise RuntimeError('CUDA child exited during rendering probe')
    raise SystemExit(result.returncode)
finally:
    child.terminate()
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.kill(); child.wait()
