"""Allocation-only CUDA driver probe; no checkpoint or framework imports."""
import ctypes
import json
import os
import socket
import time

if not os.environ.get('SLURM_JOB_ID'):
    raise RuntimeError('This CUDA probe requires a Slurm allocation')

report = dict(job=os.environ['SLURM_JOB_ID'], host=socket.gethostname(), time=time.time(),
    environment={k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER',
        'SLURM_JOB_GPUS', 'SLURM_STEP_GPUS', 'LD_LIBRARY_PATH')})
try:
    cuda = ctypes.CDLL('libcuda.so.1')
    code = cuda.cuInit(0)
    report['cuInit'] = code
    if code:
        error = ctypes.c_char_p()
        cuda.cuGetErrorName(code, ctypes.byref(error))
        raise RuntimeError(error.value.decode() if error.value else f'CUDA error {code}')
    count = ctypes.c_int()
    code = cuda.cuDeviceGetCount(ctypes.byref(count))
    report.update(cuDeviceGetCount=code, device_count=count.value)
    if code or count.value != 1:
        raise RuntimeError(f'Expected exactly one visible allocated GPU, got code={code}, count={count.value}')
    name = ctypes.create_string_buffer(256)
    code = cuda.cuDeviceGetName(name, len(name), 0)
    if code:
        raise RuntimeError(f'cuDeviceGetName failed: {code}')
    report.update(device_name=name.value.decode(), passed=True)
except Exception as exc:
    report.update(passed=False, error=repr(exc))
print(json.dumps(report), flush=True)
raise SystemExit(0 if report['passed'] else 1)
