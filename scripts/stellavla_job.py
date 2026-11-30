"""Supervise isolated model server and the shared RSS simulator in one GPU allocation."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from arena_startup.runtime import environment
from cbf_static.common import digest,save
from stellavla_full_eval import validate_plan


def main(args):
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('GPU allocation required')
    plan=validate_plan(args.run)
    if not args.smoke:
        gate=json.loads((args.run/'smoke-complete.json').read_text())
        if gate.get('complete') is not True or gate['plan_sha256']!=digest(args.run/'plan.json'):
            raise ValueError('Smoke gate has not passed')
    rt=ROOT/'.runtime';stella=rt/'repos/stellavla'
    worker=os.environ['SLURM_JOB_ID']+'-'+os.environ.get('SLURM_ARRAY_TASK_ID','smoke')
    logs=args.run/'workers';logs.mkdir(parents=True,exist_ok=True)
    env=environment()
    env['PYTHONPATH']=f"{stella}:{stella/'examples/VLA-Arena/eval_files'}:{env['PYTHONPATH']}"
    # Existing simulator is identical to the pi05 baseline. Model has its own Python3.10 env.
    env['HF_HOME']=str(rt/'cache/stellavla-hf')
    env['STELLAVLA_BASE_VLM_OVERRIDE']=str(rt/'checkpoints/stellavla-qwen3-vl-4b')
    env['HF_HUB_OFFLINE']='1';env['TRANSFORMERS_OFFLINE']='1'
    env['MPLCONFIGDIR']+='-'+worker;env['NUMBA_CACHE_DIR']+='-'+worker
    env.pop('MUJOCO_EGL_DEVICE_ID',None)
    server_env=dict(env,PYTHONPATH=str(stella),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    subprocess.run([str(rt/'stellavla-server/bin/python'),str(ROOT/'scripts/audit_stellavla_assets.py'),
                    '--execution-horizon','5','--output',str(logs/f'{worker}-asset-preflight.json')],
                   env=server_env,cwd=ROOT,check=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    ready=logs/f'{worker}-ready.json';ready.unlink(missing_ok=True)
    processes=[];code=1
    provenance=dict(job=os.environ['SLURM_JOB_ID'],worker=worker,hostname=socket.gethostname(),
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),plan_sha256=digest(args.run/'plan.json'),
        started_unix=time.time(),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv'],text=True))
    save(logs/f'{worker}.json',provenance)
    def stop(*_):
        for proc in reversed(processes):
            if proc.poll() is None:proc.terminate()
        raise InterruptedError('Slurm interrupted worker; only atomic episodes count')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        with (logs/f'{worker}-server.log').open('w') as logfile:
            server=subprocess.Popen([str(rt/'stellavla-server/bin/python'),str(ROOT/'scripts/stellavla_server.py'),
                str(args.run),'--port',str(port),'--ready',str(ready)],env=server_env,cwd=ROOT,stdout=logfile,stderr=subprocess.STDOUT)
            processes.append(server);start=time.monotonic();last=-60
            while not ready.exists():
                if server.poll() is not None:raise RuntimeError('Server failed; see server log')
                elapsed=time.monotonic()-start
                if elapsed>1800:raise TimeoutError('Server startup exceeded1800s')
                if elapsed-last>=60:print(f'Stella server loading: {elapsed:.0f}s',flush=True);last=elapsed
                time.sleep(2)
            command=[str(rt/'arena/bin/python'),str(ROOT/'scripts/stellavla_full_eval.py'),
                'evaluate',str(args.run),'--port',str(port)]
            if args.smoke:command.append('--smoke')
            else:command+=['--shard',os.environ['SLURM_ARRAY_TASK_ID']]
            client=subprocess.Popen(command,env=env,cwd=ROOT);processes.append(client)
            code=client.wait()
    finally:
        for proc in reversed(processes):
            if proc.poll() is None:proc.terminate()
            try:proc.wait(timeout=20)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        provenance.update(ended_unix=time.time(),exit_code=code)
        save(logs/f'{worker}.json',provenance)
    return code


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();args.run=args.run.resolve();sys.exit(main(args))
