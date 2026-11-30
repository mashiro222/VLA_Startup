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
from stellavla_k8_static import validate_plan, select


def main(args):
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('GPU allocation required')
    plan=validate_plan(args.run)
    selected=select(plan,int(os.environ['SLURM_ARRAY_TASK_ID']))
    # Previous K5 qualification is validated by validate_plan; new K8 runtime gates apply to each episode.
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
    with (logs/f'{worker}-cuda-preflight.json').open('w') as probe:
        subprocess.run([sys.executable,'-S','-B',str(ROOT/'reports/evaluation-status-20261126/cuda_probe.py')],env=env,cwd=ROOT,stdout=probe,check=True,timeout=90)
    subprocess.run([str(rt/'stellavla-server/bin/python'),str(ROOT/'scripts/audit_stellavla_assets.py'),
                    '--execution-horizon','8','--output',str(logs/f'{worker}-asset-preflight.json')],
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
            server=subprocess.Popen([str(rt/'stellavla-server/bin/python'),str(ROOT/'scripts/stellavla_k8_server.py'),
                str(args.run),'--port',str(port),'--ready',str(ready)],env=server_env,cwd=ROOT,stdout=logfile,stderr=subprocess.STDOUT)
            processes.append(server);start=time.monotonic();last=-60
            while not ready.exists():
                if server.poll() is not None:raise RuntimeError('Server failed; see server log')
                elapsed=time.monotonic()-start
                if elapsed>1800:raise TimeoutError('Server startup exceeded1800s')
                if elapsed-last>=60:print(f'Stella server loading: {elapsed:.0f}s',flush=True);last=elapsed
                time.sleep(2)
            command=[str(rt/'arena/bin/python'),str(ROOT/'scripts/stellavla_k8_static.py'),
                'evaluate',str(args.run),'--port',str(port)]
            command+=['--shard',os.environ['SLURM_ARRAY_TASK_ID']]
            client=subprocess.Popen(command,env=env,cwd=ROOT);processes.append(client)
            eval_start=time.monotonic()
            initial_done=sum((args.run/'results'/ep['id']/'episode.json').exists() for ep in selected)
            while client.poll() is None:
                completed=sum((args.run/'results'/ep['id']/'episode.json').exists() for ep in selected)
                elapsed=time.monotonic()-eval_start
                rate=(completed-initial_done)/max(elapsed,1e-6)
                gpu=subprocess.run(['nvidia-smi','--query-gpu=name,uuid,utilization.gpu,memory.used','--format=csv'],capture_output=True,text=True,timeout=20)
                progress=dict(job=os.environ['SLURM_JOB_ID'],worker=worker,shard=int(os.environ['SLURM_ARRAY_TASK_ID']),
                    completed=completed,total=250,elapsed_seconds=elapsed,episodes_per_second=rate,
                    estimated_remaining_seconds=(250-completed)/rate if rate>0 else None,
                    visible_gpu_utilization=gpu.stdout.strip(),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
                save(logs/f'{worker}-progress.json',progress)
                print('K8_PROGRESS',json.dumps(progress),flush=True)
                try:client.wait(timeout=60)
                except subprocess.TimeoutExpired:pass
            code=client.returncode
    finally:
        for proc in reversed(processes):
            if proc.poll() is None:proc.terminate()
            try:proc.wait(timeout=20)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        provenance.update(ended_unix=time.time(),exit_code=code)
        save(logs/f'{worker}.json',provenance)
    return code


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path)
    args=parser.parse_args();args.run=args.run.resolve();sys.exit(main(args))
