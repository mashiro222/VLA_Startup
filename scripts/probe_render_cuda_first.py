"""Isolated rendering lifecycle probe; runs only inside an existing GPU allocation."""
import argparse
import ctypes
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--worker', action='store_true')
    p.add_argument('--rebind', action='store_true')
    p.add_argument('--cycles', type=int, default=3)
    p.add_argument('--steps', type=int, default=500)
    args = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Requires Slurm GPU allocation')
    if not args.worker:
        from cbf_dsrl_v2.runner import runtime_env
        command = [str(ROOT / '.runtime/arena/bin/python'), '-X', 'faulthandler',
                   str(Path(__file__).resolve()), '--worker'] + sys.argv[1:]
        return subprocess.call(command, env=runtime_env())
    import numpy as np
    import torch
    from OpenGL import EGL, GL
    from vla_arena.vla_arena.envs import OffScreenRenderEnv
    from cbf_dsrl_v2.runner import ep_spec
    torch.set_num_threads(1)
    def emit(**kw):
        print(json.dumps(dict(time=time.time(), pid=os.getpid(), **kw)), flush=True)
    def pointer(p):
        return ctypes.cast(p, ctypes.c_void_p).value
    emit(stage='start', env={k: os.environ.get(k) for k in
         ['SLURM_JOB_ID','SLURM_JOB_GPUS','SLURM_STEP_GPUS','CUDA_VISIBLE_DEVICES','MUJOCO_EGL_DEVICE_ID']},
         gpu=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,pci.bus_id,driver_version','--format=csv'],text=True))
    cfg=json.loads((ROOT/'runs/rss-critic-target-ln-debug-20261202/config.json').read_text())
    catalog=json.loads((ROOT/'runs/rss-critic-target-ln-debug-20261202/catalog.json').read_text())
    row=next(r for r in catalog if int(r['level'])==1 and int(r['task_id'])==0)
    image_hash=hashlib.sha256(); state_hash=hashlib.sha256()
    x=torch.arange(256,device='cuda',dtype=torch.float32)
    x.square().sum().item()
    emit(stage='cuda_initialized_before_egl',torch=torch.__version__,cuda=torch.version.cuda)
    for cycle in range(args.cycles):
        ep=ep_spec(row,10,100)
        np.random.seed(ep['seed'])
        env=OffScreenRenderEnv(bddl_file_name=str(ROOT/row['bddl']),camera_heights=cfg['evaluation']['render_size'],
            camera_widths=cfg['evaluation']['render_size'],camera_offset=False,color_randomize=False,add_noise=False,light_adjustment=False)
        env.seed(ep['seed']);env.reset()
        states=torch.load(ROOT/row['init_file'],weights_only=False)
        obs=env.set_init_state(states[10])
        ctx=env.sim._render_context_offscreen.gl_ctx
        emit(stage='created',cycle=cycle,current=pointer(EGL.eglGetCurrentContext()),own=pointer(ctx._context),
             gl_vendor=str(GL.glGetString(GL.GL_VENDOR)),gl_renderer=str(GL.glGetString(GL.GL_RENDERER)))
        # Exercise CUDA initialization and GC after a valid graphics context.
        for step in range(args.steps):
            if step%50==0:
                gc.collect()
                emit(stage='step',cycle=cycle,step=step,current=pointer(EGL.eglGetCurrentContext()),own=pointer(ctx._context))
            if args.rebind: ctx.make_current()
            obs,_,_,_=env.step([0.]*6+[-1.])
            image_hash.update(obs['agentview_image'].tobytes());image_hash.update(obs['robot0_eye_in_hand_image'].tobytes())
            state_hash.update(env.sim.get_state().flatten().tobytes())
            x.square().sum().item()
        del ctx
        env.close();del env;gc.collect()
        emit(stage='cycle_finished',cycle=cycle)
    emit(stage='completed',image_sha256=image_hash.hexdigest(),state_sha256=state_hash.hexdigest())
    return 0


if __name__ == '__main__':
    sys.exit(main())
