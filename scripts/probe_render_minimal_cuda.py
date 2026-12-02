"""MuJoCo-only GPU graphics probe; no Arena, PyTorch, policy, or learning."""
import json
import os
import time
import faulthandler
faulthandler.enable()
assert os.environ.get('SLURM_JOB_ID')
os.environ['MUJOCO_GL']='egl'
os.environ['PYOPENGL_PLATFORM']='egl'
import mujoco
import torch
torch.set_num_threads(1)
x=torch.arange(256,device="cuda",dtype=torch.float32)
model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
<light pos="0 0 3"/><geom type="plane" size="5 5 .1" rgba=".3 .3 .3 1"/>
<body pos="0 0 1"><freejoint/><geom type="sphere" size=".2" mass="1" rgba="1 .2 .2 1"/></body>
</worldbody></mujoco>''')
data=mujoco.MjData(model)
for cycle in range(2):
    with mujoco.Renderer(model,height=256,width=256) as renderer:
        for step in range(1000):
            mujoco.mj_step(model,data)
            renderer.update_scene(data)
            rgb=renderer.render()
            x.square().sum().item()
            if step%100==0:
                print(json.dumps(dict(time=time.time(),pid=os.getpid(),cycle=cycle,step=step,mean=float(rgb.mean()))),flush=True)
print(json.dumps(dict(completed=True,frames=2000,time=time.time())),flush=True)
