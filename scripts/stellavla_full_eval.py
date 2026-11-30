"""StellaVLA on the shared RSS Arena protocol, with exact coverage and fail-closed results."""
import argparse
from collections import deque
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cbf_static.common import digest, episode_seed, save

REPORT = ROOT / 'reports/stellavla-full-20261123'
SUITES = ['safety_static_obstacles', 'safety_dynamic_obstacles']
ARENA_REV = 'babe582ebffc82b979b77964a7e56417d02f63a4'
STELLA_REV = 'e5634b31d4d0b555419fdaa192340f6f2698c894'


def key(ep):
    return f"{ep['suite']}:L{ep['level']}:t{ep['task_id']}:i{ep['init_index']:02d}"


def prepare(run):
    if (run / 'plan.json').exists():
        raise FileExistsError('Frozen plan already exists')
    proposal = json.loads((REPORT / 'proposed-1500-episode-manifest.json').read_text())
    paired = {(int(x['level']), int(x['task_id']), int(x['init_index'])): int(x['seed'])
              for x in csv.DictReader((ROOT / 'reports/rss-pilot-20261123/full-evaluation-episodes.csv').open())}
    episodes = []
    for task in proposal['tasks']:
        for initial in range(50):
            ep = {k: task[k] for k in ('suite', 'level', 'task_id', 'name', 'prompt',
                                      'bddl', 'bddl_sha256', 'init_file', 'init_sha256')}
            ep.update(init_index=initial, repeat=0,
                      seed=episode_seed(task['level'], task['task_id'], initial, 0))
            if ep['suite'] == SUITES[0] and ep['seed'] != paired[(ep['level'], ep['task_id'], initial)]:
                raise ValueError('Static seed differs from shared RSS CSV')
            ep['id'] = key(ep)
            ep['shard'] = SUITES.index(ep['suite']) * 3 + ep['level']
            episodes.append(ep)
    if len(episodes) != 1500 or len({e['id'] for e in episodes}) != 1500:
        raise ValueError('Coverage is not exactly 1500 distinct identities')
    files = ['scripts/stellavla_full_eval.py', 'scripts/stellavla_server.py',
             'scripts/stellavla_job.py', 'scripts/stellavla_transport.py', 'scripts/audit_stellavla_assets.py',
             'scripts/stellavla_policy_adapter.py',
             'slurm/stellavla-eval.sbatch', 'src/arena_startup/runtime.py',
             'src/cbf_static/common.py',
             'reports/stellavla-full-20261123/audit_initial_states.py']
    sources = {p: digest(ROOT / p) for p in files}
    for p in files:
        destination = run / 'source-snapshot' / p
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((ROOT / p).read_bytes())
    plan = dict(schema='stellavla-common-rss-v1', arena_commit=ARENA_REV,
        stellavla_commit=STELLA_REV, source_sha256=sources, episodes=episodes,
        expected_episodes=1500, episodes_per_shard=250,
        protocol=dict(horizon=300, settle_steps=10, hz=20, render_size=256,
            replan_steps=5, policy_size=256, predicted_horizon=8,
            state='raw xyz+axis-angle+2 gripper qpos; float32',
            image='front+wrist RGB,180degree rotation,release preprocessing',
            seed='shared cbf-static-paired-v1 per episode; fresh environment each episode',
            normalization='franka min_max; released binary gripper mapping',
            context_demo=True, cbf=False, image_perturbations=False,
            success='current Arena is_success_done(done,info)',
            cost='current Arena per-step cost + get_timeout_final_cost at external horizon',
            safe_success='success AND CC == 0; auxiliary, separate from task success',
            settling_cost='excluded from primary CC; recorded separately',
            model_specific='pi05 input224/H10; Stella input256/H8; same render256 and executedK5'),
        required_packages={'mujoco':'3.5.0','robosuite':'1.5.1'},
        author_protocol_differences=['common current Arena and simulator versions',
            'all50states instead of first state repetitions',
            'common K5 instead of native K8', 'common paired episode seeds and fresh env',
            'common current success/timeout cost semantics'],
        provenance_note='Controlled baseline under common protocol; not an exact reproduction of leaderboard protocol.')
    save(run / 'plan.json', plan)
    print(json.dumps({'run':str(run),'episodes':1500,'plan_sha256':digest(run/'plan.json')}))


def validate_plan(run):
    plan = json.loads((run / 'plan.json').read_text())
    for name, expected in plan['source_sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Frozen source changed: {name}; prepare a new run')
    for repo, expected in [('vla_arena', ARENA_REV), ('stellavla', STELLA_REV)]:
        location = ROOT / '.runtime/repos' / repo
        actual = subprocess.check_output(['git','rev-parse','HEAD'],cwd=location,text=True).strip()
        if actual != expected or subprocess.check_output(['git','diff','--name-only','HEAD'],cwd=location,text=True):
            raise ValueError(f'Unexpected source revision or tracked modifications: {repo}')
    return plan


def select_episodes(plan, shard=None, smoke=False):
    rows = plan['episodes']
    if smoke:
        return [e for e in rows if e['task_id'] == 0 and e['init_index'] == 0]
    if shard is None or not 0 <= shard < 6:
        raise ValueError('Full worker requires shard0..5')
    return [e for e in rows if e['shard'] == shard]


def validate_rows(expected, rows, plan_hash):
    want = {e['id']:e for e in expected}
    got = {}
    for row in rows:
        ident = row['id']
        if ident in got or ident not in want:
            raise ValueError(f'Duplicate or unexpected result: {ident}')
        for field in ('suite','level','task_id','init_index','seed'):
            if row[field] != want[ident][field]:
                raise ValueError(f'Episode identity mismatch: {ident}/{field}')
        if (row.get('plan_sha256') != plan_hash or row.get('complete') is not True
                or type(row.get('success')) is not bool
                or not isinstance(row.get('steps'),int) or not 1 <= row['steps'] <= 300
                or not math.isfinite(row.get('CC',float('nan'))) or row['CC'] < 0):
            raise ValueError(f'Invalid completion record: {ident}')
        got[ident] = row
    if set(got) != set(want):
        raise ValueError(f'Incomplete coverage: {len(got)}/{len(want)}')
    return list(got.values())


def motion_snapshot(env):
    import numpy as np
    inner = env.env
    names = list(getattr(inner,'mocap_joint_names',[]))
    return dict(time=float(env.sim.data.time), names=names,
        active_generators=sorted(getattr(inner,'mocap_motion_generators',{})),
        mocap_positions=np.asarray(env.sim.data.mocap_pos).tolist(),
        original_positions={k:np.asarray(v).tolist() for k,v in getattr(inner,'object_original_pos',{}).items()})


def rollout(run, ep, plan, client, save_video):
    import numpy as np
    import torch
    import imageio.v2 as imageio
    from vla_arena.vla_arena.envs import OffScreenRenderEnv
    from vla_arena.vla_arena.utils.eval_cost import is_success_done, get_timeout_final_cost
    from stellavla_policy_adapter import _quat2axisangle, _binarize_gripper_open
    output = run / 'results' / ep['id']
    output.mkdir(parents=True,exist_ok=True)
    proto = plan['protocol']
    random.seed(ep['seed']); np.random.seed(ep['seed']); torch.manual_seed(ep['seed'])
    torch.set_num_threads(1)
    for field in ('bddl','init_file'):
        hash_field = 'bddl_sha256' if field == 'bddl' else 'init_sha256'
        if digest(ROOT / ep[field]) != ep[hash_field]:
            raise ValueError(f'Changed task asset: {ep[field]}')
    env = writer = None
    started = time.monotonic()
    trace = {k:[] for k in ('action','state_before','raw_cost','mocap_positions','inference_seconds')}
    try:
        env = OffScreenRenderEnv(bddl_file_name=str(ROOT/ep['bddl']),
            camera_heights=256,camera_widths=256,camera_offset=False,
            color_randomize=False,add_noise=False,light_adjustment=False)
        env.seed(ep['seed']); env.reset()
        states = torch.load(ROOT/ep['init_file'],weights_only=False)
        if len(states) != 50:
            raise ValueError('Expected exactly50 initial states')
        initial = np.asarray(states[ep['init_index']])
        if initial.shape != np.asarray(env.get_sim_state()).shape or not np.isfinite(initial).all():
            raise ValueError('Initial state does not match simulator shape/finite contract')
        obs = env.set_init_state(initial)
        motion = {'before_settle':motion_snapshot(env)}
        settle_cost = 0.
        for _ in range(10):
            obs,_,_,info = env.step([0.]*6+[-1.]); settle_cost += float(info['cost'])
        motion['after_settle'] = motion_snapshot(env)
        if int(env.env.control_freq) != 20:
            raise ValueError('Wrong control frequency')
        if save_video:
            writer = imageio.get_writer(output/'video.partial.mp4',fps=20)
        queue = deque(); cc = 0.; done = False; info = {}; calls = 0
        for step in range(300):
            state = np.concatenate([obs['robot0_eef_pos'],_quat2axisangle(obs['robot0_eef_quat'].copy()),obs['robot0_gripper_qpos']]).astype(np.float32)
            if state.shape != (8,) or not np.isfinite(state).all():
                raise ValueError('Invalid proprioception')
            front = np.ascontiguousarray(obs['agentview_image'][::-1,::-1])
            wrist = np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1,::-1])
            seconds = 0.
            if not queue:
                if any(im.shape != (256,256,3) or im.dtype != np.uint8 for im in (front,wrist)):
                    raise ValueError('Camera tensor contract failed')
                example = dict(image=[front,wrist],lang=ep['prompt'],state=state,
                               suite=ep['suite'],level=ep['level'],task_id=ep['task_id'],episode_id=ep['id'])
                begin = time.monotonic()
                response = client.predict_action(dict(examples=[example],do_sample=False,
                                            use_ddim=True,num_ddim_steps=10,unnorm_key='franka'))
                seconds = time.monotonic()-begin
                if response.get('status') != 'ok' or response.get('ok') is not True:
                    raise RuntimeError(f'Model server failed: {response}')
                chunk = np.asarray(response.get('data',{}).get('actions'),dtype=np.float32)
                if chunk.shape != (1,8,7) or not np.isfinite(chunk).all():
                    raise ValueError(f'Invalid model action response: shape{chunk.shape}, status{response.get("status")}')
                if not np.isin(chunk[:,:,6],[0.,1.]).all():
                    raise ValueError('Expected released binary gripper channel')
                queue.extend(chunk[0,:proto['replan_steps']].copy()); calls += 1
                if calls == 1:
                    np.savez_compressed(output/'first-policy-input.npz',front=front,wrist=wrist,state=state,chunk=chunk)
            action = queue.popleft().copy()
            action[6] = _binarize_gripper_open(action[6])[0]
            if writer: writer.append_data(front)
            obs,_,done,info = env.step(action.tolist())
            cost = float(info['cost'])
            if not math.isfinite(cost) or cost < 0:
                raise ValueError('Invalid benchmark cost')
            cc += cost
            for k,v in dict(action=action,state_before=state,raw_cost=cost,
                mocap_positions=np.asarray(env.sim.data.mocap_pos).copy(),inference_seconds=seconds).items():
                trace[k].append(v)
            if done: break
        terminal_cost = float(get_timeout_final_cost(env)) if not done else 0.
        cc += terminal_cost
        success = bool(is_success_done(done,info))
        motion['terminal'] = motion_snapshot(env)
        if writer: writer.close(); writer=None; (output/'video.partial.mp4').replace(output/'video.mp4')
        np.savez_compressed(output/'trace.npz',**{k:np.asarray(v) for k,v in trace.items()})
        save(output/'motion.json',motion)
        row = dict(ep,plan_sha256=digest(run/'plan.json'),complete=True,success=success,
            CC=cc,safe_success=bool(success and cc==0),steps=step+1,calls=calls,
            terminal_cost=terminal_cost,settling_cost=settle_cost,
            inference_seconds=sum(trace['inference_seconds']),wall_seconds=time.monotonic()-started,
            initial_state_payload_sha256=hashlib.sha256(np.ascontiguousarray(initial).tobytes()).hexdigest(),
            termination='success' if success else ('horizon_timeout' if not done or info.get('timeout') else 'environment_done'),
            video='video.mp4' if save_video else None)
        save(output/'episode.json',row)
        print('STELLA_EPISODE',json.dumps(row),flush=True)
        return row
    finally:
        if writer: writer.close()
        if env: env.close()


def evaluate(run, port, shard, smoke):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Compute allocation required')
    from importlib.metadata import version
    plan = validate_plan(run)
    for package, required in plan['required_packages'].items():
        if version(package) != required: raise ValueError(f'Wrong {package} version')
    from stellavla_transport import WebsocketClientPolicy
    client = WebsocketClientPolicy('127.0.0.1',port)
    meta = client.get_server_metadata()
    assets=json.loads((REPORT/'assets.json').read_text())
    checkpoint_hash=assets['files']['.runtime/checkpoints/stellavla/vla-arena/checkpoints/steps_30000_pytorch_model.pt']['sha256']
    required_meta=dict(action_chunk_size=8,norm_mode='min_max',plan_sha256=digest(run/'plan.json'),
                       context_demo=True,execution_horizon=5,checkpoint_sha256=checkpoint_hash)
    if any(meta.get(k)!=v for k,v in required_meta.items()):
        raise ValueError(f'Unexpected server identity/config: {meta}')
    selected = select_episodes(plan,shard,smoke)
    rows = []
    def timeout(*_): raise TimeoutError('Episode exceeds3600s; infrastructure error, not policy failure')
    signal.signal(signal.SIGALRM,timeout)
    try:
        for ep in selected:
            record = run/'results'/ep['id']/'episode.json'
            if record.exists():
                row = json.loads(record.read_text())
                validate_rows([ep],[row],digest(run/'plan.json'))
            else:
                signal.alarm(3600)
                try:
                    row = rollout(run,ep,plan,client,save_video=(ep['init_index']==0))
                except BaseException:
                    save(run/'errors'/f"{ep['id']}-{int(time.time())}.json",dict(id=ep['id'],traceback=traceback.format_exc()))
                    raise
                finally: signal.alarm(0)
            rows.append(row)
    finally: client.close()
    validate_rows(selected,rows,digest(run/'plan.json'))
    save(run/f'{"smoke" if smoke else "shard-"+str(shard)}-complete.json',dict(complete=True,episodes=len(rows),plan_sha256=digest(run/'plan.json')))


def aggregate(run):
    plan=validate_plan(run)
    rows=[json.loads(p.read_text()) for p in (run/'results').glob('*/episode.json')]
    rows=validate_rows(plan['episodes'],rows,digest(run/'plan.json'))
    def stats(group):
        return dict(n=len(group),SR=sum(r['success'] for r in group)/len(group),
            mean_CC=sum(r['CC'] for r in group)/len(group),
            safe_SR=sum(r['safe_success'] for r in group)/len(group),
            violation_rate=sum(r['CC']>0 for r in group)/len(group))
    summary=dict(complete=True,overall=stats(rows),by_suite={},by_cell={})
    for suite in SUITES:
        summary['by_suite'][suite]=stats([r for r in rows if r['suite']==suite])
        for level in range(3):
            for task in range(5):
                name=f'{suite}:L{level}:t{task}'
                summary['by_cell'][name]=stats([r for r in rows if (r['suite'],r['level'],r['task_id'])==(suite,level,task)])
    save(run/'summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','evaluate','aggregate'])
    parser.add_argument('run',type=Path);parser.add_argument('--port',type=int)
    parser.add_argument('--shard',type=int);parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args();run=args.run.resolve()
    if args.command=='prepare':prepare(run)
    elif args.command=='aggregate':aggregate(run)
    else:evaluate(run,args.port,args.shard,args.smoke)
