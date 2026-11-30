"""Execute exact AST-selected pure upstream functions; never import torch/model."""
import ast
import copy
import hashlib
import json
import logging
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import Any, Dict, Optional
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / '.runtime/repos/stellavla'
OUT = Path(__file__).parent

def extract(path, name, class_name=None):
    tree = ast.parse((SOURCE / path).read_text())
    nodes = tree.body
    if class_name:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == class_name).body
    node = copy.deepcopy(next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name))
    node.decorator_list = []
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    ns = {'np': np, 'math': math, 'Optional': Optional, 'Dict': Dict, 'Any': Any,
          'logging': logging, 'log': logging.getLogger('probe')}
    exec(compile(module, str(path), 'exec'), ns)
    return ns[name], ns

serve = 'examples/VLA-Arena/eval_files/serve_stellavla.py'
describe, describe_ns = extract(serve, '_describe_robot_state')
for node in ast.parse((SOURCE / serve).read_text()).body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id.startswith('_GRIP_QPOS_'):
        describe_ns[node.targets[0].id] = ast.literal_eval(node.value)
binarize, _ = extract('examples/VLA-Arena/eval_files/eval_vla_arena.py', '_binarize_gripper_open')
pack, ns = extract(serve, '_pack_payload', 'StellaVLAPolicy')
normlang, _ = extract(serve, '_norm_lang'); ns['_norm_lang'] = normlang
route, _ = extract('deployment/model_server/tools/websocket_policy_server.py', '_route_message', 'WebsocketPolicyServer')
result = {'scope': 'Exact source pure functions, synthetic inputs, no model/GPU/simulator', 'checks': {}}
result['source_sha256'] = {name: hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() for name in [
    serve, 'examples/VLA-Arena/eval_files/eval_vla_arena.py',
    'deployment/model_server/tools/websocket_policy_server.py']}
r = result['checks']
r['state_second_finger_open'] = describe([.1,.2,.3,math.pi,0,0,0,-.04])
r['state_first_finger_ignored'] = describe([.1,.2,.3,math.pi,0,0,.04,0])
assert 'gripper open 100%' in r['state_second_finger_open']
assert 'gripper open 0%' in r['state_first_finger_ignored']
r['client_gripper_mapping'] = {str(x): float(binarize(x)[0]) for x in [0.,.49,.5,1.]}
assert r['client_gripper_mapping'] == {'0.0': -1., '0.49': -1., '0.5': 1., '1.0': 1.}
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp)
    Image.new('RGB',(8,8),'red').save(root/'red.png')
    Image.new('RGB',(8,8),'blue').save(root/'blue.png')
    demo={'frames':['red.png'],'demo_unit':'d0','demo_ep_idx':0, 'demo_instruction':'pick red',
          'demo_frame_states':['state0'],'demo_initial_state':'s0','demo_final_state':'s1',
          'demo_task_plan':'one step','demo_subtask_summary':'red motion'}
    cell={'instruction_norm':'pick red','demos':[demo]}
    policy=SimpleNamespace(_demo_pack={'cells':{'static|L0|t0':cell}}, _demo_pack_root=root, _demo_cache={})
    exact=pack(policy,'static',0,0,'pick red')
    fallback=pack(policy,'dynamic',2,4,' PICK   RED ')
    r['wrong_cell_same_instruction_uses_fallback']=fallback is exact
    assert r['wrong_cell_same_instruction_uses_fallback']
    r['unknown_cell_and_instruction_returns_none']=pack(policy,'unknown',0,0,'missing') is None
    assert r['unknown_cell_and_instruction_returns_none']
    bad=copy.deepcopy(cell);bad['demos'][0].update(frames=['missing.png'],demo_unit='broken')
    policy._demo_pack['cells']['static|L0|t1']=bad
    r['known_broken_missing_png_returns_none']=pack(policy,'static',0,1,'x') is None
    assert r['known_broken_missing_png_returns_none']
    # A reused identity is safe only when its entire payload is the same.
    conflicting=copy.deepcopy(cell);conflicting['demos'][0]['frames']=['blue.png']
    policy._demo_pack['cells']['static|L0|t2']=conflicting
    cached=pack(policy,'static',0,2,'x')
    r['conflicting_same_identity_returns_first_payload']=cached['demo_frames'][0].getpixel((0,0))==(255,0,0)
    assert r['conflicting_same_identity_returns_first_payload']

stats=json.loads((ROOT/'.runtime/checkpoints/stellavla/vla-arena/dataset_statistics.json').read_text())
raw=np.load(ROOT/'.runtime/training/arena_l0/packed/actions.npy',mmap_mode='r')
measured={'mean':raw.mean(0), 'std':raw.std(0), 'min':raw.min(0), 'max':raw.max(0),
          'q01':np.quantile(raw,.01,axis=0), 'q99':np.quantile(raw,.99,axis=0)}
result['normalization_vs_local_official_dataset']={'frames':len(raw),
    'max_absolute_difference':{key:float(np.max(np.abs(value-np.asarray(stats['franka']['action'][key]))))
                               for key,value in measured.items()},
    'note':'Numeric equality does not establish the exact original training conversion or split.'}
normalized=np.zeros((1,8,7),np.float32)
normalized[...,6]=1
policy=SimpleNamespace(norm_stats=stats,predict_action=lambda **kw:{'normalized_actions':normalized.copy()})
server=SimpleNamespace(_policy=policy,_metadata={'norm_mode':'min_max','gripper_passthrough':False})
full=route(server,{'unnorm_key':'franka'})
assert full['data']['actions'].shape==(1,8,7)
r['minmax_normalized_zero_decoded_action']=full['data']['actions'][0,0].tolist()
server._metadata['norm_mode']='q99'
q99=route(server,{'unnorm_key':'franka'})
r['q99_normalized_zero_decoded_action']=q99['data']['actions'][0,0].tolist()
assert q99['data']['actions'][0,0,3]==0 and full['data']['actions'][0,0,3]>.3
server._metadata['norm_mode']='min_max'
failed=route(server,{'unnorm_key':'known_missing_key'})
r['known_broken_stats_response_ok_but_missing_actions']=(failed['status']=='ok' and 'actions' not in failed['data'])
assert r['known_broken_stats_response_ok_but_missing_actions']
assert 'torch' not in __import__('sys').modules
result['torch_imported']=False
(OUT/'source-boundary-probes.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
