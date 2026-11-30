"""Released StellaVLA inference with an explicit, checked experiment identity."""
import argparse
import json
import os
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'.runtime/repos/stellavla/examples/VLA-Arena/eval_files'))
from cbf_static.common import digest


def main(args):
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('GPU allocation required')
    from stellavla_k8_static import validate_plan
    validate_plan(args.run)
    import numpy as np
    import torch
    from serve_stellavla import StellaVLAPolicy
    from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer
    random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    checkpoint=ROOT/'.runtime/checkpoints/stellavla/vla-arena/checkpoints/steps_30000_pytorch_model.pt'
    assets=json.loads((ROOT/'reports/stellavla-full-20261123/assets.json').read_text())
    record=assets['files'][str(checkpoint.relative_to(ROOT))]
    if checkpoint.stat().st_size!=record['bytes']:raise ValueError('Checkpoint size changed')
    policy=StellaVLAPolicy(str(checkpoint),use_context_demo=True,no_demo=False,
        max_subgoals=10,demo_pack=str(ROOT/'.runtime/stellavla-demo-pack'))
    if policy.chunk_len!=8:raise ValueError('Expected H8 model')
    metadata=dict(server_kind='stellavla_common_rss',env='vla_arena',
        action_chunk_size=8,gripper_passthrough=False,norm_mode='min_max',
        plan_sha256=digest(args.run/'plan.json'),checkpoint_sha256=record['sha256'],
        context_demo=True,execution_horizon=8)
    server=WebsocketPolicyServer(policy=policy,host='127.0.0.1',port=args.port,
        idle_timeout=-1,metadata=metadata)
    args.ready.write_text(json.dumps(metadata)+'\n')
    server.serve_forever()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path)
    parser.add_argument('--port',type=int,required=True);parser.add_argument('--ready',type=Path,required=True)
    main(parser.parse_args())
