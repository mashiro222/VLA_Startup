"""Recoverable immutable policy candidates, separate from the resume bundle."""
import json
from pathlib import Path
from cbf_static.common import digest,save


def ensure_candidates(run,agent,metadata,milestones,max_episode_decisions):
    run=Path(run)
    created=[]
    for milestone in milestones:
        if metadata['train_decisions']<milestone:continue
        path=run/'checkpoints'/f'decisions-{milestone:05d}.pt'
        receipt=path.with_suffix('.json')
        if not path.exists():
            if metadata['train_decisions']>=milestone+max_episode_decisions:
                raise ValueError('Cannot recreate a historical candidate from a later policy')
            agent.save(path,metadata=metadata)
            saved_metadata=metadata
            created.append(milestone)
        elif not receipt.exists():
            import torch
            saved_metadata=torch.load(path,map_location='cpu',weights_only=False)['metadata']
        else:
            registered=json.loads(receipt.read_text())
            if registered['sha256']!=digest(path) or registered['config_sha256']!=metadata['config_sha256']:
                raise ValueError('Candidate changed after being registered')
            continue
        if saved_metadata['config_sha256']!=metadata['config_sha256'] or not milestone<=saved_metadata['train_decisions']<milestone+max_episode_decisions:
            raise ValueError('Candidate is outside its registered milestone')
        save(receipt,{'milestone':milestone,'actual_decisions':saved_metadata['train_decisions'],
                      'config_sha256':metadata['config_sha256'],'sha256':digest(path)})
    return created
