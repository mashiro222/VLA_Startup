#!/usr/bin/env python3
"""Validate manifest-listed Arena initial-state payloads only inside a Slurm allocation.

Usage: python audit_initial_states.py --arena-root /path/to/stellavla-arena
Output verifies files/counts/finiteness/distinctness, not simulator state size.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_payloads(states, np, torch):
    if not isinstance(states, (list, tuple, np.ndarray, torch.Tensor)):
        raise ValueError('Unknown initial-state container; do not iterate metadata keys')
    if len(states) != 50:
        raise ValueError(f'Expected exactly 50 states, received {len(states)}')
    shapes, source_dtypes, state_digests = [], [], []
    for index, value in enumerate(states):
        if isinstance(value, torch.Tensor):
            if value.device.type != 'cpu':
                raise ValueError('Expected CPU initial-state tensor')
            value = value.detach().numpy()
        value = np.asarray(value)
        if value.ndim != 1 or value.size == 0 or value.dtype.kind not in 'fiu' or not np.isfinite(value).all():
            raise ValueError(f'Invalid state {index}: shape={value.shape}, dtype={value.dtype}')
        canonical = np.ascontiguousarray(value, dtype='<f8')
        if not np.isfinite(canonical).all():
            raise ValueError(f'Nonfinite canonical state {index}')
        state_digests.append(hashlib.sha256(str(canonical.shape).encode()+b'\0'+canonical.tobytes()).hexdigest())
        shapes.append(list(value.shape)); source_dtypes.append(str(value.dtype))
    distinct = len(set(state_digests))
    if distinct != 50:
        raise ValueError(f'Expected 50 distinct state payloads, received {distinct}')
    if len({tuple(s) for s in shapes}) != 1:
        raise ValueError('Initial-state shapes vary within a task')
    return {'count':50,'distinct_payloads':distinct,'shape':shapes[0],
            'dtypes':sorted(set(source_dtypes)),'all_finite':True,
            'state_payload_sha256':state_digests,'simulator_shape_compatible':'NOT_TESTED'}


def atomic_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.name,dir=path.parent)
    try:
        with os.fdopen(fd,'w') as handle:
            json.dump(value,handle,indent=2,allow_nan=False);handle.write('\n');handle.flush();os.fsync(handle.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arena-root',required=True,type=Path)
    parser.add_argument('--manifest',type=Path,default=Path(__file__).with_name('proposed-1500-episode-manifest.json'))
    parser.add_argument('--output',type=Path,default=Path(__file__).with_name('initial-state-payload-audit.json'))
    args=parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run this Torch payload audit in a Slurm allocation, not on login')
    import numpy as np
    import torch
    torch.set_num_threads(1)
    manifest=json.loads(args.manifest.read_text())
    expected={(s,l,t) for s in ('safety_static_obstacles','safety_dynamic_obstacles') for l in range(3) for t in range(5)}
    tasks=manifest['tasks'];keys=[(r['suite'],r['level'],r['task_id']) for r in tasks]
    if len(keys)!=30 or set(keys)!=expected:raise ValueError('Manifest task coverage mismatch')
    # Negative controls demonstrate schema/count/duplicate/finite probes reject bad inputs.
    valid=[np.array([i,1.],dtype=np.float64) for i in range(50)]
    bad_nan=[x.copy() for x in valid];bad_nan[0][0]=np.nan
    negative={}
    for name,payload in [('metadata_dict',{'version':1}),('49_states',valid[:-1]),
                         ('duplicate_state',valid[:-1]+[valid[0]]),('nonfinite',bad_nan)]:
        try:validate_payloads(payload,np,torch)
        except ValueError:negative[name]='REJECTED_AS_EXPECTED'
        else:raise AssertionError('Negative control passed: '+name)
    validate_payloads(valid,np,torch)
    result={'schema':'stellavla-initial-state-payload-audit-v1','scope':'state file identity/count/finiteness/distinctness only',
            'slurm_job_id':os.environ['SLURM_JOB_ID'],'arena_root':str(args.arena_root.resolve()),
            'arena_revision_expected':manifest['required_arena_commit'],'manifest_sha256':digest(args.manifest),
            'torch_version':torch.__version__,'numpy_version':np.__version__,
            'negative_controls':negative,'tasks':[],'simulator_instantiation':'NOT_RUN'}
    prefix='.runtime/repos/vla_arena/'
    for row in tasks:
        entry={'task_key':row['key'],'status':'ERROR'}
        try:
            verified={}
            for key,hash_key in [('bddl','bddl_sha256'),('init_file','init_sha256')]:
                if not row[key].startswith(prefix):raise ValueError('Unknown manifest path root')
                path=args.arena_root/row[key][len(prefix):]
                actual=digest(path)
                if actual!=row[hash_key]:raise ValueError('Extracted file hash mismatch: '+str(path))
                verified[key]={'path':str(path.resolve()),'sha256':actual}
            states=torch.load(verified['init_file']['path'],map_location='cpu',weights_only=False)
            entry.update(validate_payloads(states,np,torch));entry.update(status='PASS',verified_files=verified)
        except Exception as error:
            entry['error']=repr(error)
        result['tasks'].append(entry)
        print(json.dumps({k:v for k,v in entry.items() if k not in ('state_payload_sha256','verified_files')}),flush=True)
    result['passed_tasks']=sum(r['status']=='PASS' for r in result['tasks'])
    result['status']='PASS' if result['passed_tasks']==30 else 'FAIL'
    result['verified_distinct_states']=sum(r.get('distinct_payloads',0) for r in result['tasks'])
    atomic_json(args.output,result)
    print(json.dumps({'status':result['status'],'passed_tasks':result['passed_tasks'],
                      'verified_distinct_states':result['verified_distinct_states'],'output':str(args.output)}),flush=True)
    return 0 if result['status']=='PASS' else 1


if __name__=='__main__':
    raise SystemExit(main())
