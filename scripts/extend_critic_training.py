"""Registered 20k A/B continuation and fresh B-actor-LN / fixed-C controls.

The scientific learner and rollout code are unchanged. Trusted checkpoint copies
only rebind run provenance after a strict schedule-only configuration check.
Every learning tensor, optimizer, replay, RNG and dual state is preserved exactly.
"""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import debug_critic_targets as base

ROOT = base.ROOT
GROUP = 'rss-repair20k-20261202'
REPORT = ROOT/'reports/repair20k-20261202'
PARENTS = {'B': ROOT/'runs/rss-critic-target-ln-debug-20261202',
           'A': ROOT/'runs/rss-critic-target-ln-A-20261202'}
VARIANTS = ('B', 'B-actorLN', 'C-l001', 'A')
SCHEDULE_KEYS = ('group', 'variant', 'train_decisions', 'checkpoint_milestones',
                 'debug_development_only')


def config_for(parent, variant):
    cfg = copy.deepcopy(parent)
    d = cfg['dsrl']
    d.update(group=GROUP, variant=variant, train_decisions=20000,
             checkpoint_milestones=[5000, 10000, 15000, 20000],
             debug_development_only=False)
    if variant == 'B-actorLN':
        d['learner']['actor_layer_norm'] = True
    elif variant == 'C-l001':
        d['branch'] = 'C'
        d['learner'].update(lambda_mode='fixed', initial_lambda=.01)
    elif variant not in PARENTS:
        raise ValueError('Unknown variant')
    return cfg


def assert_schedule_only(old, new):
    stripped = copy.deepcopy(new)
    for key in SCHEDULE_KEYS:
        stripped['dsrl'][key] = old['dsrl'][key]
    if stripped != old:
        raise ValueError('Continuation changes more than identity and training/eval schedule')
    if new['dsrl']['train_decisions'] <= old['dsrl']['train_decisions']:
        raise ValueError('Continuation must increase total decisions')


def assert_identical(a, b, path='state'):
    """Exact recursive comparison, including arrays and all optimizer/RNG state."""
    import numpy as np
    import torch
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.dtype != b.dtype or not torch.equal(a, b):
            raise ValueError('Tensor mismatch at '+path)
    elif isinstance(a, np.ndarray):
        if not isinstance(b, np.ndarray) or a.dtype != b.dtype or not np.array_equal(a, b):
            raise ValueError('Array mismatch at '+path)
    elif isinstance(a, dict):
        if not isinstance(b, dict) or a.keys() != b.keys():
            raise ValueError('Mapping mismatch at '+path)
        for key in a: assert_identical(a[key], b[key], path+'.'+str(key))
    elif isinstance(a, (list, tuple)):
        if type(a) != type(b) or len(a) != len(b):
            raise ValueError('Sequence mismatch at '+path)
        for i, (x, y) in enumerate(zip(a, b)): assert_identical(x, y, path+f'[{i}]')
    elif type(a) != type(b) or a != b:
        raise ValueError('Scalar mismatch at '+path)


def rebind_checkpoint(source, destination, old_hash, new_hash, expected_hash):
    """Only trusted project checkpoints, on a compute allocation, never in-place."""
    import torch
    if destination.exists(): raise FileExistsError(destination)
    if base.digest(source) != expected_hash: raise ValueError('Parent checkpoint changed')
    state = torch.load(source, map_location='cpu', weights_only=False)
    if state['metadata']['config_sha256'] != old_hash: raise ValueError('Parent config mismatch')
    state['metadata']['config_sha256'] = new_hash
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix('.tmp')
    torch.save(state, temp)
    restored = torch.load(temp, map_location='cpu', weights_only=False)
    assert_identical(state, restored)
    temp.replace(destination)
    metadata = copy.deepcopy(state['metadata'])
    result = dict(source=str(source), source_sha256=expected_hash,
                  destination=str(destination), destination_sha256=base.digest(destination),
                  original_config_sha256=old_hash, new_config_sha256=new_hash,
                  only_changed_payload_field='metadata.config_sha256',
                  exact_training_state_verified=True, train_decisions=metadata['train_decisions'],
                  episodes=metadata['episodes'], actor_updates=state['actor_updates'],
                  critic_updates=state['critic_updates'], lagrange_multiplier=state['lagrange_multiplier'],
                  replay_size=None if state['replay'] is None else state['replay']['size'])
    del state, restored
    gc.collect()
    if base.digest(source) != expected_hash: raise ValueError('Original checkpoint was modified')
    return result


def prepare(variant):
    if not os.environ.get('SLURM_JOB_ID'): raise RuntimeError('Prepare inside a CPU allocation')
    run = ROOT/'runs'/f'{GROUP}-{variant}'
    if run.exists(): raise FileExistsError(run)
    parent = PARENTS.get(variant, PARENTS['B'])
    old = json.loads((parent/'config.json').read_text())
    old_m = json.loads((parent/'manifest.json').read_text())
    if base.digest(parent/'config.json') != old_m['config_sha256']: raise ValueError('Parent config changed')
    cfg = config_for(old, variant)
    if variant in PARENTS: assert_schedule_only(old, cfg)
    base.save(run/'config.json', cfg)
    shutil.copyfile(parent/'catalog.json', run/'catalog.json')
    launchers = ['scripts/extend_critic_training.py', 'scripts/debug_critic_targets.py',
                 'scripts/audit_final_critic.py', 'slurm/repair20k.sbatch',
                 'slurm/repair20k-prepare.sbatch', 'tests/test_training_extension.py',
                 'reports/method-sweep-20261129/publish_result_tables.py']
    manifest = copy.deepcopy(old_m)
    manifest.update(config_sha256=base.digest(run/'config.json'),
                    catalog_sha256=base.digest(run/'catalog.json'), source_sha256=base.source_manifest(),
                    code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    launcher_sha256={p:base.digest(ROOT/p) for p in launchers},
                    purpose='20k continuation or fresh control; development selection then fixed formal150',
                    parent_run=str(parent), continuation=variant in PARENTS)
    base.save(run/'manifest.json', manifest)
    (run/'slurm').mkdir()
    provenance = []
    if variant in PARENTS:
        source = parent/'checkpoints/latest.pt'
        sha = json.loads((parent/'reload-check.json').read_text())['checkpoint_sha256']
        provenance.append(rebind_checkpoint(source, run/'checkpoints/latest.pt', old_m['config_sha256'], manifest['config_sha256'], sha))
        source = parent/'checkpoints/decisions-05000.pt'
        old_receipt = json.loads(source.with_suffix('.json').read_text())
        provenance.append(rebind_checkpoint(source, run/'checkpoints/decisions-05000.pt', old_m['config_sha256'], manifest['config_sha256'], old_receipt['sha256']))
        base.save(run/'checkpoints/decisions-05000.json', dict(milestone=5000,
            actual_decisions=provenance[-1]['train_decisions'],config_sha256=manifest['config_sha256'],
            sha256=provenance[-1]['destination_sha256']))
        # Preserve prior episode coverage without importing old test/development data.
        shutil.copytree(parent/'training', run/'training')
    base.save(run/'continuation.json', dict(variant=variant, parent=str(parent),
        mode='full-state continuation' if variant in PARENTS else 'fresh initialization',
        checkpoints=provenance, prior_test_data_copied=False))
    tracker = base.LocalTracker(run, config=cfg, group=GROUP, name=f'{GROUP}-{variant}')
    tracker.event('prepared', continuation=variant in PARENTS, parent=str(parent),
                  target_decisions=20000, actor_layer_norm=cfg['dsrl']['learner']['actor_layer_norm'],
                  lambda_mode=cfg['dsrl']['learner']['lambda_mode'],
                  parent_training_decisions=provenance[0]['train_decisions'] if provenance else 0)
    registration = dict(run=str(run), variant=variant, wandb_id=tracker.metadata['id'],
        config_sha256=manifest['config_sha256'], code_commit=manifest['code_commit'],
        continuation=provenance, stages=['full-state/config audit','train to20000','final critic/MC audit',
        'development100 at5000/10000/15000/20000','select by development only','formal150','W&B tables'],
        account='gts-jli741-paid',gpu='H200',time_limit='06:00:00')
    base.save(REPORT/variant/'registration.json', registration)
    base.save(REPORT/variant/'config.json', cfg)
    base.save(REPORT/variant/'manifest.json', manifest)
    print(json.dumps(dict(variant=variant,run=str(run),wandb_id=tracker.metadata['id'],prepared=True)),flush=True)


def configure_runtime(variant):
    base.GROUP = GROUP
    base.RUN = ROOT/'runs'/f'{GROUP}-{variant}'
    base.REPORT = REPORT/variant
    base.__file__ = str(Path(__file__).resolve())


def preflight(variant):
    from cbf_dsrl_v2.runner import validate
    from cbf_dsrl_v2.config import learner_config
    from cbf_dsrl_v2.learner import SACAgent
    cfg, manifest = validate(base.RUN)
    parent = PARENTS.get(variant, PARENTS['B'])
    old = json.loads((parent/'config.json').read_text())
    if cfg != config_for(old, variant): raise ValueError('Unexpected experiment setting changed')
    budget = json.loads(Path(cfg['dsrl']['debug_budget_reference']['path']).read_text())['budget']
    effective = learner_config(cfg['dsrl'], budget)
    checkpoint = base.RUN/'checkpoints/latest.pt'
    if checkpoint.exists():
        agent, replay, meta = SACAgent.load(checkpoint,device='cpu',restore_rng=False)
        if agent.config != effective or replay is None or meta['config_sha256'] != manifest['config_sha256']:
            raise ValueError('Continuation/resume state mismatch')
        if variant == 'A' and agent.lagrange_multiplier != 0: raise ValueError('A lambda must remain zero')
        if variant == 'C-l001' and agent.lagrange_multiplier != .01: raise ValueError('C lambda must remain fixed')
    elif variant in PARENTS:
        raise ValueError('Continuation checkpoint missing; refusing to restart at zero')
    base.save(base.RUN/'extension-preflight.json',dict(passed=True,variant=variant,
        config_sha256=manifest['config_sha256'],resume_present=checkpoint.exists(),budget=budget))


def worker(port):
    import torch
    from cbf_dsrl_v2.runner import evaluate_train
    from cbf_dsrl_v2.learner import SACAgent
    from audit_final_critic import audit
    torch.set_num_threads(1)
    if not torch.cuda.is_available() or 'H200' not in torch.cuda.get_device_name(0): raise RuntimeError('H200 required')
    if not (base.RUN/'training-complete.json').exists(): evaluate_train(base.RUN,port,'train')
    audit_file=base.RUN/'diagnostics/final-critic-audit.json'
    if not audit_file.exists(): audit(base.RUN,audit_file,milestone=20000)
    tracker=base.LocalTracker(base.RUN)
    if not (base.RUN/'diagnostics/final20000-onpolicy-summary.json').exists():
        agent,_,_=SACAgent.load(base.RUN/'checkpoints/decisions-20000.pt',device='cuda',restore_rng=False)
        base.rollout_audit(agent,port,'final20000',tracker)
        del agent;gc.collect();torch.cuda.empty_cache()
    if not (base.RUN/'comparison.json').exists(): evaluate_train(base.RUN,port,'evaluate')
    base.save(base.RUN/'extension-complete.json',dict(complete=True,formal_test_run=True,time=time.time()))


def publish():
    # No failure in cloud publication should rerun a completed simulation.
    script=ROOT/'reports/method-sweep-20261129/publish_result_tables.py'
    receipt=ROOT/'reports/method-sweep-20261129/result-tables'/base.RUN.name/'publication-receipt.json'
    mode='--upload'
    if receipt.exists():
        state=json.loads(receipt.read_text()).get('verification_status')
        if state=='verified': return
        if state in ('upload_finished_verification_pending','cloud_verification_pending'): mode='--verify-only'
    with (base.RUN/'table-publication.log').open('a') as log:
        result=subprocess.run([str(ROOT/'.runtime/server/bin/python'),str(script),base.RUN.name,mode],
            env=base.runtime_env(True),stdout=log,stderr=subprocess.STDOUT)
    base.save(base.RUN/'publication-status.json',dict(exit_code=result.returncode,time=time.time(),
        evaluation_complete=True,receipt=str(receipt)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','preflight','run','worker'])
    p.add_argument('--variant',choices=VARIANTS,default=os.environ.get('EXTEND_VARIANT','B'))
    p.add_argument('--port',type=int);args=p.parse_args()
    configure_runtime(args.variant)
    if args.command=='prepare': prepare(args.variant)
    elif args.command=='preflight': preflight(args.variant)
    elif args.command=='worker': worker(args.port)
    else:
        if not (base.RUN/'extension-complete.json').exists(): base.supervise()
        publish()
