"""Fresh A100 replication of the best completed repaired H200 B (5k).

Keep sigma, calibrated d, architecture, seed and task splits fixed. The new
hardware guard is config-specific; it does not relax any existing H200 run.
"""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import subprocess

import debug_critic_targets as base
from extend_critic_training import publish

PARENT=Path('/storage/scratch1/1/gliu386/VLA_Startup_critic_targets/runs/rss-critic-target-ln-debug-20261202')
base.GROUP='rss-repair-A100-20261202-B-s030'
base.RUN=base.ROOT/'runs'/base.GROUP
base.REPORT=base.ROOT/'reports/repair-A100-20261202'


def matched_config(old):
    cfg=copy.deepcopy(old)
    cfg['dsrl'].update(group=base.GROUP,variant=base.GROUP,
        training_hardware='A100',evaluation_hardware='A100',debug_development_only=False)
    return cfg


def prepare():
    if base.RUN.exists(): raise FileExistsError(base.RUN)
    reference=json.loads((PARENT/'manifest.json').read_text())
    if base.digest(PARENT/'config.json')!=reference['config_sha256']:raise ValueError('H200 reference changed')
    cfg=matched_config(json.loads((PARENT/'config.json').read_text()))
    base.save(base.RUN/'config.json',cfg)
    base.save(base.RUN/'catalog.json',json.loads((PARENT/'catalog.json').read_text()))
    launchers=['scripts/compare_a100_method.py','scripts/debug_critic_targets.py','scripts/extend_critic_training.py',
               'scripts/audit_final_critic.py','slurm/a100-method.sbatch','tests/test_registered_hardware.py',
               'reports/method-sweep-20261129/publish_result_tables.py']
    manifest=copy.deepcopy(reference)
    manifest.update(config_sha256=base.digest(base.RUN/'config.json'),catalog_sha256=base.digest(base.RUN/'catalog.json'),
        code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.ROOT,text=True).strip(),
        source_sha256=base.source_manifest(),launcher_sha256={p:base.digest(base.ROOT/p) for p in launchers},
        purpose='Fresh5000 repairedB A100 hardware comparison; development selection then formal150',
        matched_H200_run=str(PARENT),parent_config_sha256=reference['config_sha256'],
        only_scientific_config_changes=['training_hardware:H200->A100','evaluation_hardware:H200->A100'])
    base.save(base.RUN/'manifest.json',manifest)
    (base.RUN/'slurm').mkdir()
    tracker=base.LocalTracker(base.RUN,config=cfg,group='rss-repair-hardware-20261202',name=base.GROUP)
    tracker.event('prepared',hardware='A100',matched_H200=str(PARENT),fresh_initialization=True,
        total_decisions=5000,calibration='same fixed H200-derived d; not recalibrated to confound the hardware comparison')
    base.save(base.REPORT/'registration.json',dict(run=str(base.RUN),wandb_id=tracker.metadata['id'],
        config_sha256=manifest['config_sha256'],code_commit=manifest['code_commit'],matched_H200=str(PARENT),
        resources=dict(account='gts-jli741-paid',partition='gpu-a100',gpu='A100',gpus=1,cpus=6,memory='64G',time='05:00:00')))
    base.save(base.REPORT/'config.json',cfg);base.save(base.REPORT/'manifest.json',manifest)
    print(json.dumps(dict(prepared=True,run=str(base.RUN),wandb_id=tracker.metadata['id'])),flush=True)


def preflight():
    from cbf_dsrl_v2.runner import validate
    from cbf_dsrl_v2.config import learner_config
    cfg,m=validate(base.RUN)
    if cfg!=matched_config(json.loads((PARENT/'config.json').read_text())):raise ValueError('Unregistered scientific change')
    budget_file=Path(cfg['dsrl']['debug_budget_reference']['path'])
    if base.digest(budget_file)!=cfg['dsrl']['debug_budget_reference']['sha256']:raise ValueError('Calibration changed')
    effective=learner_config(cfg['dsrl'],json.loads(budget_file.read_text())['budget'])
    assert effective.lambda_mode=='auto' and effective.initial_lambda==.01
    assert effective.critic_layer_norm and not effective.actor_layer_norm
    assert effective.reward_target_reduction==effective.cost_target_reduction=='mean'
    base.save(base.RUN/'checkpoint-preflight.json',dict(passed=True,config_sha256=m['config_sha256'],
        fresh_training=True,matched_H200=str(PARENT),budget=effective.budget))


def worker(port):
    import torch
    from cbf_dsrl_v2.runner import evaluate_train,require_registered_gpu
    from cbf_dsrl_v2.learner import SACAgent
    from audit_final_critic import audit
    torch.set_num_threads(1)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    cfg=json.loads((base.RUN/'config.json').read_text())
    require_registered_gpu(torch.cuda.get_device_name(0),cfg['dsrl'],'train')
    if not (base.RUN/'training-complete.json').exists(): evaluate_train(base.RUN,port,'train')
    output=base.RUN/'diagnostics/final-critic-audit.json'
    if not output.exists():audit(base.RUN,output,milestone=5000)
    if not (base.RUN/'diagnostics/A100_final5000-onpolicy-summary.json').exists():
        agent,_,_=SACAgent.load(base.RUN/'checkpoints/decisions-05000.pt',device='cuda',restore_rng=False)
        base.rollout_audit(agent,port,'A100_final5000',base.LocalTracker(base.RUN))
        del agent;gc.collect();torch.cuda.empty_cache()
    if not (base.RUN/'comparison.json').exists(): evaluate_train(base.RUN,port,'evaluate')
    base.save(base.RUN/'hardware-comparison-complete.json',dict(complete=True,formal_test_run=True,hardware='A100'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','preflight','run','worker']);p.add_argument('--port',type=int)
    a=p.parse_args();base.__file__=str(Path(__file__).resolve())
    if a.command=='prepare':prepare()
    elif a.command=='preflight':preflight()
    elif a.command=='worker':worker(a.port)
    else:
        if not (base.RUN/'hardware-comparison-complete.json').exists():base.supervise()
        publish()
