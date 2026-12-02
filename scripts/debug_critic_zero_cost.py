"""Matched A control for the registered mean-target / critic-LN repair.

Shares the exact B worker; only branch identity and lambda off/zero differ.
No formal-test evaluation is part of this job.
"""
import argparse
import copy
import json
from pathlib import Path
import subprocess

import debug_critic_targets as base

MATCHED_B=base.RUN
base.GROUP='rss-critic-target-ln-A-20261202'
base.RUN=base.ROOT/'runs'/base.GROUP
base.REPORT=base.ROOT/'reports/critic-target-A-20261202'


def matched_config():
    cfg=copy.deepcopy(json.loads((MATCHED_B/'config.json').read_text()))
    cfg['dsrl'].update(group=base.GROUP,variant=base.GROUP,branch='A')
    cfg['dsrl']['learner'].update(lambda_mode='off',initial_lambda=0.0)
    return cfg


def verify_pair():
    actual=json.loads((base.RUN/'config.json').read_text())
    if actual!=matched_config():raise ValueError('A differs from B beyond registered lambda and identity fields')


def prepare():
    if base.RUN.exists():raise FileExistsError(base.RUN)
    reference=json.loads((MATCHED_B/'manifest.json').read_text())
    assert base.digest(MATCHED_B/'config.json')==reference['config_sha256']
    cfg=matched_config()
    base.save(base.RUN/'config.json',cfg)
    base.save(base.RUN/'catalog.json',json.loads((MATCHED_B/'catalog.json').read_text()))
    manifest=copy.deepcopy(reference)
    launchers=['scripts/debug_critic_targets.py','scripts/debug_critic_zero_cost.py',
               'slurm/critic-target-A.sbatch','tests/test_target_reduction.py']
    manifest.update(config_sha256=base.digest(base.RUN/'config.json'),
        catalog_sha256=base.digest(base.RUN/'catalog.json'),
        code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=base.ROOT,text=True).strip(),
        source_sha256=base.source_manifest(),
        launcher_sha256={rel:base.digest(base.ROOT/rel) for rel in launchers},
        purpose='Matched A lambda-off control: same critic-only LN and mean TD targets as repaired B; development only')
    base.save(base.RUN/'manifest.json',manifest)
    (base.RUN/'slurm').mkdir()
    tracker=base.LocalTracker(base.RUN,config=cfg,group='rss-critic-target-ln-debug-20261202',name=base.GROUP)
    tracker.event('prepared',method='Matched numerical repair, lambda off and exactly zero',
        matched_B=str(MATCHED_B),changed_learner_fields=['lambda_mode','initial_lambda'],formal_test=False)
    base.save(base.REPORT/'registration.json',dict(run=str(base.RUN),matched_B=str(MATCHED_B),
        wandb_id=tracker.metadata['id'],config_sha256=manifest['config_sha256'],
        scientific_difference={'branch':['B','A'],'lambda_mode':['auto','off'],'initial_lambda':[.01,0.]},
        reason='Repaired B has bounded cost Q and much improved fixed-policy return calibration; old A shares divergent critics, so a matched control is needed for attribution.',
        formal_test_run=False,resources=dict(account='gts-jli741-paid',gpu='H200',gpus=1,cpus=6,memory='64G',time='03:00:00')))
    print(json.dumps(dict(run=str(base.RUN),wandb_id=tracker.metadata['id'])),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','worker','preflight'])
    parser.add_argument('--port',type=int);args=parser.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='worker':
        verify_pair();base.worker(args.port)
    elif args.command=='preflight':
        verify_pair();base.preflight()
    else:
        # The shared supervisor launches Path(__file__) for its child. Its module
        # must point to this entry point so the child uses the A run globals too.
        verify_pair();base.__file__=str(Path(__file__).resolve())
        base.supervise()
