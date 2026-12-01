"""Register the requested independent LN B-sigma0.3 full train/dev/test run.

No torch/model loading, no job submission. All science sources stay frozen.
"""
import copy
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cbf_static.common import digest,save
from cbf_dsrl_v2.runner import source_manifest
from cbf_dsrl_v2.tracking import LocalTracker

GROUP='rss-layernorm-20261201'
RUN=ROOT/'runs'/f'{GROUP}-B-s030'
REPORT=ROOT/'reports/layernorm-b-s030-20261201'
OLD=Path('/storage/scratch1/1/gliu386/VLA_Startup/runs/rss-h200-repeat-20261201-B-s030')

if __name__=='__main__':
    if RUN.exists():raise FileExistsError(RUN)
    original=json.loads((OLD/'config.json').read_text())
    old_manifest=json.loads((OLD/'manifest.json').read_text())
    assert digest(OLD/'config.json')==old_manifest['config_sha256']
    cfg=copy.deepcopy(original);d=cfg['dsrl']
    assert d['branch']=='B' and d['sigma_action']==0.3 and d['learner']['lambda_mode']=='auto'
    assert d['learner']['initial_lambda']==0.01
    d.update(group=GROUP,variant='B-s030-LN',debug_diagnostics=True,
        debug_budget_reference={'path':str(OLD/'budget.json'),'sha256':digest(OLD/'budget.json')})
    d['learner'].update(actor_layer_norm=True,critic_layer_norm=True,layer_norm_eps=1e-6)
    assert not d.get('debug_development_only',False)
    # Check that the intended scientific difference is precisely hidden LN.
    compare=copy.deepcopy(cfg)
    for k in ('group','variant','debug_diagnostics','debug_budget_reference'):
        if k in original['dsrl']:compare['dsrl'][k]=original['dsrl'][k]
        else:compare['dsrl'].pop(k,None)
    for k in ('actor_layer_norm','critic_layer_norm','layer_norm_eps'):
        compare['dsrl']['learner'].pop(k)
    assert compare==original
    budget=json.loads((OLD/'budget.json').read_text())
    assert budget['sigma_action']==0.3 and budget['budget']==1.208255305998498
    for trace in budget['traces']:
        assert digest(trace['path'])==trace['sha256']
    save(RUN/'config.json',cfg)
    catalog=json.loads((OLD/'catalog.json').read_text());save(RUN/'catalog.json',catalog)
    for row in catalog:
        for p,h in [('bddl','bddl_sha256'),('init_file','init_sha256')]:
            assert digest(ROOT/row[p])==row[h]
    m=copy.deepcopy(old_manifest)
    m.update(config_sha256=digest(RUN/'config.json'),catalog_sha256=digest(RUN/'catalog.json'),
        code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_sha256=source_manifest(),launcher_sha256={
            p:digest(ROOT/p) for p in ['slurm/rss-layernorm.sbatch','scripts/prepare_layernorm_b.py']},
        purpose='User-requested independent actor+critic LayerNorm B-sigma0.3 full train/dev/test; no dependency on critic debug',
        paired_reference={'run':str(OLD),'config_sha256':old_manifest['config_sha256']})
    save(RUN/'manifest.json',m);(RUN/'slurm').mkdir()
    tracker=LocalTracker(RUN,config=cfg,group=GROUP,name=RUN.name)
    tracker.event('prepared',manifest_sha256=digest(RUN/'manifest.json'),
        scientific_change='actor and critic hidden LayerNorm only; all other scientific settings matched',
        calibration='reuse verified original H200 traces and d',formal_test=True,depends_on_debug=False)
    for name in ('config.json','catalog.json','manifest.json'):
        save(REPORT/name,json.loads((RUN/name).read_text()))
    result={'run':str(RUN),'wandb_id':tracker.metadata['id'],'code_commit':m['code_commit'],
        'config_sha256':m['config_sha256'],'calibration_budget':budget['budget'],
        'calibration_trace_count':len(budget['traces']),'sigma':d['sigma_action'],
        'initial_lambda':d['learner']['initial_lambda'],'lambda_mode':d['learner']['lambda_mode'],
        'training_decisions':d['train_decisions'],'formal_test_episodes':150,'depends_on_debug':False,
        'launcher':str(ROOT/'slurm/rss-layernorm.sbatch')}
    save(REPORT/'registration.json',result)
    print(json.dumps(result))
