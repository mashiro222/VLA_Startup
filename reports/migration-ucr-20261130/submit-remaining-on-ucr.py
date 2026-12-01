#!/usr/bin/env python3
"""Submit the four remaining frozen branches on the already validated UCR runtime."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/data1/guoruil/rss-cbf-dsrl-20261130')
VARIANTS = ['B-s020', 'B-s030', 'B-s050', 'C-l010']
RECEIPT = ROOT / 'infra/remaining-ucr-submission.json'

def read(path):
    return json.loads(path.read_text())

def main():
    if RECEIPT.exists():
        raise SystemExit('Submission receipt already exists; inspect it before any retry.')
    assert read(ROOT/'deployment.json')['site'] == 'ucr'
    assert read(ROOT/'infra/model-preflight-passed.json')['passed'] is True
    queued = subprocess.check_output(['squeue','-h','-u','guoruil','-o','%j'], text=True).splitlines()
    for v in VARIANTS:
        assert 'rss-'+v+'-train-eval' not in queued, 'Duplicate queued branch: '+v
        run = ROOT/'runs'/('rss-method-20261129-'+v)
        m = read(run/'manifest.json')
        assert not (run/'training-complete.json').exists(), v
        for name, h in m['source_sha256'].items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == h, (v,name)
        for name, key in [('config.json','config_sha256'),('catalog.json','catalog_sha256')]:
            assert hashlib.sha256((run/name).read_bytes()).hexdigest() == m[key], (v,name)
    reference = ROOT/'runs/rss-method-20261129-B-s020/budget_calibration'
    assert read(reference/'summary.json')['episodes'] == 50
    assert len(list(reference.glob('*/trace.npz'))) == 50
    deployment = read(ROOT/'deployment.json')
    (ROOT/'infra/deployment-before-remaining-migration.json').write_text(json.dumps(deployment,indent=2)+'\n')
    deployment['variants'] = list(dict.fromkeys(deployment['variants']+VARIANTS))
    deployment['remaining_migration_authorized_at'] = datetime.now(timezone.utc).isoformat()
    deployment['training_hardware_override_authorized'] = True
    (ROOT/'deployment.json').write_text(json.dumps(deployment,indent=2)+'\n')
    receipt = {'site':'ucr','root':str(ROOT),'science_changed':False,
               'reason':'User stopped ISyE and requested all remaining branches on UCR',
               'preflight_reused':'ucr-slurm:12543',
               'calibration':'Reuse registered50 H200 trajectories; derive d separately for each sigma',
               'resource_rationale':'Prior A100 train57-68min plus UCR dev/test~1h;4h cap allows slower training and startup. Checkpoints retained for recovery.',
               'jobs':[]}
    for v in VARIANTS:
        cmd=['sbatch','--parsable','--job-name=rss-'+v+'-train-eval',
             '--partition=gpu','--nice=0','--gres=gpu:1','--cpus-per-task=6',
             '--mem=40G','--time=04:00:00','--chdir='+str(ROOT),
             '--output='+str(ROOT/'logs/%x-%j.out'),'--error='+str(ROOT/'logs/%x-%j.err'),
             str(ROOT/'infra/run_portable.sh'),'train-eval','rss-method-20261129-'+v]
        p=subprocess.run(cmd,text=True,capture_output=True)
        row={'variant':v,'command':cmd,'returncode':p.returncode,
             'stdout':p.stdout,'stderr':p.stderr,'submitted_at':datetime.now(timezone.utc).isoformat()}
        if p.returncode == 0:
            row['job_id']=int(p.stdout.strip().split(';')[0])
        receipt['jobs'].append(row)
        RECEIPT.write_text(json.dumps(receipt,indent=2)+'\n')
        if p.returncode:
            raise RuntimeError(p.stderr)
        print(v,row['job_id'],flush=True)

if __name__ == '__main__':
    main()
