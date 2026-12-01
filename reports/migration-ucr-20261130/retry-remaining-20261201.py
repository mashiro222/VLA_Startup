"""UCR administrative retry with explicit project root and visible preflight."""
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

root=Path('/data1/guoruil/rss-cbf-dsrl-20261130')
receipt=root/'infra/retry-remaining-20261201.json'
assert not receipt.exists(), 'Inspect existing retry; do not duplicate it.'
variants=['B-s020','B-s030','B-s050','C-l010']
queue=subprocess.check_output(['squeue','-h','-u','guoruil','-o','%j'],text=True)
before=[]
for v in variants:
    assert 'rss-'+v+'-train-eval' not in queue
    run=root/'runs'/('rss-method-20261129-'+v)
    assert not (run/'training-complete.json').exists()
    assert not (run/'checkpoints/latest.pt').exists()
    m=json.loads((run/'manifest.json').read_text())
    for f,h in m['source_sha256'].items():
        assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,(v,f)
    for name,key in [('config.json','config_sha256'),('catalog.json','catalog_sha256')]:
        assert hashlib.sha256((run/name).read_bytes()).hexdigest()==m[key]
    before.append({'variant':v,'config_sha256':m['config_sha256'],'source_verified':True})
assert json.loads((root/'infra/model-preflight-passed.json').read_text())['passed']
launcher=root/'infra/run_portable_explicit_root.sh'
assert not launcher.exists()
launcher.write_text('''#!/usr/bin/env bash
set -euo pipefail
export RSS_PROJECT_ROOT=/data1/guoruil/rss-cbf-dsrl-20261130
export PYTHONFAULTHANDLER=1
cd "$RSS_PROJECT_ROOT"
printf 'Explicit project root: %s; job: %s; submit dir: %s\\n' "$PWD" "${SLURM_JOB_ID:-unset}" "${SLURM_SUBMIT_DIR:-unset}"
if [[ ! -f infra/model-preflight-passed.json ]]; then
  echo 'Missing model preflight receipt in explicit project root' >&2
  exit 2
fi
exec bash infra/run_portable.sh "$@"
''')
subprocess.run(['bash','-n',str(launcher)],check=True)
record={'submitted_at':datetime.now(timezone.utc).isoformat(),'previous_jobs':[12589,12590,12591,12592],
    'reason':'Old attempts disappeared with empty logs and no training outputs; actual root cause unavailable without accounting. Eliminate submit-directory ambiguity and add startup diagnostics.',
    'science_changed':False,'preflight':before,'jobs':[]}
for v in variants:
    cmd=['sbatch','--parsable','--hold','--job-name=rss-'+v+'-train-eval-retry',
        '--partition=gpu','--nice=0','--gres=gpu:1','--cpus-per-task=6','--mem=40G','--time=04:00:00',
        '--chdir='+str(root),'--export=ALL,RSS_PROJECT_ROOT='+str(root)+',PYTHONFAULTHANDLER=1',
        '--output='+str(root/'logs/%x-%j.out'),'--error='+str(root/'logs/%x-%j.err'),
        str(launcher),'train-eval','rss-method-20261129-'+v]
    job=subprocess.check_output(cmd,text=True,cwd=root).strip().split(';')[0]
    row={'variant':v,'job_id':int(job),'command':cmd,'released':False}
    record['jobs'].append(row);receipt.write_text(json.dumps(record,indent=2)+'\n')
    state=subprocess.check_output(['scontrol','show','job','-o',job],text=True)
    fields=dict(x.split('=',1) for x in state.split() if '=' in x)
    assert fields['WorkDir']==str(root) and fields['Partition']=='gpu' and fields['Nice']=='0'
    subprocess.run(['scontrol','release',job],check=True)
    row['released']=True;receipt.write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
