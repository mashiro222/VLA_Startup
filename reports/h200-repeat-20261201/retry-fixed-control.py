"""Retry the interrupted fixed-lambda control without changing the experiment."""
import hashlib
import importlib.util
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
REPORT = Path(__file__).resolve().parent
RUN = ROOT / 'runs/rss-h200-repeat-20261201-C-l010'
receipt = REPORT / 'retry-C-l010-20261201.json'
assert not receipt.exists(), 'Already submitted; inspect the existing receipt.'
manifest = json.loads((RUN / 'manifest.json').read_text())
assert json.loads((RUN / 'finished-train.json').read_text())['exit_code'] == -6
assert not (RUN / 'checkpoints/latest.pt').exists()
for rel, expected in {**manifest['source_sha256'], **manifest['launcher_sha256']}.items():
    assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == expected, rel
assert hashlib.sha256((RUN / 'config.json').read_bytes()).hexdigest() == manifest['config_sha256']
archive = RUN / 'attempts/16411950'
assert not archive.exists()
files = list(RUN.glob('*.json')) + list(RUN.glob('*.log'))
files += list((RUN/'training').glob('*.json')) + list((RUN/'tracking').glob('*.json*'))
files += list((RUN/'slurm').glob('*16411950*'))
for source in files:
    dest = archive / source.relative_to(RUN)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
now = datetime.now(ZoneInfo('America/New_York')).isoformat()
log = ROOT / 'experiments/logbook/2026-11-30-h200-b-repeat/log.md'
with log.open('a') as f:
    f.write('\n- '+now+' — BEFORE RETRY: fixed lambda0.1 job16411950 ended with worker SIGABRT (-6; Slurm250), after one completed warmup episode and last progress50 decisions, before parameter updates; no checkpoint. Native failure cause is not yet established, no OOM evidence. Archive attempts/16411950 before retry. Repeat identical registered config/source/seed on paid H200, inferno/nice0,1GPU/6CPU/64GiB,4h (estimated upper charge5.65USD). Enable PYTHONFAULTHANDLER=1 only for diagnostic stack capture; no learning changes.\n')
spec = importlib.util.spec_from_file_location('retry_tracking', ROOT/'src/cbf_dsrl_v2/tracking.py')
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
module.LocalTracker(RUN).event('infrastructure_retry', previous_job='16411950', worker_exit_code=-6,
    checkpoint_available=False, diagnostics={'PYTHONFAULTHANDLER':'1'}, science_changed=False)
cmd = ['sbatch','--parsable','--hold','--account=gts-jli741-paid','--partition=gpu-h200',
    '--constraint=H200','--qos=inferno','--nice=0','--time=04:00:00',
    '--job-name=h200-C-l010-retry','--export=ALL,PYTHONFAULTHANDLER=1',
    '--output='+str(RUN/'slurm/pipeline-%j.out'),'--error='+str(RUN/'slurm/pipeline-%j.err'),
    str(ROOT/'slurm/rss-h200-repeat.sbatch'),str(RUN),'train-eval']
job = subprocess.check_output(cmd, text=True, cwd=ROOT).strip().split(';')[0]
record = dict(submitted_at=now, variant='C-l010', job_id=job, previous_job_id='16411950',
    account='gts-jli741-paid', command=cmd, science_changed=False, released=False)
receipt.write_text(json.dumps(record,indent=2)+'\n')
state = subprocess.check_output(['scontrol','show','job','-o',job],text=True)
fields = dict(s.split('=',1) for s in state.split() if '=' in s)
assert fields['Account']=='gts-jli741-paid' and fields['Features']=='H200'
assert set(fields['Partition'].split(','))=={'gpu-h200'}
assert fields['QOS']=='inferno' and fields['Nice']=='0' and fields['TimeLimit']=='04:00:00'
(REPORT/f'job-{job}-before-release.txt').write_text(state)
subprocess.run(['scontrol','release',job],check=True)
record['released']=True
receipt.write_text(json.dumps(record,indent=2)+'\n')
with log.open('a') as f:
    f.write('\n- '+now+' — Retry submitted and released as '+job+'; paid/H200/inferno/nice0/4h verified.\n')
print(json.dumps(record))
