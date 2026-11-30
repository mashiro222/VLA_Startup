#!/usr/bin/env python3
import json,subprocess,time
from pathlib import Path
root=Path('/data1/guoruil/rss-cbf-dsrl-20261130'); receipt=root/'infra/recovery-submission-1555.json'
if receipt.exists():raise SystemExit('Receipt exists: inspect it instead of submitting duplicate jobs')
assert (root/'infra/runtime-package-install-ready.json').is_file()
assert (root/'infra/base-download-verified.json').is_file()
rows=[]
# SLURM_SUBMIT_DIR is the ssh shell cwd; set the project root explicitly.
import os
os.chdir(root)
def submit(name,cpus,mem,duration,partition,script,args=(),parent=None):
    cmd=['sbatch','--parsable','--job-name='+name,'--partition='+partition,'--nice=0',
         '--cpus-per-task='+str(cpus),'--mem='+mem,'--time='+duration,
         '--output='+str(root/'logs/%x-%j.out'),'--error='+str(root/'logs/%x-%j.err'),
         '--kill-on-invalid-dep=yes','--export=ALL,RSS_PROJECT_ROOT='+str(root)]
    if name not in {'rss-runtime-extract','rss-transfer-gate'}:cmd+=['--gres=gpu:1']
    if parent:cmd+=['--dependency=afterok:'+parent]
    cmd += ['--chdir='+str(root),str(root/'infra'/script),*args]
    p=subprocess.run(cmd,text=True,capture_output=True)
    row={'name':name,'command':cmd,'returncode':p.returncode,'stdout':p.stdout,'stderr':p.stderr,'submitted_unix':time.time()}
    if p.returncode==0:row['job_id']=p.stdout.strip().split(';')[0]
    rows.append(row);receipt.write_text(json.dumps({'site':'ucr','jobs':rows},indent=2)+'\n')
    if p.returncode:raise RuntimeError(p.stderr)
    print(name,row['job_id'],flush=True)
    return row['job_id']
gate=submit('rss-transfer-gate',1,'256M','02:00:00','gpu','wait-assets.sh')
extract=submit('rss-runtime-extract',2,'4G','00:30:00','gpu','extract-runtime.sh',parent=gate)
smoke=submit('rss-model-preflight',6,'40G','00:30:00','debug','run_portable.sh',('smoke','rss-method-20261129-C-l100'),extract)
for variant in ['C-l100','C-l1000','A','raw150']:
    raw=variant=='raw150'
    submit('rss-'+variant+'-eval',6,'40G','04:00:00' if raw else '08:00:00','gpu','run_portable.sh',
           ('raw' if raw else 'evaluate','rss-method-20261129-'+variant),smoke)
