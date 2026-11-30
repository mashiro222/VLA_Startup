import json,os,shlex,subprocess,time
from pathlib import Path
root=Path('/storage/scratch1/1/gliu386/VLA_Startup');report=root/'reports/method-sweep-20261129';run=root/'runs/rss-method-20261129-C-l010'
jobs=json.loads((report/'jobs.json').read_text());old=next(x for x in jobs if x['variant']=='C-l010' and x['phase']=='train')
assert old['job_id']=='16349283', 'Retry already replaced; do not duplicate'
assert subprocess.check_output(['sacct','-j',old['job_id'],'-X','-n','-P','--format=State'],text=True).strip().split('|')[0]=='FAILED'
archive=run/'attempts'/old['job_id'];archive.mkdir(exist_ok=False)
for name in ['finished-train.json','infrastructure-error-train.json','preflight-train.json','started-train.json']:
 p=run/name
 if p.exists():p.rename(archive/name)
env=os.environ.copy();env.update(WANDB_ENTITY='gliu386-georgia-institute-of-technology',WANDB_PROJECT='cbf-dsrl')
def store():
 tmp=report/'jobs.json.tmp';tmp.write_text(json.dumps(jobs,indent=2)+'\n');tmp.replace(report/'jobs.json')
def event(x):
 with (report/'submission-events.jsonl').open('a') as f:f.write(json.dumps(x)+'\n');f.flush();os.fsync(f.fileno())
def submit(phase,dependency=None):
 row=next(x for x in jobs if x['variant']=='C-l010' and x['phase']==phase)
 previous=row['job_id'];cmd=['sbatch','--parsable','--account=gts-jli741-paid','--qos=inferno','--nice=0','--job-name=rss-C-l010-'+phase,'--output='+str(run/'slurm'/f'{phase}-%j.out'),'--error='+str(run/'slurm'/f'{phase}-%j.err')]
 if phase=='train':cmd+=['--hold','--partition=gpu-a100,gpu-h200,gpu-h100,gpu-l40s','--time=04:00:00']
 else:cmd+=['--partition=gpu-h200','--time=03:00:00','--dependency=afterok:'+dependency,'--kill-on-invalid-dep=yes']
 cmd+=[str(root/'slurm/rss-dsrl-v2.sbatch'),str(run),phase]
 job=subprocess.check_output(cmd,cwd=root,env=env,text=True).strip().split(';')[0];assert job.isdigit()
 row.update(job_id=job,retry_of=previous,command=shlex.join(cmd),submitted=time.time(),dependency=dependency)
 store();event(dict(row));print(phase,job,flush=True);return job
train=submit('train')
info=subprocess.check_output(['scontrol','show','job',train,'-o'],text=True)
fields=dict(x.split('=',1) for x in info.split() if '=' in x)
previous=fields.get('ExcNodeList','(null)');bad='atl1-1-03-010-1-0';exclude=bad if previous=='(null)' else previous+','+bad
subprocess.run(['scontrol','update','JobId='+train,'Features=A100|H100|H200|L40S','ExcNodeList='+exclude],check=True)
verified=subprocess.check_output(['scontrol','show','job',train,'-o'],text=True)
fields=dict(x.split('=',1) for x in verified.split() if '=' in x)
assert fields['Features']=='A100|H100|H200|L40S' and bad in fields['ExcNodeList']
assert fields['JobState']=='PENDING' and fields['Priority']=='0'
(report/f'retry-{train}-held-verified.txt').write_text(verified)
eval_job=submit('evaluate',train)
subprocess.run(['scontrol','release',train],check=True)
released=subprocess.check_output(['scontrol','show','job',train,'-o'],text=True)
fields=dict(x.split('=',1) for x in released.split() if '=' in x)
assert fields['Nice']=='0' and fields['QOS']=='inferno' and bad in fields['ExcNodeList']
(report/f'retry-{train}-released.txt').write_text(released)
event({'event':'held_retry_constraint_verified_then_released','train':train,'evaluate':eval_job,'excluded_node':bad,'time':time.time()})
print('verified and released',train,eval_job,flush=True)
