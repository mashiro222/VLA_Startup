"""Serial launch gate: no GPU step exists until expanded250 cleanup and summary pass."""
from pathlib import Path
import hashlib,json,os,subprocess,time
ROOT=Path('/storage/scratch1/1/gliu386/VLA_Startup')
PREVIOUS=ROOT/'runs/rss-baseline-l0-fresh250-20261123-001'
RUN=ROOT/'runs/rss-official-default-reference-20261123-001'
command=['srun','--jobid=16051488','--overlap','--exact','--nodes=1','--ntasks=1','--cpus-per-task=6','--gres=gpu:1','--time=02:00:00','bash',str(RUN/'launch.sh')]
def save(name,value):
 path=RUN/name;tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
intent={'time':time.time(),'command':command,'previous_run':str(PREVIOUS),'gate':'finished.exit_code==0 after child cleanup; summary.coverage complete,overall.episodes250; exactly250 episode records','manifest_sha256':hashlib.sha256((RUN/'manifest.json').read_bytes()).hexdigest(),'launcher_sha256':hashlib.sha256((RUN/'launch.sh').read_bytes()).hexdigest(),'waiter_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'pid':os.getpid(),'status':'waiting_for_expanded250'}
with (RUN/'waiter-intent.json').open('x') as f:json.dump(intent,f,indent=2)
print('NATIVE_REFERENCE_WAITER_REGISTERED',json.dumps(intent),flush=True)
while not (PREVIOUS/'finished.json').exists():time.sleep(15)
finished=json.loads((PREVIOUS/'finished.json').read_text())
summary=json.loads((PREVIOUS/'summary.json').read_text()) if (PREVIOUS/'summary.json').exists() else {}
if finished.get('exit_code')!=0 or summary.get('coverage')!='complete' or summary.get('overall',{}).get('episodes')!=250 or len(list((PREVIOUS/'episodes').glob('*/episode.json')))!=250:
 save('waiter-failed.json',{'time':time.time(),'reason':'Prior250 incomplete or failed','finished':finished});raise SystemExit(1)
if hashlib.sha256((RUN/'manifest.json').read_bytes()).hexdigest()!=intent['manifest_sha256'] or hashlib.sha256((RUN/'launch.sh').read_bytes()).hexdigest()!=intent['launcher_sha256']:raise RuntimeError('Changed frozen launch')
env=dict(os.environ,SLURM_SUBMIT_DIR=str(ROOT))
save('launch-intent.json',{'time':time.time(),'command':command,'previous_finished':finished,'previous_summary_sha256':hashlib.sha256((PREVIOUS/'summary.json').read_bytes()).hexdigest(),'status':'starting_srun'})
print('NATIVE_REFERENCE_PREVIOUS_COMPLETE_LAUNCHING',flush=True)
with (RUN/'launch.log').open('x') as log:status=subprocess.call(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
save('waiter-finished.json',{'time':time.time(),'srun_exit_code':status})
print('NATIVE_REFERENCE_SRUN_EXIT',status,flush=True)
raise SystemExit(status)
