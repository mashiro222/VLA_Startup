#!/usr/bin/env python3
"""Prepare, submit and index the registered eight-variant RSS pilot."""
import argparse
import csv
import fcntl
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from cbf_static.common import save,digest

GROUP='rss-method-20261129'
REPORT=ROOT/'reports/method-sweep-20261129'
FLEX='gpu-a100,gpu-h200,gpu-h100,gpu-l40s'
VARIANTS=[('B-s020','B',.2,1.),('B-s030','B',.3,1.),('B-s050','B',.5,1.),
          ('C-l010','C',.5,.1),('C-l100','C',.5,1.),('C-l1000','C',.5,10.),
          ('baseline','baseline',.5,0.),('A','A',.5,0.)]

def directory(name):return ROOT/'runs'/f'{GROUP}-{name}'

def prepare_all():
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Preparation requires a CPU allocation')
    from cbf_dsrl_v2.runner import prepare,validate
    for name,branch,sigma,coefficient in VARIANTS:
        path=directory(name)
        if path.exists():validate(path)
        else:prepare(path,branch=branch,fixed_lambda=coefficient,sigma=sigma,
                     calibration_source=directory('B-s020'),group=GROUP)
    save(REPORT/'prepared.json',{'complete':True,'job':os.environ['SLURM_JOB_ID'],
        'time':time.time(),'runs':[str(directory(x[0])) for x in VARIANTS]})
    index()


def submit():
    if not (REPORT/'cpu-tests-passed.json').exists():raise RuntimeError('CPU tests must pass before submitting')
    prepared=json.loads((REPORT/'prepared.json').read_text())
    if not prepared['complete']:raise RuntimeError('Unprepared sweep')
    for name,*_ in VARIANTS:
        run=directory(name);m=json.loads((run/'manifest.json').read_text())
        if digest(run/'config.json')!=m['config_sha256']:raise ValueError('Modified configuration')
        for p,h in m['source_sha256'].items():
            if digest(ROOT/p)!=h:raise ValueError('Source changed since freeze: '+p)
    path=REPORT/'jobs.json'
    jobs=json.loads(path.read_text()) if path.exists() else []
    def launch(name,phase,dependency=None):
        old=next((x for x in jobs if x['variant']==name and x['phase']==phase),None)
        if old:return old['job_id']
        run=directory(name);(run/'slurm').mkdir(exist_ok=True)
        duration={'calibrate':'01:00:00','train':'04:00:00','evaluate':'01:30:00' if name=='baseline' else '03:00:00'}[phase]
        partition=FLEX if phase=='train' else 'gpu-h200'
        command=['sbatch','--parsable','--account=gts-jli741-paid','--qos=inferno','--nice=0',
            '--partition='+partition,'--time='+duration,'--job-name=rss-'+name+'-'+phase,
            '--output='+str(run/'slurm'/f'{phase}-%j.out'),'--error='+str(run/'slurm'/f'{phase}-%j.err')]
        if dependency:command+=['--dependency=afterok:'+dependency,'--kill-on-invalid-dep=yes']
        command +=[str(ROOT/'slurm/rss-dsrl-v2.sbatch'),str(run),phase]
        job=subprocess.check_output(command,cwd=ROOT,text=True).strip().split(';')[0]
        if not job.isdigit():raise ValueError('Unexpected Slurm submission response')
        row={'variant':name,'phase':phase,'job_id':job,'dependency':dependency,'partition':partition,
             'qos':'inferno','nice':0,'duration':duration,'command':shlex.join(command),'submitted':time.time()}
        jobs.append(row);save(path,jobs)
        with (REPORT/'submission-events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
        print(json.dumps(row),flush=True)
        index()
        return job
    calibration=None
    for name,branch,*_ in VARIANTS:
        if name=='B-s020':calibration=launch(name,'calibrate')
        if branch=='baseline':launch(name,'evaluate')
        else:
            train=launch(name,'train',calibration if branch=='B' else None)
            launch(name,'evaluate',train)
    index()


def index():
    REPORT.mkdir(parents=True,exist_ok=True)
    with (REPORT/'index.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        _index_locked()


def _index_locked():
    jobs=json.loads((REPORT/'jobs.json').read_text()) if (REPORT/'jobs.json').exists() else []
    rows=[]
    for name,branch,sigma,coefficient in VARIANTS:
        run=directory(name);result=run/'comparison.json';tracking=run/'tracking/wandb-status.json'
        row={'variant':name,'branch':branch,'sigma':sigma,'lambda':'auto' if branch=='B' else coefficient,
            'status':'unprepared','train_decisions':0,'test_SR':'','test_safe_SR':'','test_CC':'',
            'common_cost_sigma050':'','selected_milestone':'','wandb_url':'','run_directory':str(run),
            'jobs':'; '.join(x['phase']+':'+x['job_id'] for x in jobs if x['variant']==name)}
        if (run/'config.json').exists():row['status']='prepared'
        if row['jobs']:row['status']='submitted'
        if (run/'training-progress.json').exists():
            row['train_decisions']=json.loads((run/'training-progress.json').read_text())['decisions'];row['status']='training_started'
        if (run/'training-complete.json').exists():row['status']='training_complete'
        if (run/'selection.json').exists():row['selected_milestone']=json.loads((run/'selection.json').read_text())['selected']['milestone']
        if result.exists():
            summary=json.loads(result.read_text())['test'];row.update(status='completed',test_SR=summary['SR'],
                test_safe_SR=summary['safe_SR'],test_CC=summary['CC'],common_cost_sigma050=summary['common_discounted_intervention_cost'])
        if tracking.exists():row['wandb_url']=json.loads(tracking.read_text()).get('url','')
        for phase in ('calibrate','train','evaluate'):
            receipt=run/f'finished-{phase}.json'
            if receipt.exists() and json.loads(receipt.read_text())['exit_code']!=0 and row['status']!='completed':row['status']='stage_failed:'+phase
        rows.append(row)
    save(REPORT/'results.json',rows)
    buffer=io.StringIO();writer=csv.DictWriter(buffer,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (REPORT/'results.csv').write_text(buffer.getvalue())
    lines=['# RSS method sweep — 2026-11-29','',
        'Shared frozen-policy calibration: H200, five L1 tasks × IDs10–14 × two seeds = 50 episodes. Each B sigma recomputes its own d from these identical trajectories.',
        'Training: five L1 tasks, IDs10–39, 5000 decisions, seed7. Candidate checkpoints at the first episode boundary at/after2500 and5000.',
        'Development: L0/L1 × five tasks × IDs40–49 =100 episodes per candidate. Selection: safe_SR, SR, lower CC, lower correction, earlier milestone.',
        'Final test: L0/L1/L2 × five tasks × IDs0–9 × one seed =150 episodes, H200. One training seed: exploratory comparison.',
        'Training hardware is flexible; every calibration/development/test uses H200. All jobs inferno, nice0. See jobs.json for exact commands and dependencies.',
        'W&B is an optional mirror. Local episode JSON/NPZ, tracking JSONL, CSV and checkpoint receipts are authoritative.',
        '', '| Variant | σ | λ | Status | Jobs | Safe SR | SR | CC | Artifacts |',
        '|---|---:|---:|---|---|---:|---:|---:|---|']
    for r in rows:
        lines.append(f"| {r['variant']} | {r['sigma']} | {r['lambda']} | {r['status']} | {r['jobs']} | {r['test_safe_SR']} | {r['test_SR']} | {r['test_CC']} | [run]({r['run_directory']}) |")
    lines+=['','Refresh: `python scripts/rss_method_sweep.py index`. This reads saved results; Slurm states are queried separately.']
    (REPORT/'INDEX.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','submit','index']);args=parser.parse_args()
    {'prepare':prepare_all,'submit':submit,'index':index}[args.command]()
