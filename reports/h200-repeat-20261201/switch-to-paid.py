"""One-time recorded account transition, preserving pending jobs and all logs."""
from pathlib import Path
from datetime import datetime, timezone
import json
import os
import shlex
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
REPORT = Path(__file__).resolve().parent
ACCOUNT = 'gts-jli741-paid'


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, obj):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj, indent=2) + '\n')
    os.replace(temp, path)


def inspect(job):
    raw = subprocess.check_output(['scontrol', 'show', 'job', '-o', job], text=True)
    return dict(token.split('=', 1) for token in raw.split() if '=' in token), raw


def main():
    record = REPORT/'paid-transition.json'
    if record.exists():
        raise RuntimeError('Transition already attempted; inspect its receipt before retrying')
    jobs = json.loads((REPORT/'jobs.json').read_text())
    transition = dict(started_at=now(), target_account=ACCOUNT, actions=[], complete=False)
    save(record, transition)

    def call(command):
        result = subprocess.run(command, capture_output=True, text=True, cwd=ROOT)
        transition['actions'].append(dict(time=now(), command=shlex.join(command),
                                          returncode=result.returncode, stdout=result.stdout,
                                          stderr=result.stderr))
        save(record, transition)
        if result.returncode:
            raise RuntimeError(result.stderr)
        return result.stdout

    for job in jobs:
        if job['variant'] == 'calibration':
            continue
        state, _ = inspect(job['job_id'])
        assert state['Account'] == ACCOUNT, state
        job['submission_account'] = job['account']
        job['account'] = ACCOUNT
        job['account_changed_at'] = now()
    old = next(job for job in jobs if job['variant'] == 'calibration')
    run = ROOT/'runs/rss-h200-repeat-20261201-calibration'
    old_state, raw = inspect(old['job_id'])
    assert old_state['JobState'] == 'RUNNING', old_state
    assert not (run/'budget_calibration/summary.json').exists(), 'Calibration has already completed'
    archive = run/'attempts'/old['job_id']
    archive.mkdir(parents=True, exist_ok=True)
    (archive/'scheduler-before-cancel.txt').write_text(raw)
    for filename in ['h200-allocation-calibrate.json', 'preflight-calibrate.json',
                     'started-calibrate.json', 'server.log', 'tracking-calibrate.log']:
        if (run/filename).exists():
            shutil.copy2(run/filename, archive/filename)
    command = ['sbatch', '--parsable', '--hold', '--account='+ACCOUNT,
               '--partition=gpu-h200', '--constraint=H200', '--qos=inferno', '--nice=0',
               '--time=01:00:00', '--job-name=h200-repeat-calibration-paid',
               '--output='+str(run/'slurm/pipeline-%j.out'),
               '--error='+str(run/'slurm/pipeline-%j.err'),
               str(ROOT/'slurm/rss-h200-repeat.sbatch'), str(run), 'calibrate']
    new_id = call(command).strip().split(';')[0]
    assert new_id.isdigit()
    transition.update(old_calibration_job=old['job_id'], new_calibration_job=new_id)
    save(record, transition)
    state, raw = inspect(new_id)
    assert state['Account'] == ACCOUNT and state['Features'] == 'H200'
    assert set(state['Partition'].split(',')) == {'gpu-h200'}
    (REPORT/f'job-{new_id}-before-release.txt').write_text(raw)
    # Rewrite all dependencies before cancelling the old parent: its dependents
    # were registered with KillOnInvalidDependent and otherwise would be killed.
    for job in jobs:
        if job['variant'].startswith('B-'):
            call(['scontrol', 'update', 'JobId='+job['job_id'],
                  'Dependency=afterok:'+new_id, 'TimeLimit='+job['duration']])
            state, _ = inspect(job['job_id'])
            assert new_id in state['Dependency'] and state['Account'] == ACCOUNT
            job['previous_dependency'] = job['dependency']
            job['dependency'] = new_id
    call(['scancel', old['job_id']])
    for _ in range(25):
        state, _ = inspect(old['job_id'])
        if state['JobState'] not in ['RUNNING', 'COMPLETING', 'CONFIGURING']:
            break
        time.sleep(2)
    else:
        raise RuntimeError('Old allocation is still stopping; new job remains held')
    for filename in ['finished-calibrate.json', 'infrastructure-error-calibrate.json']:
        if (run/filename).exists():
            shutil.copy2(run/filename, archive/filename)
    old_record = dict(old, cancelled_at=now(), reason='User requests paid account',
                      final_scheduler_state=state['JobState'])
    save(REPORT/f'job-{old["job_id"]}-superseded.json', old_record)
    new = dict(variant='calibration', job_id=new_id, dependency=None, mode='calibrate',
               duration='01:00:00', account=ACCOUNT, qos='inferno', nice=0,
               command=shlex.join(command), submitted_at=now(), released=False,
               replaced_job_id=old['job_id'])
    jobs[jobs.index(old)] = new
    save(REPORT/'jobs.json', jobs)
    call(['scontrol', 'release', new_id])
    new.update(released=True, released_at=now())
    save(REPORT/'jobs.json', jobs)
    transition.update(complete=True, completed_at=now(), old_attempt_archive=str(archive))
    save(record, transition)
    print(json.dumps(transition, indent=2))


if __name__ == '__main__':
    main()
