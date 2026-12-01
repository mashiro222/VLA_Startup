"""Submit the new H200 DAG idempotently, keeping receipts after every scheduler change."""
import json
import os
from pathlib import Path
import shlex
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/h200-repeat-20261201'


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    os.replace(temp, path)


def main():
    registration = json.loads((REPORT / 'registration.json').read_text())
    path = REPORT / 'jobs.json'
    jobs = json.loads(path.read_text()) if path.exists() else []
    for run in registration['runs']:
        variant = run['variant']
        if any(j['variant'] == variant for j in jobs):
            continue
        directory = Path(run['run'])
        (directory / 'slurm').mkdir(exist_ok=True)
        calibration = variant == 'calibration'
        duration = '01:00:00' if calibration else '04:00:00'
        mode = 'calibrate' if calibration else 'train-eval'
        command = ['sbatch', '--parsable', '--hold', '--account=gts-jli741-paid',
                   '--partition=gpu-h200', '--constraint=H200', '--qos=inferno', '--nice=0',
                   '--begin=2026-12-01T00:00:00', '--time='+duration,
                   '--job-name=h200-repeat-'+variant,
                   '--output='+str(directory/'slurm'/'pipeline-%j.out'),
                   '--error='+str(directory/'slurm'/'pipeline-%j.err')]
        dependency = None
        if variant.startswith('B-'):
            dependency = next(j['job_id'] for j in jobs if j['variant'] == 'calibration')
            command += ['--dependency=afterok:'+dependency, '--kill-on-invalid-dep=yes']
        command += [str(ROOT/'slurm/rss-h200-repeat.sbatch'), str(directory), mode]
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
        event = dict(time=now(), variant=variant, command=shlex.join(command),
                     exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)
        with (REPORT/'submission-events.jsonl').open('a') as handle:
            handle.write(json.dumps(event)+'\n')
        if result.returncode:
            print(json.dumps(event), flush=True)
            raise SystemExit(result.returncode)
        job_id = result.stdout.strip().split(';')[0]
        assert job_id.isdigit(), result.stdout
        job = dict(variant=variant, job_id=job_id, dependency=dependency,
                   mode=mode, duration=duration, account='gts-jli741-paid', qos='inferno', nice=0,
                   command=shlex.join(command), submitted_at=now(), released=False)
        jobs.append(job)
        save(path, jobs)
        print(json.dumps(job), flush=True)
    # PACE's submit filter may expand partitions. Pin and inspect while held,
    # then release; all scientific phases also check the actual CUDA GPU name.
    for job in jobs:
        if job['released']:
            continue
        job_id = job['job_id']
        receipt = subprocess.check_output(['scontrol', 'show', 'job', '-o', job_id], text=True)
        fields = dict(token.split('=', 1) for token in receipt.split() if '=' in token)
        # PACE may list the same partition twice. That is still H200-only.
        if set(fields['Partition'].split(',')) != {'gpu-h200'} or fields['Features'] != 'H200':
            subprocess.run(['scontrol', 'update', 'JobId='+job_id,
                            'Partition=gpu-h200', 'Features=H200',
                            'TimeLimit='+job['duration']], check=True)
            receipt = subprocess.check_output(['scontrol', 'show', 'job', '-o', job_id], text=True)
            fields = dict(token.split('=', 1) for token in receipt.split() if '=' in token)
        assert set(fields['Partition'].split(',')) == {'gpu-h200'}, receipt
        assert fields['Features'] == 'H200', receipt
        assert fields['Account'] == job['account'] and fields['QOS'] == 'inferno'
        assert fields['Nice'] == '0', receipt
        assert fields['TimeLimit'] == job['duration'], receipt
        (REPORT/f'job-{job_id}-before-release.txt').write_text(receipt)
        subprocess.run(['scontrol', 'release', job_id], check=True)
        job.update(released=True, released_at=now())
        save(path, jobs)
        print('Released '+job_id, flush=True)


if __name__ == '__main__':
    main()
