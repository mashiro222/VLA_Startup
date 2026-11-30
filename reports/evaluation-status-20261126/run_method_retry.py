"""Retry the frozen evaluation with a recorded CUDA startup preflight."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path('/storage/scratch1/1/gliu386/VLA_Startup')
sys.path.insert(0, str(ROOT / 'scripts'))
import rss_checkpoint_eval as evaluation


def main(run):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Slurm allocation required')
    launched = False
    try:
        receipt = json.loads((run / 'retry-launch.json').read_text())
        for path, expected in receipt['launcher_sha256'].items():
            if evaluation.digest(ROOT / path) != expected:
                raise ValueError('Retry launcher changed: ' + path)
        evaluation.validate(run)
        probe = subprocess.run(['/usr/bin/python3', '-S', '-B',
            str(ROOT / 'reports/evaluation-status-20261126/cuda_probe.py')],
            env=evaluation.runtime_env(True), capture_output=True, text=True, timeout=90)
        evaluation.save(run / 'cuda-preflight-process.json', dict(returncode=probe.returncode,
            stdout=probe.stdout, stderr=probe.stderr, job=os.environ['SLURM_JOB_ID']))
        print(probe.stdout, flush=True)
        if probe.returncode:
            raise RuntimeError('CUDA allocation preflight failed before model startup')
        report = json.loads(probe.stdout)
        if report.get('passed') is not True:
            raise ValueError('CUDA preflight did not pass')
        evaluation.save(run / 'cuda-preflight.json', report)
        launched = True
        return evaluation.run_job(run)
    except BaseException:
        if not launched:
            evaluation.save(run / 'infrastructure-error.json', dict(traceback=traceback.format_exc(), time=time.time()))
            evaluation.save(run / 'finished.json', dict(exit_code=1, time=time.time()))
            evaluation.log_result(run, 1)
        raise


if __name__ == '__main__':
    raise SystemExit(main(Path(sys.argv[1]).resolve()))
