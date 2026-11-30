"""Recovery of the unchanged legacy-evaluator control on a new H200 allocation."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path('/storage/scratch1/1/gliu386/VLA_Startup')
RUN = ROOT / 'runs/rss-legacy-loop-h200-20261126-001'
OLD = ROOT / 'runs/arena-baseline-official-20261119-001'
NATIVE = ROOT / 'runs/rss-official-default-reference-20261123-001'
REPORT = ROOT / 'reports/evaluation-status-20261126/pi05'
LOG = ROOT / 'experiments/logbook/2026-11-23-pi05-repeatability/log.md'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def append_log(message, status=None, key_value=None):
    text = LOG.read_text()
    stamp = datetime.now(ZoneInfo('America/New_York')).isoformat()
    before, sep, after = text.partition('## Summary')
    text = before.rstrip() + f'\n- `{stamp}` {message}\n\n' + sep + after
    if status:
        text = '\n'.join(f'status: {status}' if s.startswith('status: ') else s for s in text.splitlines()) + '\n'
    if key_value:
        text = '\n'.join(f'key_value: {key_value}' if s.startswith('key_value: ') else s for s in text.splitlines()) + '\n'
    LOG.write_text(text)


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('A Slurm GPU allocation is required')
    if RUN.exists():
        raise FileExistsError('Fresh control run required; no partial resume')
    old_manifest = json.loads((OLD / 'manifest.json').read_text())
    for path, expected in old_manifest['sources_sha256'].items():
        if digest(path) != expected:
            raise ValueError('Legacy source changed: ' + path)
    old_cfg = json.loads((OLD / 'config.json').read_text())
    checkpoint = Path(old_cfg['policy_checkpoint_dir'])
    for row in old_manifest['checkpoint']['files']:
        p = checkpoint / row['path']
        if p.stat().st_size != row['bytes'] or digest(p) != row['sha256']:
            raise ValueError('Checkpoint changed: ' + str(p))
    python = str(ROOT / '.runtime/arena/bin/python')
    script = str(ROOT / 'scripts/arena_baseline_audit.py')
    subprocess.run([python, script, 'prepare', str(RUN)], cwd=ROOT, check=True)
    current = json.loads((RUN / 'manifest.json').read_text())
    if current['sources_sha256'] != old_manifest['sources_sha256'] or current['checkpoint'] != old_manifest['checkpoint']:
        raise ValueError('Control differs from original source/checkpoint')
    cfg = json.loads((RUN / 'config.json').read_text())
    for key in set(old_cfg) | set(cfg):
        if key not in ('result_json_path', 'local_log_dir') and old_cfg.get(key) != cfg.get(key):
            raise ValueError('Scientific configuration changed: ' + key)
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,uuid,driver_version', '--format=csv,noheader'], text=True)
    if 'H200' not in gpu:
        raise RuntimeError('Same-H200 control requires H200')
    context = dict(job=os.environ['SLURM_JOB_ID'], step=os.environ.get('SLURM_STEP_ID'),
                   gpu=gpu, old_run=str(OLD), native_run=str(NATIVE),
                   launcher_sha256=digest(__file__), manifest_sha256=digest(RUN / 'manifest.json'),
                   checkpoint17_verified=True, legacy_sources_exact=True,
                   same_scientific_config=True, command=[python, script, 'run', str(RUN)])
    save(RUN / 'control-context.json', context)
    append_log('Control sources/configuration and all17 checkpoint files passed. Starting unchanged legacy loop on H200; exact command and launch context saved in control-context.json.', key_value='running; no new score')
    with (RUN / 'launch.log').open('x') as stream:
        result = subprocess.run(context['command'], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        append_log(f'Legacy control exited{result.returncode}; no complete comparison score.', status='failed')
        return result.returncode
    rows = json.loads((RUN / 'episodes.json').read_text())
    summary = json.loads((RUN / 'summary.json').read_text())
    if len(rows) != 50 or summary['episodes'] != 50 or summary['successes'] != sum(r['success'] for r in rows):
        raise ValueError('Incomplete or inconsistent control')
    comparison = {'control_run': str(RUN), 'summary': summary, 'comparisons': {}}
    for label, path in [('old_a100', OLD), ('native_h200', NATIVE)]:
        prior = json.loads((path / 'episodes.json').read_text())
        comparison['comparisons'][label] = {
            'different_outcomes': [i for i in range(50) if rows[i]['success'] != prior[i]['success']],
            'different_step_counts': [i for i in range(50) if rows[i]['steps'] != prior[i]['steps']],
            'per_episode': [{'episode': i, 'control_steps': rows[i]['steps'], 'prior_steps': prior[i]['steps'],
                             'control_success': rows[i]['success'], 'prior_success': prior[i]['success']} for i in range(50)]}
    comparison['limits'] = 'Recovery uses a new H200 allocation, not the original physical GPU. A single control compares reported outcomes/steps. Native50 did not record exact inputs/actions. Do not claim GPU arithmetic alone caused any initial divergence.'
    save(REPORT / 'legacy-h200-comparison.json', comparison)
    append_log(f"Complete50: {summary['successes']}/50, meanCC{summary['mean_cost']}. Comparison against both prior runs saved in legacy-h200-comparison.json; initial-divergence attribution needs interpretation.",
               status='done', key_value=f"{summary['successes']}/50; full comparison saved")
    text = LOG.read_text().replace('Pending. This diagnostic does not change the routine150 or existing Stella protocol.',
        f"Complete: {summary['successes']}/50. See reports/pi05-repeatability-20261123/legacy-h200-comparison.json. This diagnostic does not change the routine150 or existing Stella protocol.")
    LOG.write_text(text)
    helper = Path('/storage/home/hcoda1/1/gliu386/.codex/skills/experiment-log/scripts/logbook.py')
    subprocess.run(['/usr/bin/python3', '-S', '-B', str(helper), '--root', str(ROOT / 'experiments/logbook'), 'index'], check=True)
    print(json.dumps({'complete': True, 'successes': summary['successes'], 'episodes': 50}), flush=True)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception:
        append_log('Control preparation/execution raised an error; inspect control Slurm log. Existing completed runs untouched.', status='failed')
        raise
