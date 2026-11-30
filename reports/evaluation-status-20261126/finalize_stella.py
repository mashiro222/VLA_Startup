"""Finish the existing frozen Stella sweep and record either completion or failure."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path('/storage/scratch1/1/gliu386/VLA_Startup')
RUN = ROOT / 'runs/stellavla-common-20261123-002'
OUT = ROOT / 'reports/evaluation-status-20261126'
HELPER = Path('/storage/home/hcoda1/1/gliu386/.codex/skills/experiment-log/scripts/logbook.py')
ENTRY = '2026-11-23-stellavla-full'


def logbook(*args):
    subprocess.run([sys.executable, '-S', '-B', str(HELPER), '--root',
                    str(ROOT / 'experiments/logbook'), *args], check=True)


def main():
    # The frozen aggregator rejects missing, duplicate or mismatched episodes.
    result = subprocess.run([sys.executable, '-S', '-B',
                             str(ROOT / 'scripts/stellavla_full_eval.py'),
                             'aggregate', str(RUN)], cwd=ROOT)
    if result.returncode:
        logbook('log', ENTRY, 'Recovery aggregation failed; full1500 completion is unconfirmed. Inspect reports/evaluation-status-20261126/stella-summary Slurm log. No partial full-suite score emitted.')
        logbook('set', ENTRY, '--status', 'failed', '--key-value',
                'Recovery incomplete; no full1500 aggregate')
        return result.returncode
    summary = json.loads((RUN / 'summary.json').read_text())
    if summary.get('complete') is not True or summary['overall']['n'] != 1500:
        raise ValueError('Unexpected aggregate completion record')
    rows = [json.loads(p.read_text()) for p in (RUN / 'results').glob('*/episode.json')]
    levels = []
    for suite in ('safety_static_obstacles', 'safety_dynamic_obstacles'):
        for level in range(3):
            selected = [r for r in rows if r['suite'] == suite and r['level'] == level]
            if len(selected) != 250:
                raise ValueError('Unexpected level coverage')
            levels.append(dict(suite=suite, level=level, n=250,
                               successes=sum(r['success'] for r in selected),
                               safe_successes=sum(r['safe_success'] for r in selected),
                               mean_CC=sum(r['CC'] for r in selected) / 250))
    (OUT / 'stella-final-levels.json').write_text(json.dumps(levels, indent=2) + '\n')
    message = '; '.join(f"{r['suite']}:L{r['level']} {r['successes']}/250, safe{r['safe_successes']}/250, meanCC{r['mean_CC']}" for r in levels)
    logbook('log', ENTRY, 'Recovery COMPLETE1500/1500; frozen source/plan/record guards passed. ' + message + '. Not an exact leaderboard-protocol reproduction.')
    logbook('set', ENTRY, '--status', 'done', '--key-value', '1500/1500 complete; ' + message)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
