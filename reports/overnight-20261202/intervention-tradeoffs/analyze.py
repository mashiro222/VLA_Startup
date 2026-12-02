"""Descriptive analysis of already published H200 tests; stdlib only.

No model, checkpoint selection, training or new evaluation is performed.
"""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
REQUIRED_VARIANTS = ['baseline', 'A', 'B-s030', 'LN-B-s030']
VARIANTS = REQUIRED_VARIANTS + ['Repair-B-s030', 'Repair-A']


def metrics(rows):
    windows = sum(r['low_motion_windows'] for r in rows)
    return dict(
        episodes=len(rows), successes=sum(r['SR'] for r in rows),
        SR_pct=100 * mean(r['SR'] for r in rows),
        mean_common_cost=mean(r['common_discounted_intervention_cost'] for r in rows),
        mean_steps=mean(r['steps'] for r in rows),
        intervention_frequency_pct=100 * mean(r['intervention_frequency'] for r in rows),
        low_motion_window_pct=(100 * sum((r['low_motion_window_fraction'] or 0) * r['low_motion_windows'] for r in rows) / windows if windows else None),
    )


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    registry = ROOT / 'reports/method-comparison-20261201/comparison.csv'
    runs, sources = {}, {}
    key = lambda r: (r['level'], r['task_id'], r['init_index'], r['repeat'])
    expected = {(l, t, i, 0) for l in range(3) for t in range(5) for i in range(10)}
    for item in csv.DictReader(registry.open()):
        variant = item['variant']
        if item['batch'] != 'H200' or variant not in VARIANTS:
            continue
        assert variant not in runs
        path = ROOT / item['source']
        rows = json.loads(path.read_text())['rows']
        assert len(rows) == 150 and {key(r) for r in rows} == expected
        assert all(r['gpu_name'] == 'NVIDIA H200' and r['common_sigma_action'] == .5 and r['applied_cbf'] for r in rows)
        runs[variant] = rows
        sources[item['source']] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert set(REQUIRED_VARIANTS).issubset(runs)
    baseline = {key(r): r for r in runs['baseline']}
    for rows in runs.values():
        for row in rows:
            ref = baseline[key(row)]
            assert all(row[k] == ref[k] for k in ['seed', 'bddl_sha256', 'init_sha256'])

    grouped, paired = [], []
    for level, levels in [('L1', [1]), ('L2', [2]), ('L1+L2', [1, 2])]:
        for variant in VARIANTS:
            if variant not in runs:
                continue
            rows = [r for r in runs[variant] if r['level'] in levels]
            for outcome, selected in [('all', rows), ('success', [r for r in rows if r['SR']]), ('failure', [r for r in rows if not r['SR']])]:
                if selected:
                    grouped.append(dict(variant=variant, level=level, outcome=outcome, **metrics(selected)))
            if variant == 'baseline':
                continue
            for outcome, a, b in [('both_success', 1, 1), ('baseline_only', 1, 0), ('method_only', 0, 1), ('both_fail', 0, 0)]:
                selected = [r for r in rows if baseline[key(r)]['SR'] == a and r['SR'] == b]
                if not selected:
                    continue
                refs = [baseline[key(r)] for r in selected]
                ma, mb = metrics(refs), metrics(selected)
                record = dict(variant=variant, level=level, pair_outcome=outcome, episodes=len(selected))
                for k in ['mean_common_cost', 'mean_steps', 'intervention_frequency_pct', 'low_motion_window_pct']:
                    record['baseline_' + k] = ma[k]
                    record['method_' + k] = mb[k]
                paired.append(record)
    write_csv(OUT / 'outcome-strata.csv', grouped)
    write_csv(OUT / 'paired-outcomes.csv', paired)
    (OUT / 'provenance.json').write_text(json.dumps(dict(
        sources=sources, registry_sha256=hashlib.sha256(registry.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        interpretation='Descriptive post-hoc analysis of already published tests, not an extra evaluation, parameter-selection rule, or causal estimate. Outcome conditioning changes the comparison population.'), indent=2) + '\n')
    lines = ['# Intervention versus task completion: descriptive check', '',
        'All records are existing H200 formal tests, with matched states, scenario hashes and seeds. Each level has50 episodes. Cost is the common reporting-sigma0.5 discounted episode cost; it is not critic Q.', '',
        '## All L1+L2 episodes', '',
        '| Variant | N | SR | Cost | Steps | Intervention frequency | Low-motion windows |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in grouped:
        if r['level'] == 'L1+L2' and r['outcome'] == 'all':
            lines.append(f"| {r['variant']} | {r['episodes']} | {r['SR_pct']:.1f}% | {r['mean_common_cost']:.3f} | {r['mean_steps']:.1f} | {r['intervention_frequency_pct']:.2f}% | {r['low_motion_window_pct']:.2f}% |")
    lines += ['', '## Same initial states where both baseline and method succeed', '',
        '| Method | Level | Pairs | Baseline cost | Method cost | Baseline steps | Method steps |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in paired:
        if r['pair_outcome'] == 'both_success':
            lines.append(f"| {r['variant']} | {r['level']} | {r['episodes']} | {r['baseline_mean_common_cost']:.3f} | {r['method_mean_common_cost']:.3f} | {r['baseline_mean_steps']:.1f} | {r['method_mean_steps']:.1f} |")
    lines += ['', '## Interpretation limits', '',
        '- Lower intervention alone is insufficient; task success and safe success remain primary. A(lambda0) also changes the policy, so a decrease is not uniquely attributable to the learned constraint.',
        '- Both-success pairs ask whether lower cost appears only because of failed tasks. They condition on an outcome affected by the methods and are not an unbiased causal comparison or a substitute for all episodes.',
        '- Low-motion fraction means the end effector remains within1cm of the first position in a60-control-observation window (~3s). It is pooled by eligible-window count here. It is not an OOD measure or a definitive stuck detector; grasping can also have low motion.',
        '- A single training seed and small per-task samples limit claims. No new parameters or checkpoints were selected using this analysis.', '',
        '[All outcome strata](outcome-strata.csv) · [All matched outcome groups](paired-outcomes.csv) · [Provenance](provenance.json)']
    (OUT / 'README.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
