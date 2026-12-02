"""Plot completed, paired reward-critic numerical probes (not policy scores)."""
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/critic-ln-debug-20261202'


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Render in a compute allocation')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout='constrained')
    sources, table = {}, []
    for ln, folder, color in [
        (False, 'reward-bootstrap-long', '#b74a46'),
        (True, 'reward-ln-bootstrap-long', '#2474aa'),
    ]:
        for reduction, style in [('min', '--'), ('mean', '-')]:
            path = OUT / folder / (reduction + '.json')
            data = json.loads(path.read_text())
            assert data['actor_unchanged'] and data['alpha_unchanged']
            if reduction == 'mean':
                assert data['paired_rng_end_verified']
            if ln:
                assert data['paired_draws_match_noln']
                assert data['linear_initialization_matches_noln']
            rows = data['records']
            assert rows[-1]['critic_updates'] == 80260
            sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
            label = ('Critic LN' if ln else 'No LN') + ' / ' + reduction + ' TD'
            x = [r['critic_updates'] for r in rows]
            for ax, key in zip(axes, ['q_min_mean', 'terminal_Q_MAE', 'gradient_norm']):
                ax.plot(x, [r[key] for r in rows], color=color, ls=style, lw=1.6, label=label)
            table.append(dict(case=label, job=data['job'], **rows[-1]))

    axes[0].set_ylabel('Mean min-head reward Q (symlog)')
    axes[0].set_yscale('symlog', linthresh=100)
    axes[0].set_title('Q on fixed replay actions')
    axes[1].set_ylabel('Terminal Q absolute error (log)')
    axes[1].set_yscale('log')
    axes[1].set_title('Known terminal-reward targets')
    axes[2].set_ylabel('Critic gradient norm (log)')
    axes[2].set_yscale('log')
    axes[2].set_title('Actual optimization gradients')
    for ax in axes:
        ax.set_xlabel('Critic optimizer updates')
        ax.grid(True, alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(fontsize=8)
    fig.savefig(OUT / 'reward-bootstrap-comparison.png', dpi=180)
    fig.savefig(OUT / 'reward-bootstrap-comparison.pdf')
    plt.close(fig)
    with (OUT / 'reward-bootstrap-endpoints.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    provenance = dict(
        plot_job=os.environ['SLURM_JOB_ID'], sources=sources,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        controls='Fixed original actor and alpha, paired replay/actions/initial linear weights; 80260 updates per case.',
        limitations='Training replay only; one initialization. Soft Q includes entropy. This is not an online policy-performance result or an unbiased Q calibration experiment.',
    )
    (OUT / 'reward-bootstrap-comparison-provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(OUT / 'reward-bootstrap-comparison.png', flush=True)


if __name__ == '__main__':
    main()
