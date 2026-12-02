"""Plot recorded critic/lambda trajectories; no new model or simulation work."""
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/critic-ln-debug-20261202'


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Render in a compute allocation')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cases={
        'A: lambda=0':(ROOT.parent/'VLA_Startup/runs/rss-h200-repeat-20261201-A','#67727e'),
        'B: automatic lambda':(ROOT.parent/'VLA_Startup/runs/rss-h200-repeat-20261201-B-s030','#1874b5'),
        'B: actor + critic LayerNorm':(ROOT/'runs/rss-layernorm-20261201-B-s030','#d87820'),
    }
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    hashes={}
    for name,(run,color) in cases.items():
        rows=[]
        for path in sorted((run/'training').glob('episode-*.json')):
            hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            r=json.loads(path.read_text())
            if 'cost_q' in r.get('metrics',{}):rows.append(r)
        x=[r['train_decisions'] for r in rows]
        axes[0].plot(x,[r['metrics']['cost_q'] for r in rows],label=name,color=color,lw=1.8)
        axes[1].plot(x,[r['dual']['lagrange_multiplier'] for r in rows],label=name,color=color,lw=1.8)
    bound=(1-.999**60)/(1-.999)
    axes[0].axhline(bound,color='#111111',ls='--',lw=1,label=f'Max. initial cost return: {bound:.2f}')
    axes[0].set_yscale('symlog',linthresh=1)
    axes[0].set_ylim(bottom=0,top=6000)
    axes[0].set_ylabel('Logged actor-action cost Q (symlog)')
    axes[0].set_title('Critic estimates during online training')
    axes[1].set_ylabel('Lagrange multiplier after episode update')
    axes[1].set_title('Actual multiplier trajectory')
    for ax in axes:
        ax.set_xlabel('Collected noise decisions')
        ax.grid(True,alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        ax.legend(fontsize=8,loc='upper left')
    fig.savefig(OUT/'training-critic-lambda.png',dpi=180)
    fig.savefig(OUT/'training-critic-lambda.pdf')
    plt.close(fig)
    (OUT/'training-critic-lambda-provenance.json').write_text(json.dumps(dict(
        job=os.environ['SLURM_JOB_ID'],sources=hashes,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        warning='Single-seed pilot runs, different trajectories. Numerical stability does not establish better task success. Dashed line is the global maximum initial cost return, not the smaller state-specific bound.'),indent=2)+'\n')
    print(OUT/'training-critic-lambda.png',flush=True)


if __name__=='__main__':main()
