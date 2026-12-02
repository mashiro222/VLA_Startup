"""Plot completed numerical evidence; no policy or evaluation is run."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/critic-target-debug-20261202/online-evidence'
summary=json.loads((OUT/'summary.json').read_text())
rows=list(csv.DictReader((OUT/'online-diagnostics.csv').open()))
colors={'LN-control':'#ce7b2b','repair':'#16769c'}
labels={'LN-control':'Actor+critic LN, extreme TD targets',
        'repair':'Critic LN + mean TD targets'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'savefig.dpi':180})
fig,axes=plt.subplots(2,2,figsize=(12,8))
for variant in colors:
    data=sorted([r for r in rows if r['variant']==variant],key=lambda r:int(r['decisions']))
    x=[int(r['decisions']) for r in data]
    axes[0,0].plot(x,[float(r['cost_q_actor_mean']) for r in data],color=colors[variant],label=labels[variant])
    axes[0,1].plot(x,[float(r['cost_td_residual_std']) for r in data],color=colors[variant],label=labels[variant])
axes[0,0].set(title='Online cost-Q scale',ylabel='Mean max-head Q on sampled actions',xlabel='Noise decisions',yscale='log')
axes[0,1].set(title='Online cost TD residual spread',ylabel='Residual standard deviation',xlabel='Noise decisions',yscale='log')
axes[0,0].legend(fontsize=8,loc='upper left')
phases=['original','layernorm','mean_targets_final5000']
data=[next(s for s in summary if s['phase']==phase) for phase in phases]
if any(s['episodes']!=10 for s in data):raise ValueError('All three MC phases must be complete')
x=np.arange(3);w=.36
names=['Original\nno LN','Actor+critic LN\nextreme targets','Critic LN\nmean targets']
axes[1,0].bar(x-w/2,[s['initial_Q_mean'] for s in data],w,label='Initial cost Q',color='#674f98')
axes[1,0].bar(x+w/2,[s['observed_cost_mean'] for s in data],w,label='Observed cost return',color='#339a83')
axes[1,0].set(title='Fixed-policy cost calibration',ylabel='Mean over 10 trajectories (log scale)',yscale='log',xticks=x,xticklabels=names)
axes[1,0].legend(fontsize=9)
for i,s in enumerate(data):
    for offset,key in [(-w/2,'initial_Q_mean'),(w/2,'observed_cost_mean')]:
        value=s[key];axes[1,0].text(i+offset,value*1.18,f'{value:.2f}',ha='center',fontsize=8)
axes[1,0].set_ylim(.1,18000)
axes[1,1].bar(x-w/2,[s['initial_Q_return_MAE'] for s in data],w,label='Initial-action error',color='#674f98')
axes[1,1].bar(x+w/2,[s['last_Q_return_MAE'] for s in data],w,label='Last-action error',color='#339a83')
axes[1,1].set(title='Cost-Q absolute error',ylabel='Mean absolute error (log scale)',yscale='log',xticks=x,xticklabels=names)
axes[1,1].legend(fontsize=9)
for ax in axes.flat:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.suptitle('Numerical repair improves critic calibration; task performance is evaluated separately',fontsize=13)
fig.text(.5,.015,'MC: five L1 tasks × two registered episode seeds, training init10; different final policies.\n'
         'Ten trajectories per policy are diagnostic, not a success benchmark. Online batches and policy distributions change during learning.',
         ha='center',fontsize=9)
fig.tight_layout(rect=[0,.065,1,.95])
for suffix in ['png','pdf']:fig.savefig(OUT/f'critic-calibration.{suffix}')
provenance={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in ['summary.json','online-diagnostics.csv']}
provenance['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(OUT/'plot-provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
print('Saved critic-calibration.png and .pdf',flush=True)
