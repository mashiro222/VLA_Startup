"""One table for archived original runs and H200 repeats; never merge hardware."""
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
OLD=ROOT/'reports/method-sweep-20261129/records'


def read(p):return json.loads(p.read_text())


def main():
    sources=[('original',x,OLD/x) for x in ['B-s020','B-s030','B-s050','C-l010','C-l100','C-l1000','baseline','A','raw150']]
    sources += [('H200 repeat',x,ROOT/'runs'/('rss-h200-repeat-20261201-'+x)) for x in ['B-s020','B-s030','B-s050','C-l010','A']]
    sources += [('H200 completion',x,ROOT/'runs'/('rss-h200-completion-20261201-'+x)) for x in ['C-l100','raw150']]
    rows=[]
    for group,variant,run in sources:
        train=read(run/'runtime-train.json').get('gpu','unknown') if (run/'runtime-train.json').exists() else '—'
        p=run/'tracking/test.json'
        data=read(p)['rows'] if p.exists() else []
        row=dict(group=group,variant=variant,version='original / no LayerNorm',train_gpu=train,
                 eval_gpu='—',episodes=len(data),SR_pct='',safe_SR_pct='',L0_SR_pct='',L1_SR_pct='',L2_SR_pct='',
                 status='no completed test archived',source=str(run.relative_to(ROOT)),wandb_url='')
        if data:
            assert len(data)==150
            assert {(r['level'],r['task_id'],r['init_index'],r['repeat']) for r in data}=={(l,t,i,0) for l in range(3) for t in range(5) for i in range(10)}
            row.update(eval_gpu=', '.join(sorted({r['gpu_name'] for r in data})),status='completed',
                       SR_pct=100*sum(r['SR'] for r in data)/150,safe_SR_pct=100*sum(r['safe_SR'] for r in data)/150)
            for l in range(3):row[f'L{l}_SR_pct']=100*sum(r['SR'] for r in data if r['level']==l)/50
        if variant=='C-l1000':row['status']+='; H200 rerun omitted by user'
        if (run/'tracking/metadata.json').exists():
            identity=read(run/'tracking/metadata.json')['id']
            row['wandb_url']='https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/'+identity
        rows.append(row)
    with (OUT/'all-results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# Original and H200 experiment results','',
           'Exported '+datetime.now(timezone.utc).isoformat()+'. Completed results are independently recounted from 150 episode records. Missing cells mean no completed result archived here, not zero success. Scheduler status is in jobs.json, not inferred from this table.',
           '', 'UCR hardware is RTX 6000 Ada (48GB), not RTX A6000. Original A/C training was on A100; their evaluation was on UCR. H200 rows use fresh training where applicable. The existing baseline already uses H200.',
           '', 'LayerNorm diagnostics are a separate version and are not mixed into these original-implementation comparisons.', '',
           '| Batch | Variant | Training GPU | Evaluation GPU | SR | Safe SR | L0 / L1 / L2 SR | Status |',
           '|---|---|---|---|---:|---:|---|---|']
    def pct(v):return '—' if v=='' else f'{v:.2f}%'
    for r in rows:
        levels=' / '.join(pct(r[f'L{l}_SR_pct']) for l in range(3))
        lines.append(f"| {r['group']} | {r['variant']} | {r['train_gpu']} | {r['eval_gpu']} | {pct(r['SR_pct'])} | {pct(r['safe_SR_pct'])} | {levels} | {r['status']} |")
    lines += ['', '[CSV including source paths and W&B links](all-results.csv) · [New H200 job receipts](jobs.json)', '',
              'Refresh: `python reports/h200-completion-20261201/export_all.py`. Results are archived snapshots, not a live UCR query.']
    (OUT/'ALL-RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('Exported',len(rows),'registered rows,',sum(r['episodes']==150 for r in rows),'completed results')


if __name__=='__main__':main()
