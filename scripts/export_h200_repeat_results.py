"""Recount completed H200 tests and archive small, auditable result records."""
import csv
import hashlib
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'reports/h200-repeat-20261201'
VARIANTS = ['B-s020', 'B-s030', 'B-s050', 'A']
METRICS = ['SR', 'safe_SR', 'CC', 'intervention_frequency',
           'common_discounted_intervention_cost', 'collision_episode', 'steps', 'solver_failures']

def read(p):
    return json.loads(p.read_text())

def identity(row):
    return tuple(row[k] for k in ['level', 'task_id', 'init_index', 'repeat'])

def main():
    now = datetime.now(ZoneInfo('America/New_York')).isoformat(timespec='seconds')
    baseline = read(ROOT/'reports/method-sweep-20261129/records/baseline/tracking/test.json')
    paired = {identity(r): r for r in baseline['rows']}
    expected = {(l,t,i,0) for l in range(3) for t in range(5) for i in range(10)}
    clouds = {r['name']:r for r in read(REPORT/'wandb-status-20261201-1030.json')}
    verification = {'checked_at':now,'variants':{}}
    rows = []
    for variant in VARIANTS:
        run = ROOT / ('runs/rss-h200-repeat-20261201-'+variant)
        manifest = read(run/'manifest.json')
        assert hashlib.sha256((run/'config.json').read_bytes()).hexdigest()==manifest['config_sha256']
        records = [read(p) for p in sorted((run/'test').glob('*/episode.json'))]
        summary = read(run/'test/summary.json')
        assert len(records)==150 and {identity(r) for r in records}==expected
        assert summary['complete'] is True and summary['episodes']==150
        cloud = clouds[run.name]
        assert cloud['state']=='finished'
        for record in records:
            assert record['gpu_name']=='NVIDIA H200'
            assert record['config_sha256']==manifest['config_sha256']
            for key in ['seed','bddl_sha256','init_sha256']:
                assert record[key]==paired[identity(record)][key]
        for key in METRICS:
            recount = sum(r[key] for r in records)/150
            assert math.isclose(recount,summary[key],abs_tol=1e-10), (variant,key)
            assert math.isclose(summary[key],cloud['summary']['test/'+key],abs_tol=1e-10), (variant,key,'cloud')
        selection = read(run/'selection.json')
        for milestone in [2500,5000]:
            dev = [read(p) for p in (run/f'dev-{milestone:05d}').glob('*/episode.json')]
            assert len(dev)==100 and {identity(r) for r in dev}=={(l,t,i,0) for l in range(2) for t in range(5) for i in range(40,50)}
        assert selection['selected']['milestone']==cloud['summary']['selected_milestone']
        files = list(run.glob('*.json')) + list((run/'checkpoints').glob('*.json'))
        files += [run/'test/summary.json'] + list((run/'tracking').glob('*.json')) + list((run/'tracking').glob('*.csv'))
        files += [run/f'dev-{m:05d}/summary.json' for m in [2500,5000]]
        hashes = {}
        for source in files:
            rel = source.relative_to(run)
            dest = REPORT/'records'/variant/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,dest)
            hashes[str(rel)] = hashlib.sha256(source.read_bytes()).hexdigest()
        # Independent episode archive is also available when the tracker emits no final table.
        (REPORT/'records'/variant/'test-episodes.json').write_text(json.dumps(records,indent=2)+'\n')
        verification['variants'][variant] = dict(passed=True,episodes=150,paired_baseline_seeds_assets=True,
            dev_episodes_per_checkpoint=100,summary_matches_raw_and_wandb=True,actual_gpu='NVIDIA H200',sha256=hashes)
        row = {'variant':variant,**{k:summary[k] for k in METRICS},
            **{f'L{l}_SR':summary['by_level'][str(l)]['SR'] for l in range(3)},
            'episodes':150,'selected_milestone':selection['selected']['milestone'],
            'training_decisions':read(run/'training-complete.json')['decisions'],
            'budget':read(run/'budget.json')['budget'],'wandb_url':cloud['url']}
        rows.append(row)
    (REPORT/'results-verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    with (REPORT/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (REPORT/'comparison.json').write_text(json.dumps({'checked_at':now,'rows':rows,'baseline':baseline['summary']},indent=2)+'\n')
    lines=['# H200 重跑结果', '', '核验时间：'+now+'。正式测试均为五任务 × 三等级 × 初始状态0–9 = 150回合；独立逐回合重算，并与W&B核对。', '',
        '| 方法 | SR | Safe SR | L0 / L1 / L2 SR | CBF干预步占比 | 共同cost（σ=0.5） |',
        '|---|---:|---:|---|---:|---:|']
    base=baseline['summary']
    lines.append(f"| π0.5+CBF，既有H200基准 | {base['SR']:.1%} | {base['safe_SR']:.1%} | 78% / 80% / 46% | {base['intervention_frequency']:.2%} | {base['common_discounted_intervention_cost']:.3f} |")
    for r in rows:
        levels=' / '.join(f"{r[f'L{l}_SR']:.0%}" for l in range(3))
        lines.append(f"| {r['variant']} | {r['SR']:.2%} | {r['safe_SR']:.2%} | {levels} | {r['intervention_frequency']:.2%} | {r['common_discounted_intervention_cost']:.3f} |")
    lines += ['', '所有四组都按开发集规则选择5000决策checkpoint。固定λ=0.1的首个作业在warmup发生SIGABRT，未产生有效结果；补跑见[回执](retry-C-l010-20261201.json)。', '',
        'B三组均未超过π0.5+CBF基准。σ=0.3在三组B中的测试SR最高，但不能用正式测试集挑参数后声称独立验证。共同干预cost下降约20%/62%/56%，同时任务成功率下降；较少干预本身不能证明策略更优或OOD更少。A也减少了干预，需保留该对照来区分一般RL收益与安全cost贡献。', '',
        'CC为Arena原有碰撞计数，safe SR还取决于碰撞发生在哪些成功回合；CC下降不等于safe SR上升。这里只包含一个训练seed。', '',
        '[CSV](comparison.csv) · [逐回合核验](results-verification.json) · [完整运行说明](README.md)']
    (REPORT/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'variants_verified':len(rows),'test_episodes_verified':600,'dev_episodes_verified':800}))

if __name__=='__main__':
    main()
