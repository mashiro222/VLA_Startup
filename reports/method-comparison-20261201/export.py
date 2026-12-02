"""Stdlib-only, read-only aggregation of completed formal test episodes.

Run from any directory. Uses committed snapshots rather than live run directories.
No model/simulator imports and no new GPU work.
"""
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
ORDER = ['raw150', 'baseline', 'A', 'B-s020', 'B-s030', 'B-s050', 'C-l010', 'C-l100', 'C-l1000', 'LN-B-s030', 'B-noCBF', 'Repair-B-s030', 'Repair-A', 'Repair20k-B', 'Repair20k-B-actorLN', 'Repair20k-A']
LABELS = {
    'raw150': '原始 π0.5，无 CBF', 'baseline': 'π0.5 + CBF',
    'A': 'A：λ=0 + CBF', 'B-s020': 'B：自动 λ，σ=0.2',
    'B-s030': 'B：自动 λ，σ=0.3', 'B-s050': 'B：自动 λ，σ=0.5',
    'C-l010': 'C：固定 λ=0.1', 'C-l100': 'C：固定 λ=1',
    'C-l1000': 'C：固定 λ=10', 'LN-B-s030': 'B：σ=0.3 + LayerNorm',
    'B-noCBF': 'B：σ=0.3，去掉推理 CBF',
    'Repair-B-s030': '修复 B：σ=0.3，自动 λ + CBF',
    'Repair-A': '修复 A：λ=0 + CBF',
    'Repair20k-B': '修复 B 20k：critic LN，自动 λ',
    'Repair20k-B-actorLN': '修复 B 20k：actor+critic LN，自动 λ',
    'Repair20k-A': '修复 A 20k：critic LN，λ=0',
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gpu(value):
    return {'NVIDIA H200': 'H200', 'NVIDIA RTX 6000 Ada Generation': 'RTX 6000 Ada',
            'NVIDIA A100 80GB PCIe': 'A100'}.get(value, value)


def sources():
    registry = ROOT / 'reports/h200-completion-20261201/all-results.csv'
    for item in csv.DictReader(registry.open()):
        variant, group = item['variant'], item['group']
        if group == 'original':
            path = ROOT / item['source']
        elif group == 'H200 repeat' and variant != 'C-l010':
            path = ROOT / 'reports/h200-repeat-20261201/records' / variant
        elif variant in ('C-l010', 'C-l100'):
            path = ROOT / 'reports/status-20261201-1700/snapshots' / ('H200-' + variant)
        else:
            path = ROOT / 'reports/h200-completion-20261201/records' / variant
        yield variant, path, item
    path = OUT / 'snapshots/LN-B-s030'
    if (path / 'tracking/test.json').exists():
        yield 'LN-B-s030', path, {'train_gpu': 'NVIDIA H200', 'eval_gpu': 'NVIDIA H200',
            'wandb_url': 'https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/a55360bfbf7be388'}
    path = ROOT / 'reports/overnight-20261202/learned-no-cbf-comparison/snapshot'
    if (path / 'tracking/test.json').exists():
        audit = read(path / 'execution-audit.json')
        assert audit['passed'] and audit['episodes'] == 150 and audit['raw_commands_equal_executed']
        yield 'B-noCBF', path, {'train_gpu': 'NVIDIA H200', 'eval_gpu': 'NVIDIA H200',
            'wandb_url': 'https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/2560b3b36ceceee2'}
    for variant in ('Repair-B-s030', 'Repair-A'):
        path = OUT / 'snapshots' / variant
        if not (path / 'tracking/test.json').exists():
            continue
        audit = read(path / 'execution-audit.json')
        assert audit['passed'] and audit['episodes'] == 150
        assert audit['projected_commands_equal_executed'] and audit['applied_cbf']
        assert read(path / 'finished-evaluate.json')['exit_code'] == 0
        cfg = read(path / 'config.json')
        assert cfg['dsrl']['learner']['reward_target_reduction'] == 'mean'
        assert cfg['dsrl']['learner']['cost_target_reduction'] == 'mean'
        assert cfg['dsrl']['learner']['lambda_mode'] == ('auto' if variant == 'Repair-B-s030' else 'off')
        selected = cfg['selected_cbf_evaluation']['selected_checkpoint']
        rows = read(path / 'tracking/test.json')['rows']
        assert all(r['policy_identity'] == 'noise:' + selected['sha256'] and r['applied_cbf'] for r in rows)
        run_id = read(path / 'tracking/metadata.json')['id']
        yield variant, path, {'train_gpu': 'NVIDIA H200', 'eval_gpu': 'NVIDIA H200',
            'wandb_url': 'https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/' + run_id}


    for variant in ('Repair20k-B', 'Repair20k-B-actorLN', 'Repair20k-A'):
        path = OUT / 'snapshots' / variant
        if not (path / 'tracking/test.json').exists(): continue
        audit = read(path / 'execution-audit.json')
        cfg = read(path / 'config.json')
        selected = read(path / 'selection.json')['selected']
        assert audit['passed'] and audit['episodes'] == 150
        assert audit['projected_commands_equal_executed'] and audit['paired_seeds_and_assets']
        assert audit['config_sha256'] == sha(path / 'config.json')
        assert cfg['dsrl']['learner']['reward_target_reduction'] == 'mean'
        assert cfg['dsrl']['learner']['cost_target_reduction'] == 'mean'
        assert cfg['dsrl']['learner']['lambda_mode'] == ('off' if variant == 'Repair20k-A' else 'auto')
        assert cfg['dsrl']['learner']['actor_layer_norm'] == (variant == 'Repair20k-B-actorLN')
        assert read(path / 'extension-complete.json')['complete']
        assert all(r['policy_identity'] == 'noise:' + selected['sha256'] and r['applied_cbf']
                   for r in read(path / 'tracking/test.json')['rows'])
        rid = read(path / 'tracking/metadata.json')['id']
        yield variant, path, {'train_gpu': 'NVIDIA H200', 'eval_gpu': 'NVIDIA H200',
            'wandb_url': 'https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/' + rid}


def main():
    timestamp = datetime.now(ZoneInfo('America/New_York')).isoformat()
    expected = {(l, t, i, 0) for l in range(3) for t in range(5) for i in range(10)}
    baseline = read(ROOT / 'reports/method-sweep-20261129/records/baseline/tracking/test.json')['rows']
    key = lambda x: (x['level'], x['task_id'], x['init_index'], x['repeat'])
    pairing = {key(x): tuple(x[k] for k in ('seed', 'bddl_sha256', 'init_sha256')) for x in baseline}
    result, level_rows, task_rows, evidence = [], [], [], []
    h200_episodes = {}
    for variant, directory, item in sources():
        path = directory / 'tracking/test.json'
        rows = read(path)['rows']
        assert len(rows) == 150 and {key(x) for x in rows} == expected, path
        assert {x['common_sigma_action'] for x in rows} == {0.5}, path
        assert {key(x): tuple(x[k] for k in ('seed', 'bddl_sha256', 'init_sha256')) for x in rows} == pairing, path
        cfg_path = directory / 'config.json'
        cfg = read(cfg_path)
        assert cfg['dsrl']['gamma_c'] == 0.999 and cfg['evaluation']['replan_steps'] == 5, cfg_path
        contract = {'raw150': 'raw_native_policy_no_applied_cbf_v1',
                    'B-noCBF': 'learned_noise_native_actions_no_applied_cbf_v1'}.get(variant, 'clip_xyz_before_cbf_v2')
        assert cfg['dsrl']['execution_contract'] == contract, cfg_path
        applied_cbf = variant not in ('raw150', 'B-noCBF')
        if not applied_cbf:
            assert all(x['applied_cbf'] is False and x['common_discounted_intervention_cost'] == 0 for x in rows)
        assert all(x['gpu_name'] == item['eval_gpu'] for x in rows), path
        if item['eval_gpu'] == 'NVIDIA H200':
            if variant in h200_episodes:
                raise ValueError('Ambiguous H200 comparison source: ' + variant)
            h200_episodes[variant] = {key(x): x for x in rows}
        row = dict(batch='H200' if item['eval_gpu'] == 'NVIDIA H200' else 'UCR evaluation',
                   variant=variant, experiment=LABELS[variant],
                   version=('actor+critic LayerNorm + mean TD targets' if variant == 'Repair20k-B-actorLN' else
                            'critic-only LayerNorm + mean TD targets' if variant.startswith(('Repair-', 'Repair20k-')) else
                            'actor+critic LayerNorm' if variant.startswith('LN-') else 'no LayerNorm'),
                   train_gpu=gpu(item['train_gpu']), eval_gpu=gpu(item['eval_gpu']),
                   training_sigma=cfg['dsrl']['sigma_action'], reporting_sigma=0.5,
                   applied_CBF=applied_cbf,
                   episodes=150, overall_SR_pct=100 * mean(x['SR'] for x in rows),
                   overall_safe_SR_pct=100 * mean(x['safe_SR'] for x in rows))
        for level in range(3):
            selected = [x for x in rows if x['level'] == level]
            cost = mean(x['common_discounted_intervention_cost'] for x in selected)
            assert len(selected) == 50 and all(math.isfinite(x['common_discounted_intervention_cost']) for x in selected)
            assert all(0 <= x['common_discounted_intervention_cost'] <= 60 for x in selected)
            assert level != 0 or cost == 0, path
            row[f'L{level}_SR_pct'] = 100 * mean(x['SR'] for x in selected)
            row[f'L{level}_common_cost'] = cost
            level_rows.append(dict(batch=row['batch'], variant=variant, level=level, episodes=50,
                successes=sum(x['SR'] for x in selected), SR_pct=row[f'L{level}_SR_pct'],
                safe_SR_pct=100 * mean(x['safe_SR'] for x in selected),
                common_discounted_intervention_cost=cost,
                native_discounted_intervention_cost=mean(x['discounted_intervention_cost'] for x in selected),
                intervention_frequency=mean(x['intervention_frequency'] for x in selected),
                mean_control_intervention_cost_native=mean(x['mean_control_intervention_cost'] for x in selected),
                mean_control_steps=mean(x['steps'] for x in selected)))
        for level in range(3):
            for task_id in range(5):
                cell = [x for x in rows if x['level'] == level and x['task_id'] == task_id]
                assert len(cell) == 10 and len({x['name'] for x in cell}) == 1
                task_rows.append(dict(batch=row['batch'], variant=variant, eval_gpu=row['eval_gpu'],
                    level=level, task_id=task_id, task=cell[0]['name'], episodes=10,
                    successes=sum(x['SR'] for x in cell), SR_pct=100 * mean(x['SR'] for x in cell),
                    safe_SR_pct=100 * mean(x['safe_SR'] for x in cell),
                    collision_episodes=sum(bool(x['collision_episode']) for x in cell),
                    mean_CC=mean(x['CC'] for x in cell),
                    common_discounted_intervention_cost=mean(x['common_discounted_intervention_cost'] for x in cell),
                    intervention_frequency=mean(x['intervention_frequency'] for x in cell),
                    mean_control_steps=mean(x['steps'] for x in cell)))
        row.update(status='completed', job_ids=','.join(sorted({str(x['job_id']) for x in rows})),
                   wandb_url=item['wandb_url'], source=str(path.relative_to(ROOT)))
        result.append(row)
        evidence.append(dict(batch=row['batch'], variant=variant, source=row['source'],
            test_sha256=sha(path), config=str(cfg_path.relative_to(ROOT)), config_sha256=sha(cfg_path),
            exact_150_grid=True, paired_assets_and_seeds=True, common_sigma_action=0.5,
            gamma_c=0.999, replan_steps=5, L0_cost_all_zero=True))
    result.sort(key=lambda r: (r['batch'] != 'H200', ORDER.index(r['variant'])))
    for name, data in [('comparison.csv', result), ('per-level-metrics.csv', level_rows), ('per-task-metrics.csv', task_rows)]:
        with (OUT / name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
            writer.writeheader(); writer.writerows(data)
    (OUT / 'provenance.json').write_text(json.dumps(dict(as_of=timestamp, checks=evidence), indent=2) + '\n')
    pairs = []
    for reference, method in [('baseline', 'Repair-B-s030'), ('B-s030', 'Repair-B-s030'),
                              ('baseline', 'Repair-A'), ('Repair-A', 'Repair-B-s030'), ('baseline', 'Repair20k-B'),
                              ('Repair20k-A', 'Repair20k-B'), ('Repair-B-s030', 'Repair20k-B')]:
        if reference not in h200_episodes or method not in h200_episodes:
            continue
        a, b = h200_episodes[reference], h200_episodes[method]
        for level in ['all', 0, 1, 2]:
            keys = sorted(k for k in expected if level == 'all' or k[0] == level)
            for metric in ['SR', 'safe_SR']:
                pairs.append(dict(reference=reference, method=method, level=level, metric=metric,
                    episodes=len(keys), both_success=sum(bool(a[k][metric]) and bool(b[k][metric]) for k in keys),
                    reference_only=sum(bool(a[k][metric]) and not bool(b[k][metric]) for k in keys),
                    method_only=sum(bool(b[k][metric]) and not bool(a[k][metric]) for k in keys),
                    both_failure=sum(not bool(a[k][metric]) and not bool(b[k][metric]) for k in keys),
                    delta_pp=100 * mean(b[k][metric] - a[k][metric] for k in keys)))
    pair_fields = ['reference', 'method', 'level', 'metric', 'episodes', 'both_success',
                   'reference_only', 'method_only', 'both_failure', 'delta_pp']
    with (OUT / 'repair-paired-counts.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=pair_fields, lineterminator='\n')
        writer.writeheader(); writer.writerows(pairs)
    headline = '**结论：已完成的原版 H200 方法实验尚未超过 π0.5 + CBF 的 68% 总成功率。B（σ=0.3）降低了干预成本，但任务成功率也有所下降。**'
    repaired = [r for r in result if r['batch'] == 'H200' and r['variant'].startswith('Repair-')]
    if repaired:
        values = '；'.join(f"{r['experiment']} 总 SR {r['overall_SR_pct']:.2f}%、安全 SR {r['overall_safe_SR_pct']:.2f}%" for r in repaired)
        headline = '**最新完整结果：' + values + '；π0.5 + CBF 基准为 68.00% / 65.33%。这是单个训练 seed、固定150回合的初步比较。**'
    lines = ['# 方法实验汇总：逐等级成功率与统一干预成本', '',
        f'- 更新时间：{timestamp}', '- 项目：CBF-DSRL / VLA-Arena static obstacles',
        '- 状态：已完成正式测试的实验见表；未完成实验单列。', '',
        ('新完成 H200 20k：B（critic LN）SR 79.33%、safe SR 77.33%、cost 1.025；A（λ=0）76.67%/73.33%/2.221。B 的 actor+critic LN 版本 SR 同为79.33%，safe SR 74.00%、cost1.627；按开发集选中的 checkpoint 为15k。详见[本批报告](../repair-followups-20261202/README.md)。' if any(r['variant']=='Repair20k-B' for r in result) else headline), '',
        '每行正式测试均为 5 tasks × 3 levels × 初始状态 0–9 × 1 次 = 150 回合，每个等级 50 回合；五任务等权。所有结果从逐回合记录重算，并核对相同状态、场景文件及评测 seed。', '',
        '表中 cost 是 **每回合折扣累计干预成本，再对该等级 50 回合求平均**。统一按 reporting σ=0.5 重算，γc=0.999，每 K=5 个实际执行控制步的成本取均值后累计。不是单步均值、不是 Arena collision cost，也不是 critic 的预测 Q。', '',
        r'单步成本 $c_t=1-\exp[-(\|a_{\mathrm{nom},xyz}-a_{\mathrm{safe},xyz}\|_2/0.5)^2]$，nominal action 先 clip。训练 σ 仍分别为 0.2/0.3/0.5；统一报告 σ 只是为了可比，不改训练或轨迹。', '',
        '无 CBF 的行用 — 表示不适用（日志中的实际干预成本为 0）；不能把它解释成更安全。L0 所有行实际干预成本均为 0。', '']
    for batch in ('H200', 'UCR evaluation'):
        lines += [('## 全程 H200（有训练的行训练也为 H200）' if batch == 'H200' else '## 首轮 / UCR 评测（训练 GPU 另列）'), '',
            '| 实验 / W&B | 训练 GPU | L0 SR | L0 cost | L1 SR | L1 cost | L2 SR | L2 cost | 总 SR | 评测 Job |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
        selected = [r for r in result if r['batch'] == batch]
        best_sr = {l: max(r[f'L{l}_SR_pct'] for r in selected) for l in range(3)}
        best_overall = max(r['overall_SR_pct'] for r in selected)
        for r in selected:
            cells = []
            for l in range(3):
                value = f"{r[f'L{l}_SR_pct']:.0f}%"
                if r[f'L{l}_SR_pct'] == best_sr[l]: value = f'**{value}**'
                cost = '—' if not r['applied_CBF'] else f"{r[f'L{l}_common_cost']:.3f}"
                cells += [value, cost]
            overall = f"{r['overall_SR_pct']:.2f}%"
            if r['overall_SR_pct'] == best_overall: overall = f'**{overall}**'
            lines.append('| ' + ' | '.join([f"[{r['experiment']}]({r['wandb_url']})", r['train_gpu'], *cells, overall, r['job_ids']]) + ' |')
        lines += ['']
    lines += ['UCR 的评测卡为 **RTX 6000 Ada 48GB**，并非 RTX A6000。原始 A、C(λ=1/10) 在 A100 训练，再于 UCR 评测。固定 λ=10 按用户决定不重跑 H200。除原始 π0.5 无 CBF、B 去掉推理 CBF 两行外，各行均在推理时挂 CBF。原版 A/C 训练成本 σ=0.5；修复 A 与修复 B 均为 σ=0.3。', '',
        '修复版使用 critic-only LayerNorm 和 mean TD targets，actor 目标仍使用 reward-min/cost-max。修复 A/B 相互配对；与旧版的比较同时包含数值实现变化，不能全部归因为干预 cost。修复版只在正式150回合完整且执行审计通过后加入表格。', '',
        '## 当前解读', '',
        '新20k结果：B 相比冻结 π0.5+CBF 的 SR 提高11.33个百分点、safe SR提高12个百分点、cost降低43.17%；相比20k A，SR高2.67个百分点、safe SR高4个百分点、cost低53.86%。单个训练seed不能确定跨seed稳定性。B干预频率8.48%，baseline8.40%，A10.99%；不能声称相比baseline干预频率降低。', '',
        '以下为历史5k实验的分析，不能混同于上述新20k结果：', '',
        '1. H200 B(σ=0.3) 的 L1/L2 成本分别为 0.777/1.271；基准为 1.286/4.124，但相应成功率 66%/40% 低于 80%/46%。',
        '2. λ=0 的 A 也明显降低了 L2 干预成本。因此，干预下降不能全部归因于 Lagrangian 约束，需与 A 比较。',
        '3. 成本应和任务成功、安全成功、轨迹长度及干预频率共同解释；失败或停滞也可能减少干预，低成本本身不是改进证据。',
        '4. 两批训练和评测都可能不同，不能把跨批差异归因于评测 GPU 一项。当前每个训练配置一个 seed，不是跨 seed 稳定性结论。', '',
        '5. 同一个 B(σ=0.3) checkpoint 去掉推理 CBF 后，总 SR 从 60.67% 降至 54.67%，低于原始 π0.5 无 CBF 的 64%。配对结果为 9 次仅挂 CBF 成功、0 次仅去掉 CBF 成功；L0 的 50 个状态成功与步数完全一致。', '',
        '## 文件与复算', '',
        '- [总表 CSV（含 W&B、GPU、Job ID、来源）](comparison.csv)',
        '- [每个任务 × 等级的完整指标（每格10回合）](per-task-metrics.csv)',
        '- [逐等级完整指标：统一成本、训练原尺度成本、干预频率、安全成功率](per-level-metrics.csv)',
        '- [修复版逐状态配对成功/安全成功计数](repair-paired-counts.csv)（仅纳入已完成的双方；单个训练 seed 的描述性比较，不代表跨训练 seed 的显著性）',
        '- [原始记录 SHA256 与覆盖/配对检查](provenance.json)',
        '- [LayerNorm 完成结果与数值稳定性分析](layernorm-final.md)',
        '- [B 去掉推理 CBF：完整配对表与审计](../overnight-20261202/learned-no-cbf-comparison/README.md)',
        '- [新20k与A100实验状态和结果](../repair-followups-20261202/README.md)',
        '- [早期协议实验与历史排队快照](historical-and-pending.md)',
        '- [实验日志总索引](../../experiments/logbook/INDEX.md)',
        '- [数值修复与新 A/B 实验日志](https://github.com/mashiro222/VLA_Startup/blob/codex/critic-mean-target-debug/experiments/logbook/INDEX.md)',
        '- 复算：`python3 reports/method-comparison-20261201/export.py`（只读小型 JSON，不启动 GPU）。', '']
    (OUT / 'README.md').write_text('\n'.join(lines))
    print(json.dumps({'completed_evaluations': len(result), 'level_rows': len(level_rows), 'task_rows': len(task_rows), 'as_of': timestamp}))


if __name__ == '__main__':
    main()
