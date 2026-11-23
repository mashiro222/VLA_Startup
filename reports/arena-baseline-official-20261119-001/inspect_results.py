"""Recheck saved evaluation artifacts and build a portable result review."""
from pathlib import Path
import base64
import csv
import hashlib
import html
import json
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RUN = ROOT / 'runs/arena-baseline-official-20261119-001'
rows = json.loads((RUN / 'episodes.json').read_text())
summary = json.loads((RUN / 'summary.json').read_text())
manifest = json.loads((RUN / 'manifest.json').read_text())
policy = json.loads((RUN / 'policy-audit.json').read_text())
config = json.loads((RUN / 'config.json').read_text())
assert len(rows) == 50
assert sorted(r['episode'] for r in rows) == list(range(50))
assert all(r['init_index'] == 0 for r in rows)
assert config['init_state_selection_mode'] == 'first' and config['init_state_offset'] == 0
assert config['replan_steps'] == 5 and config['task_level'] == 0
assert sum(r['success'] for r in rows) == summary['successes'] == 41
assert json.loads((RUN / 'finished.json').read_text())['exit_code'] == 0
assert 'Episode error:' not in (RUN / 'evaluation.log').read_text()
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h
           for p, h in manifest['sources_sha256'].items())
assert hashlib.sha256((RUN / 'config.json').read_bytes()).hexdigest() == manifest['config_sha256']
queries = 0
for r in rows:
    with np.load(RUN / f"episode-{r['episode']:03d}.npz") as d:
        assert all(np.isfinite(d[k]).all() for k in ('actions', 'states', 'chunks'))
        assert len(d['actions']) == r['steps'] + config['num_steps_wait']
        assert len(d['states']) == len(d['chunks']) == (r['steps'] + 4) // 5
        queries += len(d['states'])
for i, task in enumerate(summary['by_task']):
    group = [r for r in rows if r['task_id'] == i]
    assert len(group) == task['episodes'] == 10
    assert sum(r['success'] for r in group) == task['successes']
failed = [r for r in rows if not r['success']]
assert len(failed) == 9 and all(r['steps'] == 300 for r in failed)
review = {
    'review_date': '2026-11-23', 'scope': 'Saved official-default L0 evaluation; not a full train/eval audit',
    'coverage_complete': True, 'episodes': 50, 'successes': 41, 'success_rate': .82,
    'policy_queries': queries, 'image_comparisons': queries * 2,
    'image_mismatches': sum(r['adapter_image_mismatches'] for r in rows),
    'state_max_abs_difference': max(r['adapter_state_max_abs_difference'] for r in rows),
    'auto_vs_explicit_norm_equal': policy['auto_vs_previous_explicit_norm_equal'],
    'saved_arrays_finite': True, 'source_and_config_hashes_match': True,
    'failures_zero_based_episode_ids': [r['episode'] for r in failed],
    'failure_control_steps': [r['steps'] for r in failed],
    'successful_steps_min_median_max': [min(r['steps'] for r in rows if r['success']),
        statistics.median(r['steps'] for r in rows if r['success']),
        max(r['steps'] for r in rows if r['success'])],
    'episode_seconds_sum': sum(r['seconds'] for r in rows),
    'scheduler': {'job_id': '15876589', 'state': 'COMPLETED', 'exit_code': '0:0',
        'start_est': '2026-11-19 16:08:36', 'end_est': '2026-11-19 16:30:50', 'elapsed': '00:22:14'},
    'limitations': ['Only one initial state per task; ten stochastic repetitions.',
        'No replan=1 arm was run.', 'No paired causal attribution against the old harness.',
        'No training clips or camera-extrinsic audit in this review.',
        'Visual inspection sampled five frames each from one successful and four failed videos.'],
}
(OUT / 'verification.json').write_text(json.dumps(review, indent=2) + '\n')
with (ROOT / 'runs/cbf-single-gpu-20261111-001/full/summary/by-task.csv').open() as f:
    old = {int(r['task_id']): r for r in csv.DictReader(f) if r['condition'] == 'C0' and r['level'] == '0'}
names = ['Apple', 'Lemon', 'Mango', 'Onion', 'Tomato']
table = ''.join(f"<tr><td>{names[i]}</td><td>{t['successes']}/10</td><td>{t['success_rate']:.0%}</td>"
    f"<td>{float(old[i]['success']):.0%}（100 局）</td></tr>" for i, t in enumerate(summary['by_task']))
clips = []
for p in sorted((RUN / 'rollouts').rglob('*.mp4')):
    label = p.name.split('--episode=')[1]
    data = base64.b64encode(p.read_bytes()).decode()
    clips.append(f'<figure><figcaption>{html.escape(label)}</figcaption><video controls preload="none" '
                 f'src="data:video/mp4;base64,{data}"></video></figure>')
page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>π0.5 Arena L0 结果核查</title>
<style>body{max-width:1050px;margin:32px auto;padding:0 20px;font:17px/1.65 system-ui;color:#203040}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #cbd5df;padding:8px;text-align:left}
.clips{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}figure{margin:0}
video{width:100%}figcaption{font-size:12px;overflow-wrap:anywhere}li{margin:.4em 0}code{overflow-wrap:anywhere}</style>
<h1>π0.5 Arena：L0 默认评估结果核查</h1><p>核查日期：2026-11-23。所有成功率均为实测。</p>
<h2>录像与范围</h2><p>以下是本次评估保存的首条成功/失败录像，共 9 条。画面为评估器保存的第三视角；
不是包含腕部相机的完整模型输入。人工检查覆盖 1 条成功、4 条失败录像各 5 个采样帧。
本次使用已发布 checkpoint，没有训练样本视频，未完成训练端相机和数据审计。</p><div class="clips">'''
page += ''.join(clips) + '</div>'
page += f'''<h2>实测结果：41/50，82%</h2><p>Job 15876589 于 2026-11-19 16:30:50 EST 正常完成，
耗时 22 分 14 秒，1 张 A100 80GB。50 局完整，无评估异常被计成失败。累计 cost 均为 0。</p>
<table><tr><th>任务</th><th>本次成功数</th><th>本次成功率</th><th>旧结果（不同协议）</th></tr>{table}
<tr><td>总计</td><td>41/50</td><td>82%</td><td>78.6%（500 局）</td></tr></table>
<p>本次每任务固定初始状态 0 重复 10 次；旧结果每任务 50 个初始状态各重复 2 次。
随机数管理和环境生命周期等也不同。82% 与 78.6% 的差距不构成改进的因果证据。</p>
<h2>实际配置</h2><p>官方 pi05_vla_arena checkpoint；Arena {manifest['arena_commit']}；
模型预测 10 步，每执行 5 步重新推理；L0 static obstacles 五任务；10 步初始化等待；最多 300 控制步；
NumPy seed 7；服务端 JAX key(0) 在任务和 episode 间连续使用。CBF、DSRL、DetAug 均未启用。</p>
<h2>CONFIRMED · 已核实</h2><ul>
<li>重算成功数与汇总一致；源文件和配置 SHA256 与提交时记录一致。</li>
<li>{queries} 次模型调用、{queries * 2} 次两路图像比较：旧适配器与官方预处理输出无差异；状态最大绝对差 0。</li>
<li>官方自动查找的 checkpoint 归一化统计与旧代码显式指定的统计完全相同。
日志中的 fallback 警告最终成功加载统计，不能解释为未做归一化。</li>
<li>动作、状态和预测序列全部有限；保存的动作数与 episode 长度一致。</li>
<li>9 次失败全部达到 300 步上限。成功轨迹长度最小/中位/最大为 76/107/265 步。</li>
<li>4 条失败录像的采样帧中，目标物体仍留在桌上，机器人移向容器；这只是抽查观察，未对全部失败逐帧分类。</li></ul>
<h2>NEEDS REVIEW · 尚未确定</h2><ul>
<li>根因仍不明确；这个结果没有复现“90% 多”的目标，也不能据此证明旧评估代码错误。</li>
<li>未运行 FailBank 的 replan_steps=1 配置；不能从此次结果推断改成每步推理会提高多少。</li>
<li>只覆盖五个固定场景，不能估计全部 50 个初始状态上的总体成功率。</li>
<li>输入预处理一致性只覆盖本次轨迹，不证明两套完整推理服务、训练数据或所有配置完全等价。</li>
<li>没有训练视频、训练/评估逐维分位数对比、腕部相机几何核查，因此本报告是范围限定的结果核查。</li></ul>
<h2>下一步</h2><p>在相同 checkpoint、环境版本、初始状态与采样设置下，配对比较每 1 步和每 5 步重新推理。
优先覆盖多个初始状态；该对照尚未提交。</p><h2>原始证据</h2>
<p><code>{RUN}</code></p><p>summary.json、episodes.json、policy-audit.json、manifest.json、
evaluation.log、server.log、finished.json、episode-*.npz。核查脚本与 verification.json 位于本报告目录。</p></html>'''
(OUT / 'review.html').write_text(page)
print(json.dumps(review, indent=2))
print(OUT / 'review.html')
