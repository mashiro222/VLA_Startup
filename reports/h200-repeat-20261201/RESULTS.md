# H200 重跑结果

核验时间：2026-12-01T10:32:58-05:00。正式测试均为五任务 × 三等级 × 初始状态0–9 = 150回合；独立逐回合重算，并与W&B核对。

| 方法 | SR | Safe SR | L0 / L1 / L2 SR | CBF干预步占比 | 共同cost（σ=0.5） |
|---|---:|---:|---|---:|---:|
| π0.5+CBF，既有H200基准 | 68.0% | 65.3% | 78% / 80% / 46% | 8.40% | 1.804 |
| B-s020 | 47.33% | 46.67% | 60% / 58% / 24% | 6.37% | 1.447 |
| B-s030 | 60.67% | 53.33% | 76% / 66% / 40% | 4.72% | 0.683 |
| B-s050 | 48.00% | 44.67% | 60% / 52% / 32% | 4.64% | 0.789 |
| A | 66.67% | 58.00% | 90% / 68% / 42% | 6.31% | 0.770 |

所有四组都按开发集规则选择5000决策checkpoint。固定λ=0.1的首个作业在warmup发生SIGABRT，未产生有效结果；补跑见[回执](retry-C-l010-20261201.json)。

B三组均未超过π0.5+CBF基准。σ=0.3在三组B中的测试SR最高，但不能用正式测试集挑参数后声称独立验证。共同干预cost下降约20%/62%/56%，同时任务成功率下降；较少干预本身不能证明策略更优或OOD更少。A也减少了干预，需保留该对照来区分一般RL收益与安全cost贡献。

CC为Arena原有碰撞计数，safe SR还取决于碰撞发生在哪些成功回合；CC下降不等于safe SR上升。这里只包含一个训练seed。

[CSV](comparison.csv) · [逐回合核验](results-verification.json) · [完整运行说明](README.md)

[完整分任务表格](TABLES.md) · [分任务CSV](task-results.csv) · [训练曲线及网络核查](CURVE-REVIEW.md)

后续只读核查：[训练流程、d与critic诊断、无CBF的L0对照](TRAINING-DIAGNOSIS.md)。发现cost Q明显超过有限时域真实累计cost上界，需先核查学习稳定性；同时确认raw/CBF跨平台L0差异并非观测到的CBF干预。

2026-12-01 更新：[包含历史 UCR/A100 和新 H200 批次的完整总表](../h200-completion-20261201/ALL-RESULTS.md)。LayerNorm 调试单独记录，不混入原实现的 GPU 对照。

[LayerNorm 实现与 H200 critic 调试方案（独立版本）](https://github.com/mashiro222/VLA_Startup/blob/codex/critic-layernorm-debug/reports/critic-ln-debug-20261201/README.md)：job16428230，8小时；尚未产生新的结论。

2026-12-01 12:41 EST：[新增独立 LayerNorm B-σ0.3 训练与正式150评估](https://github.com/mashiro222/VLA_Startup/blob/codex/critic-layernorm-debug/reports/layernorm-b-s030-20261201/README.md)，job16430603，paid/H200/inferno/4h；自动λ初值0.01、d1.2083、5000决策，不依赖debug16428230。尚无新结果。
