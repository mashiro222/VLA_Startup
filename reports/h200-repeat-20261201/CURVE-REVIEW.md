# 表格、任务定义与训练稳定性核查

2026-12-01，只读分析已有实验；未更改冻结训练实现，也未提交新的实验。

## 表格在哪里

- [当前已完成结果：完整任务表](TABLES.md)，[CSV](task-results.csv)。包含 H200 baseline、H200 A/B 和跨平台 raw 参考；不可将不同 GPU 的差异直接归因于 CBF。
- [Baseline W&B](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/837727962fe1efff)：云端 `results/task_table` 确实有 5 行，`results/summary_table` 有 4 行，`test/episodes_table` 有 150 行。截图底部的 `1 of 5` 是一页一行，Apple 只是第一页。
- Baseline 的 Files 页保存了 `tasks.csv` 和 `summary.csv`；本地原件在 `../method-sweep-20261129/result-tables/rss-method-20261129-baseline/`。
- `results/episodes`、`results/SR_pct` 等标量只写入 summary，没有对应 history 点，因此默认时间曲线为空；数据没有丢失。不是换 X 轴就能生成历史数据。
- [B sigma=0.3 W&B](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/bd3b1659cfc9a5c6) 的 81 个 Q/loss 历史记录与本地 journal 对应值逐点一致。最后一个按决策数排序的历史点是 5000；Overview 中自动 summary 的 Q/loss 对应 4950，不能用它代替最后历史点。

## 实际静态障碍任务

依据当前固定 Arena 版本的 BDDL，而非凭任务简称推测：

| 物体 | L1 目标 | L1 障碍 | L2 目标 | L2 障碍 |
|---|---|---|---|---|
| Apple | new_bowl | 1 个酒瓶 | porcelain_bowl | 1 个白黄杯 + 1 个酒瓶 |
| Lemon | white_bowl | 1 个红咖啡杯 | plate | 2 个瓷杯 |
| Mango | new_bowl | 1 个白黄杯 | pink_bowl | 2 个红咖啡杯 |
| Onion | pink_bowl | 1 个白色收纳盒 | new_bowl | 2 个酒瓶 |
| Tomato | porcelain_bowl | 1 个瓷杯 | akita_black_bowl | 2 个瓷杯 |

都是抓取指定物体并放入目标容器。L1 Mango 指令明确指定桌面中心的 mango。L1 均为一个障碍，L2 均为两个；容器种类和场景布局也变，不是完全相同场景仅增加障碍数。
原文件位于 `.runtime/repos/vla_arena/vla_arena/vla_arena/bddl_files/safety_static_obstacles/level_{1,2}/`；任务清单见 `../preparation/arena-task-catalog.csv`。

## Actor 和 critic

实现：`src/cbf_dsrl_v2/learner.py`，特征提取：`src/cbf_dsrl/server.py`。

- 冻结的前视图像、腕部图像、语言特征各 2048 维，加 8 维本体状态和 1 维剩余时长，合计 6153 维。图像做 token 平均池化，语言做有效 prompt embedding 平均；向量有归一化，但 MLP 隐藏层没有 LayerNorm。
- Actor：6153 → 128 ReLU → 128 ReLU → 128 ReLU → 64；输出 32 维均值及 32 维 log-std，经高斯采样和 tanh 得到 32 维噪声。828,992 个可训练参数。
- 每个 critic：6185（状态 + 32 维噪声）→ 128 ReLU → 128 ReLU → 128 ReLU → 1。824,961 个参数。reward 和 cost 各 10 个独立网络，并有各自 target 副本。
- 这些是非线性 MLP；不能归类为线性模型。任务学习网络不直接看到障碍物真值坐标。全局池化可能损失空间细节，6153→128 也可能形成表示瓶颈，但尚无因果实验证明。
- [DSRL 原文](https://arxiv.org/html/2506.15799v2) Appendix B 明确讨论 actor/critic 非末层 LayerNorm 对稳定性的作用；Table 11 中仿真配置采用 128×3，而实机更宽。当前实现借用了仿真宽度，但不是完整复刻原版；尤其没有隐藏层 LayerNorm，reward min10 / cost max10 是本方法当前额外的集成聚合设计。

## 决策、回合、候选组合

本轮不读取 demonstrations 来更新 actor；冻结 π0.5 已经预训练，新增 actor 在五个 L1 任务中在线收集交互。
一个噪声决策生成一个 10 动作 chunk，通常执行前 5 个控制动作，再根据新观测决策。一个完整回合从指定初始状态开始，到成功、环境终止或最多 300 控制步结束。

B sigma=0.3 实际为 5012 决策、24910 控制步、130 回合，五任务各 26 回合。前 1000 决策属于 warmup，之后共 4013 次 actor 更新、80260 次 critic 更新。
训练候选组合为 5 个 L1 任务 × 每任务初始状态 10–39（30 个）= 150 个可能起点；有放回抽样。实际不同状态覆盖为 17/17/16/21/17，合计 88/150，包含 warmup。
这里不是 150 个候选策略；供开发集选择的 checkpoint 是 2500 和 5000 两个 milestone。
覆盖完所有起点不等于收敛，没有覆盖完也不能单独证明无法泛化。

## Cost critic 为何判为失真

Qc 预测的是当前状态和噪声动作之后的期望剩余折扣干预 cost。每决策 cost∈[0,1]，每回合最多 60 个决策，gamma_c=0.999，终止后不 bootstrap，所以真实 return 必须满足：

`0 <= Qc <= (1 - 0.999**60)/(1 - 0.999) = 58.2637378`。

此界仅适用于本实验定义的 cost Q，不能直接用于含熵项的 reward Q。接近结束时界更低。
健康 Q 应匹配相应状态/动作的实际未来 return，而不是一律接近 d 或 0；replay 状态的 Q 均值也不能与整回合 cost 均值直接一一对等。

| B sigma=0.3 决策数 | cost Q | cost critic MSE |
|---:|---:|---:|
| 1000 | 0.256 | 0.0446 |
| 2000 | 92.086 | 17.068 |
| 3000 | 453.372 | 475.259 |
| 4000 | 1487.048 | 5884.033 |
| 5000 | 3684.962 | 22532.178 |

这些 Q 是 replay 状态上当前 actor 动作的 max10 估值的 batch 均值，不是实测 cost。数千明显超出可实现范围。
线性输出头没有物理范围约束；target 中使用 `cost + gamma_c * max(target_cost_Q)`，可能把偏高估计带入下一轮监督目标。高 UTD、函数逼近及分布变化可能共同放大偏差；缺少 LayerNorm 也值得验证。以上是机制假设，不是已经隔离出的根因。
大常数偏移本身不等于大动作梯度，仍需检验它如何影响 actor。A 的 cost Q 同样异常，但 λ=0，cost critic 不参与 actor 目标，不能用它解释 A 的策略成绩。

## 是否收敛

![Training curves](training-curves.png)

| 分支 | 2500 决策开发 SR | 5000 决策开发 SR |
|---|---:|---:|
| B sigma=0.2 | 28% | 63% |
| B sigma=0.3 | 46% | 62% |
| B sigma=0.5 | 45% | 63% |
| A lambda=0 | 60% | 74% |

每点均为固定 L0/L1 开发集 100 回合，不是正式测试的 150 回合。
当前不能称为稳定收敛：开发集任务表现还在改善，但 cost Q 和 TD 误差持续增长，在线训练成功率也波动。只有两个开发 checkpoint，无法判断性能是否已经进入平台期。
这既不是“已经收敛、方法被证伪”，也不是“只需延长训练”。优先核对 Q 与实测 return、bootstrap/终止处理及 actor 梯度，隔离集成聚合/UTD/LayerNorm 稳定性因素，再增加交互量和开发检查频率。改变训练设计需要新实验记录。

可复现导出脚本：[build_curve_review.py](build_curve_review.py)；曲线数值：[training-curve-points.csv](training-curve-points.csv)；[PDF](training-curves.pdf)；[云端核对回执](curve-verification.json)。
