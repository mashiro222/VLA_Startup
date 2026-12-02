# LayerNorm B σ=0.3：正式测试 SR 54%，未优于原版

- 日期：2026-12-01；核验时间约 21:50 EST。
- 项目：CBF-DSRL / VLA-Arena static obstacles。
- 状态：completed，150/150 回合；H200 Job 16430603，ExitCode 0:0。
- 运行时间：14:17:19–17:23:13 EST，共 3h05m54s。
- [W&B](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/a55360bfbf7be388) 已完成同步，terminal event 已记录。

**结果：actor 和 critic 同时加入 LayerNorm 后，训练日志中的 cost Q 膨胀明显减轻，但正式任务成功率从原版 B 的 60.67% 降到 54%。该实验不支持 LayerNorm 已改善策略表现。**

| 指标 | π0.5 + CBF | 原版 B σ=0.3 | B σ=0.3 + LayerNorm |
|---|---:|---:|---:|
| 总 SR | **68.00%** | 60.67% | 54.00% |
| 总 safe SR | **65.33%** | 53.33% | 47.33% |
| L0 SR | **78%** | 76% | 62% |
| L1 SR | **80%** | 66% | 54% |
| L2 SR | **46%** | 40% | **46%** |
| L1 common intervention cost | 1.286 | 0.777 | **0.594** |
| L2 common intervention cost | 4.124 | **1.271** | 1.540 |
| Overall common intervention cost | 1.804 | **0.683** | 0.711 |
| L2 safe SR | **46%** | 24% | 26% |

Cost 使用主表统一 σ=0.5 的每回合折扣累计均值；L0 cost 三组均为 0。safe SR 指任务成功且 Arena 累计 collision cost 为零。

L2 的 46% 任务成功率虽然追平基准，但安全成功率只有 26%，不能宣称安全表现追平基准。L1 干预成本下降，而 L2 成本相对原版 B 反而上升。该版本尚未实现成功率与干预成本同时改善。

## 设置和可追溯性

同样的 frozen π0.5、5 个 L1 训练任务、初始状态 10–39、seed=7、σ=0.3、d=1.208255305998498、warmup=1000、UTD=20；actor 和 critic 的三层 128 宽 MLP 均加入 hidden LayerNorm（eps=1e-6）。训练实际完成 5010 决策 / 133 回合，4011 actor updates / 80220 critic updates。

按预先定义的开发集规则在 2500/5000 决策 checkpoint 中选择 5000：开发集 L0/L1 初始状态 40–49，safe SR / SR=61% / 61%。正式测试仍是 5×3×10、初始状态 0–9；不是按正式测试挑 checkpoint。

导出器验证了全部 150 回合、状态/场景哈希、seed 配对及统一成本参数；检查记录在 [provenance.json](provenance.json)。[配置](snapshots/LN-B-s030/config.json)、[选模记录](snapshots/LN-B-s030/selection.json)、[完整逐回合结果](snapshots/LN-B-s030/tracking/test.json)。

## Debug 能说明什么

5000 决策时，cost Q 从原版的约 3684.96 降到约 15.79，cost critic loss 从约 22532.18 降到约 0.704；[日志摘录](layernorm-training-comparison.json)。两次训练的 replay 数据不同，因此这说明数值膨胀减轻，不足以证明 Q 对实际 return 的估计正确。

该实验同时改了 actor 与 critic，不能从这个单一对比判断是 actor LayerNorm、critic 估计、探索还是其他训练机制导致任务表现下降。专项 debug 的固定 replay、梯度检查及 Monte Carlo return 对照仍有必要。

截至 21:49 EST，8 小时 H200 debug Job 16428230 仍 PENDING / Priority，账户 gts-jli741-paid，inferno，nice=0。调度器预计 12 月 2 日 07:18:30 EST 启动，属于可变预测，不是保证。没有把该排队任务写成已完成诊断，也没有因本次结果另提交大批训练。
