# 20k延长训练与A100复现：最新结果

更新时间：2026-12-02T17:18:40.388568-05:00。三个H200组完成；固定λ0.01在恢复；A100训练中。

**B（仅critic LN）正式150回合达到79.33%成功率、77.33%安全成功率。** 三个新结果都已通过逐回合完整性、相同seed/场景/初始状态、checkpoint身份和实际执行CBF动作检查。

| 实验 | 选中决策数 | L0 SR | L1 SR | L2 SR | 总SR | 安全SR | 统一干预cost | 干预步比例 | W&B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| π0.5+CBF基线 | — | 78% | 80% | 46% | 68.00% | 65.33% | 1.804 | 8.40% | 见总表 |
| 修复B 5k（critic LN） | 5000 | 78% | 76% | 42% | 65.33% | 64.67% | 1.252 | 7.43% | 见总表 |
| B | 20000 | 84% | 98% | 56% | 79.33% | 77.33% | 1.025 | 8.48% | [run](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/00bb668956fbffdc) |
| B-actorLN | 15000 | 94% | 94% | 50% | 79.33% | 74.00% | 1.627 | 9.03% | [run](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/2826b3a88920680f) |
| A | 20000 | 92% | 94% | 44% | 76.67% | 73.33% | 2.221 | 10.99% | [run](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/f9b8385e3545a5b9) |

所有新训练总预算20k；B-actorLN由独立开发集选择15k checkpoint，B/A选择20k。正式评估每等级50回合。cost统一reporting σ=0.5，是每回合折扣累计CBF干预成本的平均，不是碰撞cost。

## 解释

- 训练预算增加后A和B都改善，说明5000决策限制了此前结果；不能将全部改善归功于约束。
- B相对20k A多成功4/150回合，多安全成功6/150回合；cost降低53.86%，干预步比例8.48%对10.99%。目前只有一个训练seed。
- B相对冻结基线cost降低43.17%，但干预频率8.48%对8.40%并未下降。支持修正量减少，不能支持干预频率降低或证明OOD减少。
- critic校准：B20k的10条固定policy诊断轨迹中，预测cost Q均值1.191、真实return均值1.312、MAE0.473；全replay Q最大14.677，22/20000条违反各自剩余时域理论上界。爆炸得到控制，但不等于完全收敛或校准无误。
- B-actorLN训练到20k后lambda为0，但正式测试采用开发集选中的15k checkpoint；不能把最终20k的lambda当作15k部署状态。

## 未完成与故障恢复

- 固定λ0.01：16494188在约50决策时发生原生渲染SIGABRT（read_pixels），不是观测到critic爆炸。12:14后allocation一直保留，没有训练推进；17:13检查时才触发原配置重启。该停滞已记录，不能把RUNNING当作有效训练。
- 原allocation剩余时间用于重试；后续paid H200续跑16507607已提交，afterany:16494188，6h/inferno/nice0，费用上限$8.48。保持原config、seed和算法。每10回合保存latest，后续恢复其完整状态；没有checkpoint时才从同seed重新开始。
- A100（16494308）：B σ0.3/自动λ/critic LN、5k，训练评估均A100。仍在训练，尚无正式结果。它与H2005k比较，不与20k做单纯硬件对比。
- W&B训练记录正常；两组B的summary/task表已补传且云端校验通过，A组正在补传。原始日志和CSV均完整保留。

## 设置与证据

- [最初登记与资源配置](https://github.com/mashiro222/VLA_Startup/blob/main/reports/repair-followups-20261202/registration.md)
- [所有历史及新结果总表](https://github.com/mashiro222/VLA_Startup/blob/main/reports/method-comparison-20261201/README.md)
- [总表CSV](https://github.com/mashiro222/VLA_Startup/blob/main/reports/method-comparison-20261201/comparison.csv)
- [逐任务完整指标](https://github.com/mashiro222/VLA_Startup/blob/main/reports/method-comparison-20261201/per-task-metrics.csv)
- [代码/配置与日志](https://github.com/mashiro222/VLA_Startup/tree/codex/critic-mean-target-debug/reports/repair20k-20261202)
- B/A训练为L1五任务init10–39；开发为L0/L1 init40–49；正式测试为L0/L1/L2 init0–9；σ0.3，d1.208255305998498，seed7；CBF先clip，intervention-only learning cost。
- 本轮源自已经看过的5k正式结果，是探索性追加实验；新checkpoint仍只按开发集选择。

- [最新运行进度快照](https://github.com/mashiro222/VLA_Startup/blob/main/reports/repair-followups-20261202/status-latest.json)；[最初提交记录](https://github.com/mashiro222/VLA_Startup/blob/main/reports/repair-followups-20261202/jobs.json)保留不覆盖。
