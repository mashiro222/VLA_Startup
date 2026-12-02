# 当前正式对比之外的实验

更新：2026-12-02。主表见 [README](README.md)。这里的早期结果使用不同的初始状态范围、运行循环或 CBF 成本实现，不应与当前 150 回合主表合并计算。

## 补充状态与历史记录

- **H200 B σ=0.3 + actor/critic LayerNorm 已完成**：150/150 正式测试，总 SR 54%、safe SR 47.33%，现已加入主表。[W&B](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/a55360bfbf7be388)，Job 16430603 于 12 月 1 日 17:23 EST 成功结束；[结果解读](layernorm-final.md)。
- **H200 critic 专项 debug 已完成本轮诊断**：原 Job16428230 因误读不含 replay 的推理 checkpoint 失败。12月2日已修复读取完整训练存档，完成固定 replay 数值对照、MC 校准、原 LN 控制复现、修复 A/B 训练与正式150评测；包含两次渲染故障的诊断和恢复。[完整夜间记录与实际 job 时间线](../overnight-20261202/README.md)。修复 B/A 的正式结果已进入主表；不是仍在等待原 debug job。
- **Stella static K8**：作业失败而非仍在运行。254/750 回合完成，仅 L1 有完整 250 回合，因此不能给 L0/L2 或全套成功率；详见下表。
- 检查点下载一致性、CUDA/连接预检、标定和开发集 checkpoint 选择不是新的正式测试分支，不重复计入主表。失败后重提同一配置的 job 也不算新的科学实验。

## StellaVLA 与 π0.5 基准诊断

未挂 CBF 的实验没有实际 CBF intervention cost，标为 —，不拿 Arena 的 collision cost 代替。

| 实验 | 测试范围 | L0 SR | L1 SR | L2 SR | intervention cost | 来源 / W&B |
|---|---|---:|---:|---:|---|---|
| StellaVLA static K5 | 每等级 5×50，共 750 | 76.0% | 78.8% | 74.0% | —（无 CBF） | [日志](../../experiments/logbook/2026-11-23-stellavla-full/log.md)，该早期运行未启用 W&B |
| StellaVLA dynamic K5 | 每等级 5×50，共 750 | 68.4% | 51.2% | 24.4% | —（无 CBF） | [日志](../../experiments/logbook/2026-11-23-stellavla-full/log.md)，未启用 W&B |
| StellaVLA static K8 | 原计划 750，实际 254 | 未完成（3/250） | 80.0%（200/250） | 未完成（1/250） | —（无 CBF） | [日志](../../experiments/logbook/2026-11-28-stellavla-static-k8/log.md)，未启用 W&B |
| π0.5 官方配置，A100 | 每任务初始状态 0 重复 10 次，共 50 | 82.0% | — | — | —（无 CBF） | [日志](../../experiments/logbook/2026-11-19-arena-baseline-official/log.md)，无 W&B 记录 |
| π0.5 官方 native loop，H200 | 同一官方 50 回合协议 | 86.0% | — | — | —（无 CBF） | [日志](../../experiments/logbook/2026-11-23-rss-official-default-reference/log.md)，无 W&B 记录 |
| π0.5 old loop 复测，H200 | 官方 50 回合协议 | 86.0% | — | — | —（无 CBF） | [日志](../../experiments/logbook/2026-11-23-pi05-repeatability/log.md)，无 W&B 记录 |
| π0.5 全 L0 初始状态，H200 | 5×50=250 | 78.0% | — | — | —（无 CBF） | [日志](../../experiments/logbook/2026-11-23-rss-expanded-baseline/log.md)，无 W&B 记录 |
| π0.5 K1 / K5 小型配对诊断 | 两种 K 各 L0/L1 每级 15，共 60 | 两者均 80.0% | 两者均 66.7% | — | —（无 CBF） | [日志](../../experiments/logbook/2026-11-23-rss-dsrl-pilot/log.md)，无 W&B 记录 |

上面均为本地实测，不是论文或 leaderboard 报告值。不同 GPU/loop 的运行不足以单独建立 GPU 的因果效应。

## 11 月 26 日早期 313 决策 checkpoint 配对测试

这是旧实现、旧成本定义、初始状态 **40–49** 的结果。每组 150 回合；同一 H200，Job 16192201。早期 policy 只在 Apple L1 训练了 8 回合 / 313 决策，不能与当前五任务 5000 决策实验混为同一训练设置。

此表 cost 采用当时保存的**原生折扣累计成本**，σ=0.0022384842644036173 米（对应动作尺度约 0.2），不是主表统一 σ=0.5 的 clip-first 成本，数值只能在此旧版表内比较。

| 实验 | L0 SR | L0 cost | L1 SR | L1 cost | L2 SR | L2 cost | 总 SR |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原始 π0.5，无 CBF | 78% | — | 70% | — | 50% | — | 66.00% |
| π0.5 + 旧版 CBF | 78% | 0.000 | 74% | 4.211 | 52% | 6.771 | 68.00% |
| 313 决策 policy + 旧版 CBF | 52% | 0.000 | 50% | 2.592 | 22% | 2.891 | 41.33% |

无 CBF 的 raw 组虽然保存了反事实投影成本，但并未执行这些修正，故不将其写成实际 intervention cost。旧版 raw 反事实 L0/L1/L2 成本分别为 0/4.362/7.910。

[实验日志与路径](../../experiments/logbook/2026-11-26-rss-smoke-checkpoint-eval/log.md)；[原始汇总快照](legacy-smoke-comparison.json)。该早期运行没有 W&B 链接。

更早的非本轮 RSS 方法运行仍保存在项目 `reports/`；本页整理的是本次 RSS 实验讨论涉及的基准诊断、Stella 与方法实验。标定、训练 smoke、失败重试的时间线见 [完整实验日志索引](../../experiments/logbook/INDEX.md)。

## Stella 与当前150状态对应的补充汇总（2026-12-02）

从已完成K5 static750筛选init0–9，核验150个状态/seed/场景文件/prompt匹配当前正式测试：SR为L0 82%、L1 78%、L2 76%，总78.67%；safe SR为82%/48%/28%，总52.67%。这是旧H100结果的固定子集，并非新H200复测。[完整表与证据](../stellavla-static150-subset-20261202/README.md)。
