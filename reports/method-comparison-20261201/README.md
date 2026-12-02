# 方法实验汇总：逐等级成功率与统一干预成本

- 更新时间：2026-12-02T06:11:31.183145-05:00
- 项目：CBF-DSRL / VLA-Arena static obstacles
- 状态：已完成正式测试的实验见表；未完成实验单列。

**最新完整结果：修复 B：σ=0.3，自动 λ + CBF 总 SR 65.33%、安全 SR 64.67%；修复 A：λ=0 + CBF 总 SR 69.33%、安全 SR 68.00%；π0.5 + CBF 基准为 68.00% / 65.33%。这是单个训练 seed、固定150回合的初步比较。**

每行正式测试均为 5 tasks × 3 levels × 初始状态 0–9 × 1 次 = 150 回合，每个等级 50 回合；五任务等权。所有结果从逐回合记录重算，并核对相同状态、场景文件及评测 seed。

表中 cost 是 **每回合折扣累计干预成本，再对该等级 50 回合求平均**。统一按 reporting σ=0.5 重算，γc=0.999，每 K=5 个实际执行控制步的成本取均值后累计。不是单步均值、不是 Arena collision cost，也不是 critic 的预测 Q。

单步成本 $c_t=1-\exp[-(\|a_{\mathrm{nom},xyz}-a_{\mathrm{safe},xyz}\|_2/0.5)^2]$，nominal action 先 clip。训练 σ 仍分别为 0.2/0.3/0.5；统一报告 σ 只是为了可比，不改训练或轨迹。

无 CBF 的行用 — 表示不适用（日志中的实际干预成本为 0）；不能把它解释成更安全。L0 所有行实际干预成本均为 0。

## 全程 H200（有训练的行训练也为 H200）

| 实验 / W&B | 训练 GPU | L0 SR | L0 cost | L1 SR | L1 cost | L2 SR | L2 cost | 总 SR | 评测 Job |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [原始 π0.5，无 CBF](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/716d879766a7723b) | — | 78% | — | 72% | — | 42% | — | 64.00% | 16427949 |
| [π0.5 + CBF](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/837727962fe1efff) | — | 78% | 0.000 | **80%** | 1.286 | **46%** | 4.124 | 68.00% | 16349020 |
| [A：λ=0 + CBF](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/771aec88668d3008) | H200 | **90%** | 0.000 | 68% | 1.005 | 42% | 1.306 | 66.67% | 16411951 |
| [B：自动 λ，σ=0.2](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/1749ab24a7362da8) | H200 | 60% | 0.000 | 58% | 1.352 | 24% | 2.988 | 47.33% | 16410399 |
| [B：自动 λ，σ=0.3](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/bd3b1659cfc9a5c6) | H200 | 76% | 0.000 | 66% | 0.777 | 40% | 1.271 | 60.67% | 16410400 |
| [B：自动 λ，σ=0.5](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/53c399353106e99a) | H200 | 60% | 0.000 | 52% | 0.516 | 32% | 1.851 | 48.00% | 16410401 |
| [C：固定 λ=0.1](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/9a7a9b623c5479ec) | H200 | 68% | 0.000 | 66% | 2.031 | **46%** | 2.803 | 60.00% | 16424947 |
| [C：固定 λ=1](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/e515ebfa3746b208) | H200 | 64% | 0.000 | 66% | 0.698 | 36% | 1.323 | 55.33% | 16427948 |
| [B：σ=0.3 + LayerNorm](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/a55360bfbf7be388) | H200 | 62% | 0.000 | 54% | 0.594 | **46%** | 1.540 | 54.00% | 16430603 |
| [B：σ=0.3，去掉推理 CBF](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/2560b3b36ceceee2) | H200 | 76% | — | 54% | — | 34% | — | 54.67% | 16471291 |
| [修复 B：σ=0.3，自动 λ + CBF](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/8c71b91532f3678b) | H200 | 78% | 0.000 | 76% | 0.779 | 42% | 2.977 | 65.33% | 16478421,16479942 |
| [修复 A：λ=0 + CBF](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/a36e22b251e0822d) | H200 | 84% | 0.000 | **80%** | 1.037 | 44% | 4.549 | **69.33%** | 16480209 |

## 首轮 / UCR 评测（训练 GPU 另列）

| 实验 / W&B | 训练 GPU | L0 SR | L0 cost | L1 SR | L1 cost | L2 SR | L2 cost | 总 SR | 评测 Job |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [原始 π0.5，无 CBF](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/598b26a41bba42df) | — | **84%** | — | 68% | — | 46% | — | **66.00%** | ucr-slurm:12547 |
| [A：λ=0 + CBF](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/fc6064d5b7c3bac8) | A100 | 64% | 0.000 | 72% | 0.914 | 44% | 4.396 | 60.00% | ucr-slurm:12546 |
| [B：自动 λ，σ=0.2](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/678014261bb7eec8) | RTX 6000 Ada | 78% | 0.000 | 72% | 2.011 | 32% | 2.855 | 60.67% | ucr-slurm:12680 |
| [B：自动 λ，σ=0.3](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/3e5c5d8d0c54f59c) | RTX 6000 Ada | 76% | 0.000 | **80%** | 1.604 | 38% | 3.794 | 64.67% | ucr-slurm:12681 |
| [B：自动 λ，σ=0.5](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/8f519a88284f619e) | RTX 6000 Ada | 70% | 0.000 | 70% | 2.588 | **52%** | 5.017 | 64.00% | ucr-slurm:12682 |
| [C：固定 λ=0.1](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/f249adac6f18000f) | RTX 6000 Ada | 58% | 0.000 | 74% | 0.965 | 40% | 3.212 | 57.33% | ucr-slurm:12683 |
| [C：固定 λ=1](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/083df808af64f358) | A100 | 54% | 0.000 | 34% | 2.449 | 14% | 2.608 | 34.00% | ucr-slurm:12544 |
| [C：固定 λ=10](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl/runs/4b853d4b65c2d6dd) | A100 | 58% | 0.000 | 78% | 0.855 | 32% | 2.562 | 56.00% | ucr-slurm:12545 |

UCR 的评测卡为 **RTX 6000 Ada 48GB**，并非 RTX A6000。原始 A、C(λ=1/10) 在 A100 训练，再于 UCR 评测。固定 λ=10 按用户决定不重跑 H200。除原始 π0.5 无 CBF、B 去掉推理 CBF 两行外，各行均在推理时挂 CBF。原版 A/C 训练成本 σ=0.5；修复 A 与修复 B 均为 σ=0.3。

修复版使用 critic-only LayerNorm 和 mean TD targets，actor 目标仍使用 reward-min/cost-max。修复 A/B 相互配对；与旧版的比较同时包含数值实现变化，不能全部归因为干预 cost。修复版只在正式150回合完整且执行审计通过后加入表格。

## 当前解读

1. H200 B(σ=0.3) 的 L1/L2 成本分别为 0.777/1.271；基准为 1.286/4.124，但相应成功率 66%/40% 低于 80%/46%。
2. λ=0 的 A 也明显降低了 L2 干预成本。因此，干预下降不能全部归因于 Lagrangian 约束，需与 A 比较。
3. 成本应和任务成功、安全成功、轨迹长度及干预频率共同解释；失败或停滞也可能减少干预，低成本本身不是改进证据。
4. 两批训练和评测都可能不同，不能把跨批差异归因于评测 GPU 一项。当前每个训练配置一个 seed，不是跨 seed 稳定性结论。

5. 同一个 B(σ=0.3) checkpoint 去掉推理 CBF 后，总 SR 从 60.67% 降至 54.67%，低于原始 π0.5 无 CBF 的 64%。配对结果为 9 次仅挂 CBF 成功、0 次仅去掉 CBF 成功；L0 的 50 个状态成功与步数完全一致。

## 文件与复算

- [总表 CSV（含 W&B、GPU、Job ID、来源）](comparison.csv)
- [每个任务 × 等级的完整指标（每格10回合）](per-task-metrics.csv)
- [逐等级完整指标：统一成本、训练原尺度成本、干预频率、安全成功率](per-level-metrics.csv)
- [修复版逐状态配对成功/安全成功计数](repair-paired-counts.csv)（仅纳入已完成的双方；单个训练 seed 的描述性比较，不代表跨训练 seed 的显著性）
- [原始记录 SHA256 与覆盖/配对检查](provenance.json)
- [LayerNorm 完成结果与数值稳定性分析](layernorm-final.md)
- [B 去掉推理 CBF：完整配对表与审计](../overnight-20261202/learned-no-cbf-comparison/README.md)
- [正在运行与早期不同协议实验](historical-and-pending.md)
- [实验日志总索引](../../experiments/logbook/INDEX.md)
- [数值修复与新 A/B 实验日志](https://github.com/mashiro222/VLA_Startup/blob/codex/critic-mean-target-debug/experiments/logbook/INDEX.md)
- 复算：`python3 reports/method-comparison-20261201/export.py`（只读小型 JSON，不启动 GPU）。


## Registered follow-ups on December2

[Four20k repaired H200 runs and one5k A100 replication](../repair-followups-20261202/README.md). These are pending/running experiments, excluded from completed-result averages until all required evaluation records pass validation.
