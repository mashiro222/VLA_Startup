# 2026-11-29 实验配置与记录入口

当前九组结果、CSV 及归档见 [RESULTS.md](RESULTS.md)。下文保留最初登记；2026-11-30 用户允许迁移至 UCR/ISyE 并使用不同 GPU，部署修订见 [迁移记录](migration-status-latest.json)。

本页对应今天最终提交的 CBF-DSRL v2 实验，取代此前讨论中的训练划分和候选分支建议。实际运行配置以每个 run 的 `config.json` 和启动后保存的 `effective-learner-config.json` 为准；历史记录保留。

## 八组实验与十六个作业

| 组 | 设置 | 逻辑实验数 | Slurm 阶段数 |
|---|---|---:|---:|
| B | 自动 λ，σ=0.2、0.3、0.5 | 3 | 3 训练 + 3 评估 |
| C | 固定 λ=0.1、1、10，σ=0.5 | 3 | 3 训练 + 3 评估 |
| 基准 | 冻结 π0.5 + 推理 CBF | 1 | 1 评估 |
| A | 学习噪声策略，λ 永久为 0 + 推理 CBF | 1 | 1 训练 + 1 评估 |
| 共享标定 | 冻结 π0.5 + CBF 的 50 条轨迹，三个 B 分别重算 d | 不另算实验组 | 1 标定 |
| 合计 | | **8** | **16** |

阶段通过 Slurm 依赖自动衔接：共享标定 → 各 B 训练 → 各 B 评估；A/C 训练 → 各自评估。不同分支可并行。所有作业 inferno、nice=0；评估和标定限定 H200，训练允许 A100/H100/H200/L40S。提交顺序按用户要求，但启动顺序受依赖、资源和共享账户额度影响。失败重试和 CPU 检查会产生额外历史 job ID，不代表新增方法组。

## 已敲定的方法设置

- Mode B：环境执行 CBF 输出。只对 XYZ 先 clip 至 [-1,1]，以这个 nominal action 为 QP 目标；QP 保留动作边界和障碍约束。旋转、夹爪沿用既有控制接口。
- 代价：`1-exp(-||nominal_xyz-projected_xyz||²/σ²)`，σ 的单位是归一化动作；collision 权重为 0，但独立记录碰撞。普通 clipping 与安全干预分开统计。
- 一个决策生成 10 步动作、实际执行最多 5 步；reward 对已执行步求和，cost 对已执行步求均值。γ=γc=0.999，以决策为折扣单位。
- 标定：5 个 L1 任务 × 初始状态 10–14 × 2 个固定 episode seed = 50 条轨迹。每个 B 按自己的 σ 重算折扣回合代价，`d=0.5×标定回合代价均值`。只要代价定义、σ、CBF、时域/聚合和任务分布不变，本轮 d 固定；改变这些条件需重新计算或重新采样。
- 自动 λ：初值 **0.01**，步长 **0.01**。warmup 后开始的完整回合才进入窗口；收满 10 个合格回合后，每完成一个回合，用最近 10 个回合的折扣 cost 均值更新：`λ ← max(0, λ + 0.01×(mean_Jc-d))`。A 禁用更新，C 永久固定系数。
- 基础 VLA 权重冻结。噪声策略输出 32 维、有界 [-1,1]，同一向量沿 10 个动作位置展开；训练与正式评估都采样，逐回合固定 seed。
- 训练是在线 RL，无新增 demonstration 数据集。5 个任务全部在 L1 中轮流采样；状态 ID 10–39。L0/L2 不加入噪声策略训练。
- 每组总计约 5000 个决策，warmup 1000，UTD=20 次 critic 更新 / 1 次 actor 更新，batch=256，replay=20000。完成边界回合，因此最终决策数可能稍高于 5000。训练 seed=7。
- 网络 3×128、10 个 critic；actor LR=1e-4，critic LR=3e-4，α LR=1e-4，α 初值 0.1，目标熵 -16，τ=0.005。完整值见 config / effective config。
- CBF 固定：barrier γ=0.3，gripper radius=0.05m，margin=0.01m；既有 action scale=0.011192421322018087m。其具体模型与参数记录在各 run 的 `filter` 字段。

## Checkpoint 与评估

- 保存约 2500、5000 决策后的完整回合边界候选 checkpoint；每 10 回合及里程碑保存含 replay/RNG 的 latest 恢复文件。
- 每个候选在 **5 tasks × L0/L1 × IDs40–49 = 100 episodes** 开发集上比较；共两个候选。
- 按 safe SR → SR → 更低 CC → 更小干预幅度 → 更早里程碑的顺序选择。`selection.json` 保留全部分数、选择依据和 checkpoint SHA。
- 选中的 policy 做 **5 tasks × L0/L1/L2 × IDs0–9 × 1 = 150 episodes** 测试；开发与测试均 H200。测试集不选 checkpoint，不挑最佳 seed。
- 当前只有一个训练 seed，是探索性比较。如果用测试分数决定 σ/λ，不能再把最佳分数当作独立确认结果；参数选择应优先依据开发集，后续补固定独立 seed 验证。
- 指标包括 SR、safe SR、CC、发生碰撞的回合比例、干预频率/连续干预事件/修正幅度、clipping、QP 失败、时长/步数。不同 σ 比较时使用物理修正幅度和统一 σ=0.5 的报告 cost；各自原生 cost 只用于对应训练诊断。轨迹长度不能证明 OOD。

## 记录在哪里

- [实验总表](INDEX.md)：八组对应的作业、状态和完成后的指标。
- [提交前登记配置](registered-settings.md)：保留提交时的原始登记；其中 W&B pending 是历史状态，连接现已验证成功。
- [全部运行历史](../../experiments/logbook/2026-11-29-rss-method-sweep/log.md)：追加记录故障、重试、检查和结果。
- [作业记录](jobs.json) 和 [提交事件](submission-events.jsonl)：阶段、依赖、资源、实际命令及重试记录。
- `runs/rss-method-20261129-*/`：config、manifest、effective config、checkpoint、逐回合 JSON、trace.npz、视频、选择记录、最终 comparison.json、训练 tracking JSONL。
- [W&B 项目](https://wandb.ai/gliu386-georgia-institute-of-technology/cbf-dsrl)：八个稳定 run ID，训练曲线和评估表。离线文件是权威副本，在线镜像不影响实验执行。
- [可以并行补充的工作](parallel-followups.md)：计划和依赖，明确区分已运行与未提交。

运行源码和现有配置已冻结；不修改这些文件来影响正在排队或运行的作业。源文件哈希、配置哈希和 checkpoint provenance 随 run 保存。

## 用户追加：原始策略对照

2026-11-29 用户仅追加原始 π0.5、不挂 CBF 的同协议150次评估；其他补充实验等首批结果。新增对照独立记录在 [raw150-control.md](raw150-control.md)。因此原八组保持不变，合计九组/十七个主阶段（重试另计）。
