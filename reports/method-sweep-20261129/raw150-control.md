# 原始 π0.5-Arena，不挂 CBF：同协议150次评估

用户于2026-11-29授权补交；其他补充实验暂缓。

- 原始官方冻结 checkpoint，原生 Gaussian 噪声，无 learned noise actor。
- Static Obstacles：5 tasks × L0/L1/L2 × IDs0–9 × 1 =150，与本轮其他组逐回合 seed 和环境设置相同。
- 执行原始模型动作，控制器仍执行正常的动作边界处理；shadow QP 只统计、不修改执行动作。实际 intervention cost 为0，不能把它解释成更安全。
- H200 ×1、6 CPU、64GiB、inferno、nice0、90分钟上限；计费账户 gts-jli741-paid，满时限估算$2.12。
- 不训练、不标定、不选择 checkpoint。
- 独立脚本 scripts/rss_raw150_eval.py 复用冻结评估循环及指标，未修改主实验源码。
- 本轮合计9个逻辑实验、17个主阶段；失败重试与验证步骤另记。

[实验日志](../../experiments/logbook/2026-11-29-pi05-raw150/log.md)；[运行目录](../../runs/rss-method-20261129-raw150)。提交回执将在 raw150-job.json 保存。

## 截止日期核实

RSS2027 官方 CFP：https://roboticsconference.org/information/cfp/ 。2026-12-04 23:59 AoE，即2026-12-05 06:59 America/New_York / 19:59 Asia/Shanghai。Stage1允许实验为初步结果；这不等于保证录用。

## 提交与验证

- GPU 作业：**16352340**，已提交；实际状态以 Slurm 为准。
- 4 项针对性检查通过，覆盖 raw 动作执行与逐回合配对；所有九组源码/配置哈希一致。
- [完整提交回执](raw150-job.json)；[测试回执](raw150-tests-passed.json)。
- 尚无这组的评估分数，W&B 会使用单独 run 记录。

19:07 EST 调度核对：PENDING / Priority；实际 QOS=inferno、Nice=0、Priority=250002、Partition=gpu-h200。此前提交的任务因等待时间更长，实际调度分数可略高；未施加 nice 惩罚。
