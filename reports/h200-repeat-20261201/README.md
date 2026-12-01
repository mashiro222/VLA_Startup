# 五组方法：全 H200 重跑

更新：2026-12-01 10:34 EST。**四组训练及正式150回合测试完成；固定λ=0.1失败后已按原配置补跑。**

[正式结果与解释](RESULTS.md) · [CSV](comparison.csv) · [逐回合核验](results-verification.json)

| 作业 | 内容 | 当前状态 | 用时 |
|---|---|---|---|
| 16412009 | B共享标定50回合 | 已完成 | 37分25秒 |
| 16410399 | B自动λ，σ=0.2 | 已完成；SR47.33%，safe SR46.67% | 2时43分38秒 |
| 16410400 | B自动λ，σ=0.3 | 已完成；SR60.67%，safe SR53.33% | 2时37分56秒 |
| 16410401 | B自动λ，σ=0.5 | 已完成；SR48.00%，safe SR44.67% | 2时11分51秒 |
| 16411950 → 16424947 | C固定λ=0.1，σ=0.5 | 首次warmup进程SIGABRT；原配置补跑排队Priority | 首次39分30秒 |
| 16411951 | A λ=0+CBF，σ=0.5 | 已完成；SR66.67%，safe SR58.00% | 2时52分21秒 |

四组完成结果已核对600条test记录、800条dev记录，以及W&B摘要；测试初始状态、episode seed和任务资产与baseline一致。均选择5000决策checkpoint。

固定λ=0.1的worker退出码-6（SIGABRT），Slurm映射为250；最后进度50决策，尚在warmup，无checkpoint。现有日志不足以确定底层原因，未发现OOM证据。失败记录保留在该run的`attempts/16411950/`；补跑只打开Python崩溃堆栈，科学配置不变。[补跑回执](retry-C-l010-20261201.json)。

全部 H200 / inferno / nice 0，单卡、6 CPU、64 GiB。训练、开发集选择和最终评估均检查实际 H200 型号。三组 B 在共享标定成功后各自运行；A 和固定 λ=0.1 无需标定 d，没有前置依赖。

十二月额度已刷新；具体账户余额不导出 GitHub。用户随后明确指定 paid：五个排队作业已原地切换账户，保留作业号；运行中的免费标定 16410398 无法改账，已停止并归档日志，由 paid 标定 16412009 接替。先修改 B 的依赖，再停止旧标定，避免依赖失效取消 B。现有 UCR 实验继续保留。

计费以 Slurm 实际 Account 和提交命令的 `--account=gts-jli741-paid` 为准，该参数覆盖冻结 sbatch 模板的初始账户行。为保持已注册 manifest 的启动脚本哈希不变，未修改冻结模板；后续提交器默认指定 paid。

当前估算 $1.41324 / GPU 小时。新标定 1 小时 + 五组各 4 小时，申请上限合计约 **$29.68**，实际按运行时间结算；不含此前已停止的免费标定用量。

## 实验协议

- 原 B/A/C 对应科学配置保持一致，仅修改 run/group 身份、标定来源与训练硬件声明；逐项核对了源码和任务资产哈希。每组从头训练，没有复制旧 checkpoint 或评估结果。
- B 的新标定：五个 L1 任务 × 初始状态 10–14 × repeats 0/1 = 50 回合。三个 sigma 共用轨迹，各自重算折扣 cost，d 取均值的一半。控制器动作尺度和 CBF 设置不变。
- B 自动 λ 初值 0.01；固定对照 λ=0.1；A 关闭 dual update 且 λ恒为0。所有分支保留推理时 CBF，A/C不使用d预算。
- 五个 L1 任务，训练状态10–39，seed7；5000 decisions，warmup1000，UTD20，batch256，replay20000。无L2训练。
- 保存2500/5000决策后episode边界checkpoint；每个开发集100回合（五任务 × L0/L1 × 状态40–49），按预定safe_SR/SR/碰撞/修正量/较早milestone规则选择。
- 正式评估150回合：五任务 × L0/L1/L2 × 状态0–9 × 一次固定repeat。共同报告sigma0.5的干预指标。
- 平台敏感性比较使用一个训练seed；若结果不同，不能只凭这一轮将差异全部归因于GPU。

## 记录位置

- [作业与命令](jobs.json)、[最新状态快照](status.json)、[注册及配置](registration.json)、[小文件档案](records/)、[paid切换回执](paid-transition.json)。
- [完整实验日志](../../experiments/logbook/2026-11-30-h200-b-repeat/log.md)、[原九组结果](../method-sweep-20261129/RESULTS.md)。
- 完整轨迹、checkpoint与JSONL留在PACE `runs/rss-h200-repeat-20261201-*`；旧标定启动记录在calibration的`attempts/16410398/`。
- W&B项目`cbf-dsrl`，group `rss-h200-repeat-20261201`，启动后镜像训练曲线和评估表；本地ID已注册不代表已有训练结果。

| Variant | W&B run ID |
|---|---|
| calibration | b9999cd7b155ec3a |
| B-s020 | 1749ab24a7362da8 |
| B-s030 | bd3b1659cfc9a5c6 |
| B-s050 | 53c399353106e99a |
| C-l010 | 9a7a9b623c5479ec |
| A | 771aec88668d3008 |

UCR最新状态见[2026-12-01检查及补跑记录](../migration-ucr-20261130/status-20261201.md)：原剩余四job未产生结果，补跑12680–12683排队。
