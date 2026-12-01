# RSS 九组实验结果入口

本地记录导出时间：2026-11-30T22:22:45-05:00。

这是已落盘记录的汇总，不是实时队列页面。尚未完成的结果留空；调度状态以带时间戳的 [迁移记录](migration-status-latest.json) 为准。

| 实验 | 已记录训练决策 | 正式评估次数 | SR | Safe SR | 本轮评估/续跑位置 |
|---|---:|---:|---:|---:|---|
| [B-s020](records/B-s020/) | — | — | — | — | UCR / RTX 6000 Ada |
| [B-s030](records/B-s030/) | — | — | — | — | UCR / RTX 6000 Ada |
| [B-s050](records/B-s050/) | — | — | — | — | UCR / RTX 6000 Ada |
| [C-l010](records/C-l010/) | — | — | — | — | UCR / RTX 6000 Ada |
| [C-l100](records/C-l100/) | 5012 | 150 | 34.00% | 32.00% | UCR / NVIDIA RTX 6000 Ada Generation |
| [C-l1000](records/C-l1000/) | 5001 | 150 | 56.00% | 53.33% | UCR / NVIDIA RTX 6000 Ada Generation |
| [baseline](records/baseline/) | — | 150 | 68.00% | 65.33% | PACE / NVIDIA H200 |
| [A](records/A/) | 5006 | 150 | 60.00% | 54.67% | UCR / NVIDIA RTX 6000 Ada Generation |
| [raw150](records/raw150/) | — | 150 | 66.00% | 50.00% | UCR / NVIDIA RTX 6000 Ada Generation |

## 查看结果

- [五组方法的全 H200 重跑](../h200-repeat-20261201/README.md)：四组已完成，B SR47.33/60.67/48.00%、A66.67%；固定λ=0.1故障补跑。独立记录，不覆盖原九组。
- [2026-11-30 完成结果及分析](results-20261130.md)：UCR 四项已完成；其余三项自动 λ 与固定 λ=0.1 也已迁往 UCR，见带时间戳的迁移记录。
- [九组汇总 CSV](comparison-all-nine.csv)：后续比较的统一入口，包含 W&B 链接。
- baseline + CBF：[按难度](result-tables/rss-method-20261129-baseline/summary.csv)、[按任务](result-tables/rss-method-20261129-baseline/tasks.csv)、[150 回合明细](records/baseline/tracking/test.csv)。
- [实验日志](../../experiments/logbook/INDEX.md)记录此前 π0.5、StellaVLA、pilot 和本轮 sweep；历史协议不同的结果不混成同一排名。
- [方法及协议](README.md)、[原始提交登记](registered-settings.md)、[硬件迁移及作业记录](migration-status-latest.json)。

## 保存方式

服务器 runs 目录保留完整 JSON/JSONL、CSV、轨迹、checkpoint 和恢复文件；records 保存适合 Git 的配置、运行版本、checkpoint 回执和已完成评估明细。
GitHub 保存小文件与路径/校验信息，不上传模型权重、视频、环境缓存或凭据。W&B 继续镜像训练曲线和评估表。
UCR/ISyE 新结果先写到对应服务器；取回并核验后再刷新本入口和推送 GitHub。三处并非实时自动同步，GitHub 以可见提交为准。

[导出清单及 SHA256](archive-manifest.json)可检查存档是否与来源一致。刷新命令：`python scripts/export_rss_results.py`。

硬件修订：2026-11-30 起用户允许跨 GPU 运行。共享标定及完成的 baseline 使用 H200；后续按上表部署，并在结果中记录实际 GPU。旧登记中的统一 H200 是原始计划。
无 CBF 对照的实际 intervention 为零，不能据此认为它比有过滤器的方法更安全。
