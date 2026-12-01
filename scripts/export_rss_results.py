#!/usr/bin/env python3
"""Export small RSS experiment records for Git; never modify running experiments."""
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/method-sweep-20261129"
VARIANTS = ["B-s020", "B-s030", "B-s050", "C-l010", "C-l100", "C-l1000", "baseline", "A", "raw150"]


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def main():
    now = datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds")
    migration = read(REPORT / "migration-status-latest.json")
    imported = read(REPORT / "imported-sources.json")
    records = []
    rows = []
    for variant in VARIANTS:
        run = ROOT / "runs" / f"rss-method-20261129-{variant}"
        if variant in imported:
            source_info = imported[variant]
            verification = read(ROOT / source_info["verification"])
            if verification.get("variants", {}).get(variant, {}).get("passed") is not True:
                raise ValueError(f"Remote results have not passed verification: {variant}")
            run = ROOT / source_info["path"]
        destination = REPORT / "records" / variant
        files = sorted(run.glob("*.json")) + sorted((run / "checkpoints").glob("*.json"))
        for name in ("config.json", "metadata.json", "summary.json", "test.json", "test.csv", "wandb-status.json"):
            source = run / "tracking" / name
            if source.exists():
                files.append(source)
        calibration = run / "budget_calibration/summary.json"
        if calibration.exists():
            files.append(calibration)
        for source in files:
            data = source.read_bytes()
            target = destination / source.relative_to(run)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            records.append({"source": str(source), "archive": str(target.relative_to(ROOT)),
                            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})

        result = read(run / "comparison.json").get("test", {})
        # raw control and future imported runs can use the standard tracking summary.
        tracked = read(run / "tracking/test.json")
        if not result and tracked.get("summary", {}).get("complete"):
            result = tracked["summary"]
        completed = bool(result.get("complete")) and result.get("episodes") == 150
        trained = read(run / "training-complete.json")
        progress = read(run / "training-progress.json")
        status = "test complete" if completed else ("trained; evaluation pending" if trained else "no completed test")
        site = "PACE / H200" if completed and variant == "baseline" else ("ISyE / A100 or RTX A6000" if variant in ("B-s020", "B-s030", "B-s050", "C-l010") else "UCR / RTX 6000 Ada")
        if not completed and variant in migration.get("ucr", {}).get("variants", []):
            site = "UCR / RTX 6000 Ada"
        if not completed and migration:
            status += "; remote workflow submitted, see dated migration snapshot"
        wandb = read(run / "tracking/wandb-status.json").get("url", "")
        selected = read(run / "selection.json")
        gpu_names = sorted({row.get("gpu_name", "unknown") for row in tracked.get("rows", [])})
        if completed and gpu_names:
            site = ("PACE" if variant == "baseline" else "UCR") + " / " + ", ".join(gpu_names)
        rows.append({"variant": variant, "status": status, "execution_site": site,
                     "training_decisions": trained.get("decisions", progress.get("decisions", "")),
                     "selected_milestone": selected.get("selected", {}).get("milestone", ""),
                     "test_episodes": result.get("episodes", "") if completed else "",
                     "SR_pct": 100 * result["SR"] if completed else "",
                     "Safe_SR_pct": 100 * result["safe_SR"] if completed else "",
                     **{f"L{level}_SR_pct": 100 * result["by_level"][str(level)]["SR"] if completed else "" for level in range(3)},
                     "CC": result.get("CC", "") if completed else "",
                     "CBF_intervention_steps_pct": 100 * result["intervention_frequency"] if completed else "",
                     "common_cost_sigma050": result.get("common_discounted_intervention_cost", "") if completed else "",
                     "wandb_url": wandb, "records": f"records/{variant}/", "exported_at": now})
    REPORT.mkdir(parents=True, exist_ok=True)
    with (REPORT / "comparison-all-nine.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (REPORT / "archive-manifest.json").write_text(json.dumps({"exported_at": now, "files": records}, indent=2) + "\n")
    lines = ["# RSS 九组实验结果入口", "", f"本地记录导出时间：{now}。", "",
             "这是已落盘记录的汇总，不是实时队列页面。尚未完成的结果留空；调度状态以带时间戳的 [迁移记录](migration-status-latest.json) 为准。",
             "", "| 实验 | 已记录训练决策 | 正式评估次数 | SR | Safe SR | 本轮评估/续跑位置 |", "|---|---:|---:|---:|---:|---|"]
    for row in rows:
        rate = lambda key: f"{row[key]:.2f}%" if row[key] != "" else "—"
        lines.append(f"| [{row['variant']}]({row['records']}) | {row['training_decisions'] or '—'} | {row['test_episodes'] or '—'} | {rate('SR_pct')} | {rate('Safe_SR_pct')} | {row['execution_site']} |")
    lines += ["", "## 查看结果", "",
              "- [五组方法的全 H200 重跑](../h200-repeat-20261201/README.md)：四组已完成，B SR47.33/60.67/48.00%、A66.67%；固定λ=0.1故障补跑。独立记录，不覆盖原九组。",
              "- [2026-11-30 完成结果及分析](results-20261130.md)：UCR 四项已完成；其余三项自动 λ 与固定 λ=0.1 也已迁往 UCR，见带时间戳的迁移记录。",
              "- [九组汇总 CSV](comparison-all-nine.csv)：后续比较的统一入口，包含 W&B 链接。",
              "- baseline + CBF：[按难度](result-tables/rss-method-20261129-baseline/summary.csv)、[按任务](result-tables/rss-method-20261129-baseline/tasks.csv)、[150 回合明细](records/baseline/tracking/test.csv)。",
              "- [实验日志](../../experiments/logbook/INDEX.md)记录此前 π0.5、StellaVLA、pilot 和本轮 sweep；历史协议不同的结果不混成同一排名。",
              "- [方法及协议](README.md)、[原始提交登记](registered-settings.md)、[硬件迁移及作业记录](migration-status-latest.json)。",
              "", "## 保存方式", "",
              "服务器 runs 目录保留完整 JSON/JSONL、CSV、轨迹、checkpoint 和恢复文件；records 保存适合 Git 的配置、运行版本、checkpoint 回执和已完成评估明细。",
              "GitHub 保存小文件与路径/校验信息，不上传模型权重、视频、环境缓存或凭据。W&B 继续镜像训练曲线和评估表。",
              "UCR/ISyE 新结果先写到对应服务器；取回并核验后再刷新本入口和推送 GitHub。三处并非实时自动同步，GitHub 以可见提交为准。",
              "", "[导出清单及 SHA256](archive-manifest.json)可检查存档是否与来源一致。刷新命令：`python scripts/export_rss_results.py`。",
              "", "硬件修订：2026-11-30 起用户允许跨 GPU 运行。共享标定及完成的 baseline 使用 H200；后续按上表部署，并在结果中记录实际 GPU。旧登记中的统一 H200 是原始计划。",
              "无 CBF 对照的实际 intervention 为零，不能据此认为它比有过滤器的方法更安全。"]
    (REPORT / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"exported_records": len(records), "variants": len(rows), "bytes": sum(x['bytes'] for x in records)}))


if __name__ == "__main__":
    main()
