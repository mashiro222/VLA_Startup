"""Verify the retrieved UCR final records against the registered protocol and W&B."""
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
SNAP = Path("reports/migration-ucr-20261130/snapshots/20261130-2215")
REPORT = ROOT / "reports/method-sweep-20261129"

def read(p):
    return json.loads(p.read_text())

def main():
    baseline = read(REPORT / "records/baseline/tracking/test.json")
    identity = lambda r: tuple(r[k] for k in ("level", "task_id", "init_index", "repeat"))
    expected = {(l, t, i, 0) for l in range(3) for t in range(5) for i in range(10)}
    paired = {identity(r): r for r in baseline["rows"]}
    receipt = {"checked_at": datetime.now(ZoneInfo("America/New_York")).isoformat(), "variants": {}}
    imports = {}
    for v in ("A", "C-l100", "C-l1000", "raw150"):
        folder = ROOT / SNAP / v
        original = ROOT / "runs" / ("rss-method-20261129-" + v)
        data = read(folder / "tracking/test.json")
        rows, summary = data["rows"], data["summary"]
        assert len(rows) == 150 and {identity(r) for r in rows} == expected, v
        assert summary["complete"] is True and summary["episodes"] == 150, v
        assert read(folder / "config.json") == read(original / "config.json"), v
        assert read(folder / "catalog.json") == read(original / "catalog.json"), v
        assert len(list(csv.DictReader((folder / "tracking/test.csv").open()))) == 150, v
        for r in rows:
            for k in ("bddl_sha256", "init_sha256", "seed"):
                assert r[k] == paired[identity(r)][k], (v, identity(r), k)
        cloud = read(REPORT / "cloud-snapshots/20261130-2200" / (v + ".json"))
        assert cloud["state"] == "finished", v
        for k in ("SR", "safe_SR", "CC", "intervention_frequency", "common_discounted_intervention_cost", "steps", "timeout_rate"):
            recount = sum(float(r[k] if k != "timeout_rate" else r["termination"] == "horizon_timeout") for r in rows) / 150
            assert math.isclose(recount, summary[k], abs_tol=1e-10), (v, k, recount, summary[k])
            assert math.isclose(summary[k], cloud["summaryMetrics"]["test/"+k], abs_tol=1e-10), (v,k)
        for level in range(3):
            group = [r for r in rows if r["level"] == level]
            assert len(group) == 50
            assert math.isclose(sum(r["SR"] for r in group)/50, summary["by_level"][str(level)]["SR"])
        selected = None
        if v != "raw150":
            selection = read(folder / "selection.json")
            selected = selection["selected"]["milestone"]
            assert selected in (2500, 5000)
            assert selected == cloud["summaryMetrics"]["selected_milestone"]
            for milestone in (2500, 5000):
                dev = read(folder / f"tracking/dev-{milestone:05d}.json")
                assert len(dev["rows"]) == 100
                assert {identity(r) for r in dev["rows"]} == {(l,t,i,0) for l in range(2) for t in range(5) for i in range(40,50)}
        receipt["variants"][v] = {"passed": True, "episodes": 150, "grid": "5 tasks x 3 levels x IDs 0-9, repeat 0", "paired_seed_and_assets_match_baseline": True, "config_and_catalog_match_registered": True, "rows_recount_match_summary_and_wandb": True, "selected_milestone": selected, "gpu_names": sorted({r["gpu_name"] for r in rows}), "sha256": {str(f.relative_to(folder)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(folder.rglob("*")) if f.is_file()}}
        imports[v] = {"path": str(SNAP / v), "verification": "reports/migration-ucr-20261130/completed-results-verification.json", "remote_root": "/data1/guoruil/rss-cbf-dsrl-20261130/runs/rss-method-20261129-"+v}
    (ROOT / "reports/migration-ucr-20261130/completed-results-verification.json").write_text(json.dumps(receipt, indent=2)+"\n")
    (REPORT / "imported-sources.json").write_text(json.dumps(imports, indent=2)+"\n")
    print(json.dumps({v: {k:d[k] for k in ("passed","episodes","selected_milestone","gpu_names")} for v,d in receipt["variants"].items()}, indent=2))

if __name__ == "__main__":
    main()
