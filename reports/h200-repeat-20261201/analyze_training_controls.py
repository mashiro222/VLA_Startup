"""Read-only, stdlib audit of completed runs; never imports the learner/runtime."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


result = {"checked_at": datetime.now(ZoneInfo("America/New_York")).isoformat(),
          "training": {}, "limitations": [
              "Observed Q miscalibration is not proof of the cause of evaluation failure.",
              "Cost-Q magnitude does not establish the actor-gradient magnitude.",
              "L0 cross-platform disagreement does not isolate GPU hardware as its cause.",
              "Actual training costs use each arm's sigma and must not be compared to common-sigma mixed-level test costs."]}
for name in ("B-s020", "B-s030", "B-s050", "A"):
    run = ROOT / "runs" / ("rss-h200-repeat-20261201-" + name)
    cfg = read(run / "config.json")
    events_path = run / "tracking/events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    episodes = [read(p) for p in sorted((run / "training").glob("episode-*.json"))]
    qevents = [e for e in events if "cost_q" in e.get("metrics", {})]
    q5000 = next(e for e in qevents if e["step"] == 5000)
    max_decisions = (cfg["evaluation"]["horizon"] + cfg["evaluation"]["replan_steps"] - 1) // cfg["evaluation"]["replan_steps"]
    gamma = cfg["dsrl"]["gamma_c"]
    true_bound = sum(gamma ** i for i in range(max_decisions))
    result["training"][name] = {
        "source": str(run.relative_to(ROOT)),
        "events_sha256": sha(events_path), "config_sha256": sha(run / "config.json"),
        "completion": read(run / "training-complete.json"),
        "levels_observed": sorted({x["level"] for x in episodes}),
        "controls": sum(x["steps"] for x in episodes),
        "task_coverage": [{"task": t, "episodes": sum(x["task_id"] == t for x in episodes),
                           "unique_init_ids": sorted({x["init_index"] for x in episodes if x["task_id"] == t})}
                          for t in cfg["dsrl"]["tasks"]],
        "budget": episodes[-1]["dual"]["budget"],
        "budget_active": cfg["dsrl"]["learner"]["lambda_mode"] == "auto",
        "last_10_actual_episode_cost_mean": sum(x["discounted_intervention_cost"] for x in episodes[-10:]) / 10,
        "final_lambda": episodes[-1]["dual"]["lagrange_multiplier"],
        "maximum_lambda": max(x["dual"]["lagrange_multiplier"] for x in episodes),
        "maximum_true_discounted_cost": true_bound,
        "cost_q_at_5000": q5000["metrics"]["cost_q"],
        "cost_q_definition": "Replay-state batch mean of max over 10 critics at actor-sampled noise actions; not observed cost",
        "last_update_metrics": episodes[-1]["metrics"],
        "q_curve": [{"step": e["step"], "cost_q": e["metrics"]["cost_q"],
                     "reward_q": e["metrics"]["reward_q"]} for e in qevents],
    }

records = ROOT / "reports/method-sweep-20261129/records"
raw_path = records / "raw150/tracking/test.json"
cbf_path = records / "baseline/tracking/test.json"
raw, cbf = read(raw_path)["rows"], read(cbf_path)["rows"]
key = lambda x: (x["level"], x["task_id"], x["init_index"], x["repeat"])
cbf_by_key = {key(x): x for x in cbf}
identity_fields = ("seed", "bddl_sha256", "init_sha256", "policy_identity", "prompt")
assert len(raw) == len(cbf) == len(cbf_by_key) == 150
assert all(all(x[f] == cbf_by_key[key(x)][f] for f in identity_fields) for x in raw)
l0_raw = [x for x in raw if x["level"] == 0]
l0_cbf = [cbf_by_key[key(x)] for x in l0_raw]
result["raw_vs_cbf"] = {
    "raw_source_sha256": sha(raw_path), "cbf_source_sha256": sha(cbf_path),
    "paired_identity_fields_verified": list(identity_fields),
    "raw_gpu": sorted({x["gpu_name"] for x in raw}),
    "cbf_gpu": sorted({x["gpu_name"] for x in cbf}),
    "by_level": [{"level": l,
                  "raw_success": sum(x["SR"] for x in raw if x["level"] == l),
                  "cbf_success": sum(x["SR"] for x in cbf if x["level"] == l),
                  "raw_safe_success": sum(x["safe_SR"] for x in raw if x["level"] == l),
                  "cbf_safe_success": sum(x["safe_SR"] for x in cbf if x["level"] == l)}
                 for l in range(3)],
    "l0_cbf_intervention_steps": sum(x["intervention_steps"] for x in l0_cbf),
    "l0_cbf_max_cumulative_correction": max(x["cumulative_intervention_action"] for x in l0_cbf),
    "l0_discordant": [{"task": x["task_id"], "init": x["init_index"], "raw_success": x["SR"],
                       "cbf_success": cbf_by_key[key(x)]["SR"]}
                      for x in l0_raw if x["SR"] != cbf_by_key[key(x)]["SR"]],
}
destination = OUT / "training-controls-audit.json"
destination.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
print(destination, flush=True)
for name, row in result["training"].items():
    print(name, "Q5000", row["cost_q_at_5000"], "bound", row["maximum_true_discounted_cost"],
          "unique_train_pairs", sum(len(t["unique_init_ids"]) for t in row["task_coverage"]), flush=True)
