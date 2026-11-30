"""Strict read-only preflight for the released StellaVLA Arena evaluation assets.

Run after prepare_stellavla_assets.py on a Slurm CPU allocation. This checks the
selected demo-0 requests, not alternative demonstrations or model computation.
It never invokes the released server's language fallback or changes its payload.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import sys
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = Path("reports/stellavla-full-20261123")
STELLA_REV = "46d0cf698cacacc02edcf5301a7f30547e9b8cdb"
QWEN_REV = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
SUITES = ("safety_static_obstacles", "safety_dynamic_obstacles")
TEXT_FIELDS = ("demo_instruction", "demo_initial_state", "demo_final_state",
               "demo_task_plan", "demo_subtask_summary")


class PreflightError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise PreflightError(message)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_selection(proposal):
    """Return exactly the 30 released suite/level/task requests, without IO."""
    require(isinstance(proposal, dict), "Proposal must be an object")
    tasks = proposal.get("tasks")
    require(isinstance(tasks, list) and len(tasks) == 30, "Proposal must select exactly 30 cells")
    expected = {(s, level, task) for s in SUITES for level in range(3) for task in range(5)}
    selected = {}
    for task in tasks:
        require(isinstance(task, dict), "Each proposal task must be an object")
        suite, level, task_id = (task.get(k) for k in ("suite", "level", "task_id"))
        require(isinstance(suite, str) and type(level) is int and type(task_id) is int,
                "Cell suite/level/task_id have invalid types")
        identity = suite, level, task_id
        require(identity in expected, f"Unexpected selected cell: {identity}")
        require(identity not in selected, f"Duplicate selected cell: {identity}")
        selected[identity] = task
    require(set(selected) == expected, "Proposal does not cover the full selected cell grid")
    require(proposal.get("initial_state_indices") == list(range(50)), "Expected initial state indices 0..49")
    require(proposal.get("expected_episodes") == 1500, "Expected 1500 episodes")
    return [(f"{s}|L{level}|t{task}", selected[(s, level, task)])
            for s, level, task in sorted(selected)]


def validate_payload_shape(demo):
    """Reject absent/defaulted or malformed fields before opening any images."""
    require(isinstance(demo, dict), "Selected demo 0 must be an object")
    require(isinstance(demo.get("demo_unit"), str) and bool(demo["demo_unit"].strip()),
            "demo_unit must be an explicit nonempty string")
    require(type(demo.get("demo_ep_idx")) is int and demo["demo_ep_idx"] >= 0,
            "demo_ep_idx must be an explicit nonnegative integer")
    frames = demo.get("frames")
    require(isinstance(frames, list) and bool(frames), "Selected demo 0 must contain frames")
    require(all(isinstance(p, str) and p.strip() for p in frames), "Frame paths must be nonempty strings")
    for field in TEXT_FIELDS:
        require(isinstance(demo.get(field), str) and bool(demo[field].strip()),
                f"{field} must be present and a nonempty string")
    states = demo.get("demo_frame_states")
    require(isinstance(states, list) and len(states) == len(frames),
            "demo_frame_states must be present and align one-to-one with frames")
    require(all(isinstance(s, str) and bool(s.strip()) for s in states),
            "Every demo_frame_states item must be a nonempty string")
    return demo["demo_unit"], demo["demo_ep_idx"]


def contained_path(root, relative):
    require(isinstance(relative, str), "Asset path must be a string")
    require(not Path(relative).is_absolute(), f"Asset path must be relative: {relative}")
    result = (root / relative).resolve()
    require(result.is_relative_to(root.resolve()), f"Asset escapes its root: {relative}")
    require(result.is_file(), f"Missing asset: {result}")
    return result


def inspect_image(path):
    from PIL import Image
    # verify() checks the encoded file; load() forces complete pixel decoding.
    with Image.open(path) as encoded:
        encoded.verify()
    with Image.open(path) as encoded:
        rgb = encoded.convert("RGB")
        rgb.load()
        require(rgb.width > 0 and rgb.height > 0, f"Empty image: {path}")
        return {"size": list(rgb.size), "mode": "RGB", "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest()}


def audit_demo_cells(pack_manifest, selected, pack_root, check_asset, image_reader=inspect_image):
    """Audit exact selected keys and detect aliases unsafe for the official cache."""
    require(isinstance(pack_manifest, dict), "Demo manifest must be an object")
    cells = pack_manifest.get("cells")
    require(isinstance(cells, dict), "Demo manifest cells must be an object")
    records, errors, cache = [], [], {}
    for key, task in selected:
        record = {"cell_key": key, "selected_demo_index": 0}
        try:
            require(key in cells, f"Exact cell key absent: {key}; language fallback is forbidden")
            cell = cells[key]
            require(isinstance(cell, dict), "Cell must be an object")
            for field in ("suite", "level", "task_id"):
                if field in cell:
                    require(cell[field] == task[field], f"Cell metadata {field} contradicts its exact key")
            require("demos" in cell and isinstance(cell["demos"], list),
                    "Cell must explicitly declare demos as a list; missing/null is not genuine absence")
            demos = cell["demos"]
            record["available_demo_count"] = len(demos)
            if not demos:
                record.update(status="declared_no_demo", explanation="Exact cell explicitly contains demos=[]")
            else:
                demo = demos[0]
                cache_key = validate_payload_shape(demo)
                frames = []
                for relative in demo["frames"]:
                    path = contained_path(pack_root, relative)
                    check_asset(path, True)
                    frames.append({"path": relative, **image_reader(path)})
                payload = {field: demo[field] for field in TEXT_FIELDS}
                payload["demo_frame_states"] = demo["demo_frame_states"]
                # Cache equivalence uses decoded pixels, ordered dimensions, and
                # all six text fields. Different PNG encodings are harmless.
                payload["demo_frames"] = [{k: f[k] for k in ("size", "mode", "rgb_sha256")} for f in frames]
                payload_hash = canonical_hash(payload)
                previous = cache.get(cache_key)
                require(previous is None or previous[1] == payload_hash,
                        f"Conflicting official cache key {cache_key}: {previous[0] if previous else ''} versus {key}")
                cache[cache_key] = (key, payload_hash)
                record.update(status="demo_verified", cache_key=list(cache_key),
                              payload_sha256=payload_hash, frames=frames,
                              text_lengths={field: len(demo[field]) for field in TEXT_FIELDS},
                              frame_state_count=len(demo["demo_frame_states"]))
                if previous:
                    record["identical_cache_alias_of"] = previous[0]
        except (PreflightError, OSError, ValueError, TypeError, KeyError) as exc:
            record.update(status="failed", error=str(exc))
            errors.append(f"{key}: {exc}")
        records.append(record)
    return {"cells": records, "errors": errors, "unique_selected_cache_keys": len(cache),
            "verified_demo_cells": sum(r["status"] == "demo_verified" for r in records),
            "declared_no_demo_cells": sum(r["status"] == "declared_no_demo" for r in records),
            "scope": "Exact 30 selected cells, selected demo 0; no language fallback; no payload mutation"}


def validate_model_config(config, stats):
    require(isinstance(config, dict) and isinstance(stats, dict), "YAML and normalization stats must be objects")
    data, framework = config["datasets"]["vla_data"], config["framework"]
    action = framework["action_model"]
    require(data["chunk_len"] == 8, "Dataset chunk_len must be 8")
    require(action["past_action_window_size"] == 0 and action["future_action_window_size"] == 7,
            "Decoded horizon must be 8 with zero past actions")
    require(action["action_dim"] == 7 and action["state_dim"] == 8, "Expected action 7 / raw state 8")
    require(data["image_size"] == [256, 256], "Policy image size must be 256x256")
    for section, name in ((data, "datasets.vla_data"), (framework, "framework")):
        require(section["use_context_demo"] is True, f"{name}.use_context_demo must be true")
        require(section["include_wrist_image"] is True, f"{name}.include_wrist_image must be true")
        require(section["output_schema"] == "movement_only", f"{name}.output_schema must be movement_only")
        for key in ("action_norm_mode", "norm_mode"):
            require(section.get(key, "min_max") == "min_max", f"{name}.{key} conflicts with min_max")
    require(framework["name"] == "StellaVLA", "Expected the full StellaVLA framework")
    require(framework["qwenvl"]["base_vlm"] == "Qwen/Qwen3-VL-4B-Instruct", "Unexpected released backbone")
    require("franka" in stats and isinstance(stats["franka"], dict), "Missing franka normalization key")
    action_stats = stats["franka"]["action"]
    for key in ("min", "max", "mean", "std", "q01", "q99"):
        values = action_stats.get(key)
        require(isinstance(values, list) and len(values) == 7, f"Action {key} must contain 7 values")
        require(all(type(v) in (float, int) and math.isfinite(v) for v in values), f"Action {key} is nonfinite/nonnumeric")
    require(action_stats.get("mask") == [True] * 6 + [False], "Unexpected action normalization mask")
    require(all(type(v) is bool for v in action_stats["mask"]), "Action mask entries must be booleans")
    require(all(lo < hi for lo, hi in zip(action_stats["min"], action_stats["max"])), "Degenerate min/max action range")
    require(all(v > 0 for v in action_stats["std"]), "Nonpositive action standard deviation")
    return {"status": "verified", "action_norm_mode_required": "min_max", "unnorm_key_required": "franka",
            "action_horizon": 8, "action_dim": 7, "raw_state_dim": 8, "image_size": [256, 256],
            "context_demo": True, "wrist_image": True, "action_min": action_stats["min"],
            "action_max": action_stats["max"], "action_mask": action_stats["mask"],
            "normalization_provenance": "Released run-local dataset_statistics.json, hashed against prepared assets"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, help="Worker-specific report path")
    parser.add_argument("--execution-horizon", type=int, default=5,
                        help="Common evaluator action prefix; model decoding remains H=8 (default K=5)")
    args = parser.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Requires SLURM_JOB_ID: run after asset preparation on an allocated CPU node")
    if not 1 <= args.execution_horizon <= 8:
        parser.error("Execution horizon must be between 1 and model horizon 8")
    root = args.root.resolve()
    report = {"schema": "stellavla-assets-preflight-v1", "status": "failed", "errors": [],
              "timestamp_utc": datetime.now(timezone.utc).isoformat(), "host": socket.gethostname(),
              "slurm_job_id": os.environ["SLURM_JOB_ID"], "script_sha256": sha256(Path(__file__)),
              "runtime_requirements": {"server_flags": ["--use_context_demo", "--action_norm_mode", "min_max",
                                       "--demo_pack", str(root / ".runtime/stellavla-demo-pack/manifest.json")],
                  "forbidden_server_flags": ["--no_demo"], "unnorm_key": "franka",
                  "render_resolution": 256, "policy_resolution": 256, "decoded_model_horizon": 8,
                  "common_evaluator_execution_horizon": args.execution_horizon,
                  "execution_protocol": "Common evaluator consumes the first K decoded actions; release-native K=8",
                  "context_enabled_in_yaml_and_cli": True,
                  "must_validate_at_runtime": ["server uses this checkpoint/config/stats/demo pack",
                    "returned actions are finite and shaped [1,8,7]", "live RGB/front/wrist conventions",
                    "episode reset and selected initial state", "actual evaluator K and Arena runtime match the pi0.5 arm",
                    "CPU asset gate is not a rollout qualification"]},
              "limitations": ["No checkpoint tensor deserialization or GPU/model forward pass",
                  "Weight files rechecked for size; SHA256 recorded by preceding preparation, not rehashed here",
                  "Only demo 0 is executed by release; alternative demos are not payload-audited",
                  "Source training images and temporal provenance are not certified by this asset check"]}
    checked = {}
    try:
        assets_path = root / REPORT_DIR / "assets.json"
        assets = json.loads(assets_path.read_text())
        require(assets.get("stella_revision") == STELLA_REV and assets.get("qwen_revision") == QWEN_REV,
                "Prepared asset revisions differ from pinned release")
        records = assets.get("files")
        require(isinstance(records, dict) and records, "Prepared asset file records are missing")
        report["prepared_assets_sha256"] = sha256(assets_path)

        def check_asset(path, rehash=False):
            relative = str(path.resolve().relative_to(root))
            require(relative in records, f"Asset absent from prepared inventory: {relative}")
            entry = records[relative]
            require(isinstance(entry, dict) and type(entry.get("bytes")) is int and entry["bytes"] > 0,
                    f"Invalid prepared file size: {relative}")
            require(isinstance(entry.get("sha256"), str) and len(entry["sha256"]) == 64
                    and all(c in "0123456789abcdef" for c in entry["sha256"]), f"Invalid prepared hash: {relative}")
            require(path.is_file() and path.stat().st_size == entry["bytes"], f"Asset missing or changed size: {relative}")
            if rehash:
                require(sha256(path) == entry["sha256"], f"Asset hash changed: {relative}")
            checked[relative] = {**entry, "fresh_sha256_verified": rehash or checked.get(relative, {}).get("fresh_sha256_verified", False)}

        # Check all prepared files still exist, including every backbone shard.
        for relative in records:
            check_asset(contained_path(root, relative))
        ckpt = root / ".runtime/checkpoints/stellavla/vla-arena/checkpoints/steps_30000_pytorch_model.pt"
        check_asset(ckpt)
        qwen = root / ".runtime/checkpoints/stellavla-qwen3-vl-4b"
        for name in ("config.json", "model.safetensors.index.json", "tokenizer.json", "preprocessor_config.json"):
            check_asset(qwen / name, True)
        index = json.loads((qwen / "model.safetensors.index.json").read_text())
        require(isinstance(index.get("weight_map"), dict) and index["weight_map"], "Missing backbone shard index")
        for shard in set(index["weight_map"].values()):
            check_asset(contained_path(qwen, shard))
        config_path = ckpt.parent.parent / "config.yaml"
        stats_path = ckpt.parent.parent / "dataset_statistics.json"
        for path in (config_path, stats_path):
            check_asset(path, True)
        import yaml
        report["model_config"] = validate_model_config(yaml.safe_load(config_path.read_text()), json.loads(stats_path.read_text()))
        report["checkpoint"] = {"path": str(ckpt), **records[str(ckpt.relative_to(root))], "source_revision": STELLA_REV}
        proposal_path = root / REPORT_DIR / "proposed-1500-episode-manifest.json"
        selected = validate_selection(json.loads(proposal_path.read_text()))
        report["proposal_sha256"] = sha256(proposal_path)
        pack_root = root / ".runtime/stellavla-demo-pack"
        demo_manifest = pack_root / "manifest.json"
        check_asset(demo_manifest, True)
        report["demo_pack"] = audit_demo_cells(json.loads(demo_manifest.read_text()), selected, pack_root, check_asset)
        report["errors"].extend(report["demo_pack"]["errors"])
    except Exception as exc:
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    report["checked_assets"] = checked
    report["status"] = "passed" if not report["errors"] else "failed"
    dest = args.output or root / REPORT_DIR / "asset-preflight.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(dest)
    print(json.dumps({"status": report["status"], "report": str(dest), "errors": report["errors"]}))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
