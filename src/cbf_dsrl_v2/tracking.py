"""Local experiment journal and optional, separate-process W&B mirror.

The robot process never imports W&B or contacts its service.  The append-only
journal is authoritative; W&B can be populated later using the server Python:
``python -m cbf_dsrl_v2.tracking sync RUN --entity TEAM --project PROJECT``.
Use ``--follow`` for a sidecar. Configuration below is scientific configuration;
W&B destination/authentication are supplied at sync time, never in that config.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib
import io
import json
import math
import netrc
import os
from pathlib import Path
import re
import time
from typing import Any


SCHEMA = "cbf-dsrl-tracking-v1"
IDENTITY_FIELDS = ("level", "task_id", "init_index", "repeat")
TERMINAL = {"completed", "failed", "cancelled"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _clean(value):
    """Strict JSON data: NaN is an error, not a silently missing measurement."""
    def default(obj):
        if isinstance(obj, Path):
            return str(obj)
        # NumPy scalar support without importing NumPy in this module.
        if type(obj).__module__.startswith("numpy") and hasattr(obj, "item"):
            return obj.item()
        raise TypeError(f"Tracking cannot serialize {type(obj).__name__}")
    return json.loads(json.dumps(value, default=default, allow_nan=False))


def _atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with temp.open("w") as handle:
        json.dump(_clean(value), handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _flatten(value, prefix=""):
    result = {}
    for key, item in value.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(item, dict):
            result.update(_flatten(item, name))
        else:
            result[name] = item
    return result


def read_events(path):
    """Read complete records; a writer's unfinished final line is not a record."""
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_bytes().splitlines(keepends=True)
    events = []
    for index, line in enumerate(lines):
        if not line.endswith(b"\n") and index == len(lines) - 1:
            break
        event = json.loads(line)
        if event.get("schema") != SCHEMA or event.get("sequence") != len(events):
            raise ValueError("Tracking journal schema or sequence is invalid")
        events.append(event)
    return events


class LocalTracker:
    """Durable local-only tracker. Sequential writers may reopen the same run.

    Call log with Python/NumPy scalars. Evaluation publishes ONLY a complete,
    unique set of requested episode identities. Event writing is process-locked;
    this supports an orchestrator plus a single simulation worker, not distributed
    training ranks independently committing evaluations of the same phase.
    """

    def __init__(self, run_dir, config=None, *, group=None, name=None):
        self.run_dir = Path(run_dir).resolve()
        self.directory = self.run_dir / "tracking"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.journal = self.directory / "events.jsonl"
        self.lock = self.directory / "journal.lock"
        self.metadata_path = self.directory / "metadata.json"
        if config is None:
            config = json.loads((self.run_dir / "config.json").read_text())
        config = _clean(config)
        with self.lock.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.directory / "config.json"
            if path.exists():
                if json.loads(path.read_text()) != config:
                    raise ValueError("Cannot change a tracked run's scientific configuration")
            else:
                _atomic(path, config)
            if self.metadata_path.exists():
                metadata = json.loads(self.metadata_path.read_text())
                if group is not None and metadata["group"] != group:
                    raise ValueError("Cannot change a tracked run's group")
                if name is not None and metadata["name"] != name:
                    raise ValueError("Cannot change a tracked run's name")
            else:
                identity = str(self.run_dir) + "\n" + _digest(path)
                metadata = {"schema": SCHEMA, "id": hashlib.sha256(identity.encode()).hexdigest()[:16],
                            "name": name or self.run_dir.name, "group": group or self.run_dir.parent.name,
                            "created_at": _now(), "original_run_directory": str(self.run_dir)}
                _atomic(self.metadata_path, metadata)
        self.metadata = metadata

    def event(self, kind, **fields):
        fields = _clean(fields)
        if {"schema", "sequence", "timestamp", "kind"} & fields.keys():
            raise ValueError("Reserved journal field")
        with self.lock.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # A partial tail means a previous writer died. Refuse to append onto
            # corruption: callers must preserve and repair the journal explicitly.
            if self.journal.exists():
                with self.journal.open("rb") as handle:
                    handle.seek(0, 2)
                    length = handle.tell()
                    if length:
                        handle.seek(-1, 2)
                        if handle.read(1) != b"\n":
                            raise ValueError("Incomplete journal tail; preserve and repair before resuming")
                    handle.seek(max(0, length - 65536))
                    tail = handle.read().splitlines()
                    last = json.loads(tail[-1]) if tail else None
            else:
                last = None
            sequence = 0 if last is None else last["sequence"] + 1
            event = {"schema": SCHEMA, "sequence": sequence, "timestamp": _now(),
                     "kind": str(kind), **fields}
            with self.journal.open("a") as handle:
                handle.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        return event

    def log(self, metrics, *, step, phase="training"):
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise ValueError("Metric step must be a nonnegative integer")
        if not isinstance(metrics, dict) or not metrics:
            raise ValueError("Metrics must be a nonempty dictionary")
        return self.event("metrics", phase=phase, step=step, metrics=metrics)

    def update_summary(self, values):
        values = _clean(values)
        self.event("summary", values=values)
        path = self.directory / "summary.json"
        # Reconstruct from authoritative records so sequential restarts retain all
        # earlier fields. Summary JSON is a convenient derived view.
        summary = {}
        for event in read_events(self.journal):
            if event["kind"] == "summary":
                summary.update(event["values"])
        _atomic(path, summary)
        return summary

    def evaluation(self, rows, summary, *, expected_count, phase="evaluation", expected_keys=None,
                   identity_fields=IDENTITY_FIELDS):
        """Validate exact coverage, then persist JSON/CSV and a journal reference.

        expected_keys should be the scheduled tuples, not inferred from results.
        A complete_count alone checks cardinality/uniqueness but cannot establish
        coverage of the intended task grid, so the weaker check is labelled.
        """
        if not re.fullmatch(r"[A-Za-z0-9_-]+", phase):
            raise ValueError("Invalid evaluation phase name")
        rows, summary = _clean(list(rows)), _clean(summary)
        if isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count <= 0:
            raise ValueError("Expected coverage must be positive")
        if len(rows) != expected_count:
            raise ValueError(f"Incomplete {phase}: {len(rows)} of {expected_count} episodes")
        try:
            keys = [tuple(row[field] for field in identity_fields) for row in rows]
        except (KeyError, TypeError) as error:
            raise ValueError("Unrecognized episode identity schema") from error
        if tuple(identity_fields) == IDENTITY_FIELDS and any(
                type(value) is not int or value < 0 for key in keys for value in key):
            raise ValueError("Episode identity fields must be nonnegative integer indices")
        if len(set(keys)) != len(keys):
            raise ValueError("Duplicate evaluation episode identity")
        coverage = "count_and_unique_only"
        if expected_keys is not None:
            expected = [tuple(key) for key in expected_keys]
            if len(expected) != expected_count or len(set(expected)) != expected_count:
                raise ValueError("Invalid expected episode grid")
            if set(keys) != set(expected):
                raise ValueError("Completed episodes do not match the planned evaluation grid")
            coverage = "exact_planned_grid"
        if summary.get("complete") is not True or summary.get("episodes") != expected_count:
            raise ValueError("Summary must assert complete coverage with the exact episode count")
        if any(type(row.get("SR")) not in (int, float) or row["SR"] not in (0, 1) for row in rows):
            raise ValueError("Every evaluation episode must have a binary SR result")
        if any("success" in row and (type(row["success"]) is not bool or
                                     int(row["success"]) != row["SR"]) for row in rows):
            raise ValueError("Episode success and SR disagree")
        measured_sr = sum(row["SR"] for row in rows) / expected_count
        if not isinstance(summary.get("SR"), (int, float)) or not math.isclose(
                summary["SR"], measured_sr, abs_tol=1e-12, rel_tol=1e-12):
            raise ValueError("Summary SR disagrees with the complete episode records")
        path = self.directory / f"{phase}.json"
        artifact = {"phase": phase, "coverage_check": coverage, "identity_fields": list(identity_fields),
                    "expected_count": expected_count, "summary": summary, "rows": rows}
        if path.exists() and json.loads(path.read_text()) != artifact:
            raise ValueError("Cannot replace a previously published evaluation; use a new phase name")
        published = [event for event in read_events(self.journal)
                     if event["kind"] == "evaluation" and event["phase"] == phase]
        if published:
            if len(published) != 1 or _digest(path) != published[0]["sha256"]:
                raise ValueError("Published evaluation artifact or journal changed")
            return artifact
        _atomic(path, artifact)
        columns = sorted(set().union(*(row.keys() for row in rows)))
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list))
                             else value for key, value in row.items()})
        csv_path = self.directory / f"{phase}.csv"
        csv_path.write_text(stream.getvalue())
        self.event("evaluation", phase=phase, file=path.name, sha256=_digest(path),
                   episodes=expected_count, coverage_check=coverage)
        self.update_summary({phase: summary, f"{phase}_coverage_check": coverage})
        return artifact

    def finish(self, status="completed", **fields):
        if status not in TERMINAL:
            raise ValueError("Unknown terminal run status")
        self.update_summary({"status": status, **fields})
        return self.event("finish", status=status)


def credentials_present():
    """Presence only: never return or log authentication values."""
    if os.environ.get("WANDB_API_KEY"):
        return True
    try:
        auth = netrc.netrc().authenticators("api.wandb.ai")
        return bool(auth and auth[2])
    except (OSError, netrc.NetrcParseError):
        return False


def _wandb_event(run, wandb, directory, event):
    """One journal sequence = one W&B step; training decisions is a custom axis."""
    kind = event["kind"]
    data = {"journal/sequence": event["sequence"], "journal/event": kind}
    if kind == "metrics":
        phase = event["phase"]
        data.update(_flatten(event["metrics"], phase))
        data[f"{phase}/decisions"] = event["step"]
    elif kind == "summary":
        run.summary.update(_flatten(event["values"]))
    elif kind == "evaluation":
        path = directory / event["file"]
        if _digest(path) != event["sha256"]:
            raise ValueError("Evaluation artifact changed after publication")
        result = json.loads(path.read_text())
        rows = result["rows"]
        columns = sorted(set().union(*(row.keys() for row in rows)))
        table_rows = [[json.dumps(row.get(column), sort_keys=True)
                       if isinstance(row.get(column), (list, dict)) else row.get(column)
                       for column in columns] for row in rows]
        data[f"{event['phase']}/episodes_table"] = wandb.Table(columns=columns, data=table_rows)
        data.update(_flatten(result["summary"], event["phase"]))
        run.summary.update(_flatten(result["summary"], event["phase"]))
    elif kind == "finish":
        run.summary["status"] = event["status"]
    run.log(data, step=event["sequence"])


def sync_run(run_dir, *, entity=None, project=None, mode="auto", follow=False,
             poll_seconds=5.0, idle_timeout=0.0, wandb_module=None):
    """Mirror a canonical journal; online errors never touch the robot process.

    Online resume uses the service's next step, never a locally optimistic upload
    cursor. Offline resume is not supported by W&B: every offline invocation
    replays the canonical journal into a fresh local spool. To avoid merging
    overlapping spools later, replay this journal online rather than running
    ``wandb sync`` on every offline fragment.
    """
    directory = Path(run_dir).resolve() / "tracking"
    metadata = json.loads((directory / "metadata.json").read_text())
    config = json.loads((directory / "config.json").read_text())
    entity = entity or os.environ.get("WANDB_ENTITY")
    project = project or os.environ.get("WANDB_PROJECT")
    if mode not in {"auto", "online", "offline"}:
        raise ValueError("Unknown W&B mode")
    has_auth = credentials_present()
    chosen = "online" if mode == "auto" and entity and project and has_auth else mode
    if chosen == "auto":
        chosen = "offline"
    status_path = directory / "wandb-status.json"
    if chosen == "online" and not (entity and project and has_auth):
        _atomic(status_path, {"state": "waiting_for_destination_or_authentication", "run_id": metadata["id"]})
        return False
    run = None
    try:
        wandb = wandb_module or importlib.import_module("wandb")
        spool = directory / "wandb-spool"
        spool.mkdir(exist_ok=True)
        arguments = dict(id=metadata["id"], name=metadata["name"], group=metadata["group"],
                         config=config, project=project or "cbf-dsrl-local", entity=entity,
                         dir=str(spool), mode=chosen,
                         settings=wandb.Settings(init_timeout=15, disable_git=True, save_code=False))
        if chosen == "online":
            arguments["resume"] = "allow"
        run = wandb.init(**arguments)
        run.define_metric("training/decisions")
        run.define_metric("training/*", step_metric="training/decisions")
        run.summary["local_run_directory"] = str(Path(run_dir).resolve())
        run.summary["tracking_schema"] = SCHEMA
        next_sequence = int(run.step) if chosen == "online" else 0
        status = {"state": "mirroring", "mode": chosen, "run_id": metadata["id"],
                  "entity": entity, "project": project, "started_at": _now(),
                  "offline_upload_policy": "Replay canonical journal online; do not upload overlapping offline fragments."}
        if chosen == "online":
            status["url"] = run.url
        _atomic(status_path, status)
        last_activity = time.monotonic()
        last_event = None
        while True:
            events = read_events(directory / "events.jsonl")
            if next_sequence > len(events):
                raise ValueError("Remote W&B history is ahead of the canonical journal")
            for event in events[next_sequence:]:
                _wandb_event(run, wandb, directory, event)
                next_sequence = event["sequence"] + 1
                last_event = event
                last_activity = time.monotonic()
            if events:
                last_event = events[-1]
            finished = last_event is not None and last_event["kind"] == "finish"
            if finished or not follow or (idle_timeout > 0 and time.monotonic() - last_activity >= idle_timeout):
                break
            time.sleep(max(0.05, min(float(poll_seconds), 30.0)))
        if finished:
            artifact = wandb.Artifact(f"results-{metadata['id']}", type="evaluation")
            for path in sorted(directory.glob("*.json")) + sorted(directory.glob("*.csv")):
                if path.name != "wandb-status.json":
                    artifact.add_file(str(path), name=path.name)
            artifact.add_file(str(directory / "events.jsonl"), name="events.jsonl")
            run.log_artifact(artifact)
        exit_code = 0 if not finished or last_event["status"] == "completed" else 1
        run.finish(exit_code=exit_code)
        run = None
        _atomic(status_path, {**status, "state": "mirrored", "next_sequence": next_sequence,
                              "terminal_event_seen": finished, "finished_at": _now()})
        return True
    except Exception as error:
        # Exception messages from transports may contain request headers/keys.
        # Preserve only the exception class; detailed SDK logs stay private.
        _atomic(status_path, {"state": "sync_failed_local_data_preserved", "mode": chosen,
                              "run_id": metadata["id"], "error_type": type(error).__name__,
                              "timestamp": _now()})
        if run is not None:
            try:
                run.finish(exit_code=1)
            except Exception:
                pass
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["sync"])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--entity")
    parser.add_argument("--project")
    parser.add_argument("--mode", choices=["auto", "online", "offline"], default="auto")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--idle-timeout", type=float, default=0.0)
    args = parser.parse_args()
    ok = sync_run(args.run_dir, entity=args.entity, project=args.project, mode=args.mode,
                  follow=args.follow, poll_seconds=args.poll_seconds, idle_timeout=args.idle_timeout)
    print(json.dumps({"tracking_sync_ok": ok, "status_file": str(args.run_dir / "tracking/wandb-status.json")}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
