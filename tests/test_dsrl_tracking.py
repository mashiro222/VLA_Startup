"""Stdlib-only tracking tests: no simulator, Torch, GPU, or W&B network."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from cbf_dsrl_v2.tracking import LocalTracker, read_events, sync_run


class FakeRun:
    def __init__(self, step=0):
        self.step = step
        self.url = "https://wandb.ai/test/project/runs/test"
        self.summary = {}
        self.metrics = []
        self.logs = []
        self.artifacts = []
        self.exit_codes = []

    def define_metric(self, *args, **kwargs):
        self.metrics.append((args, kwargs))

    def log(self, values, *, step):
        if step < self.step:
            raise ValueError("W&B cannot rewrite prior history")
        self.logs.append((step, values))
        self.step = step + 1

    def log_artifact(self, artifact):
        self.artifacts.append(artifact)

    def finish(self, *, exit_code=0):
        self.exit_codes.append(exit_code)


class FakeArtifact:
    def __init__(self, name, type):
        self.name, self.type, self.files = name, type, []

    def add_file(self, filename, *, name):
        self.files.append((filename, name))


class FakeWandb:
    Artifact = FakeArtifact

    def __init__(self, step=0):
        self.run = FakeRun(step)
        self.init_kwargs = None

    @staticmethod
    def Settings(**kwargs):
        return kwargs

    @staticmethod
    def Table(**kwargs):
        return {"table": kwargs}

    def init(self, **kwargs):
        self.init_kwargs = kwargs
        return self.run


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run_dir = Path(self.temp.name) / "B-sigma03"
        self.config = {"dsrl": {"sigma_action": .3, "branch": "B"}, "checkpoint": "frozen"}
        self.tracker = LocalTracker(self.run_dir, config=self.config, group="sweep", name="B-sigma03")

    @staticmethod
    def rows():
        return [dict(level=1, task_id=0, init_index=i, repeat=0, success=bool(i), SR=i,
                     intervention_cost_configured=.2 + i, intervention_cost_common_sigma05=.1 + i)
                for i in range(2)]

    @staticmethod
    def summary():
        return dict(complete=True, episodes=2, SR=.5, by_level={"1": {"SR": .5}})

    def publish(self, phase="evaluation"):
        return self.tracker.evaluation(self.rows(), self.summary(), expected_count=2, phase=phase,
                                       expected_keys=[(1, 0, 0, 0), (1, 0, 1, 0)])

    def test_reopen_keeps_identity_and_rejects_scientific_config_change(self):
        other = LocalTracker(self.run_dir, config=self.config)
        self.assertEqual(self.tracker.metadata["id"], other.metadata["id"])
        with self.assertRaisesRegex(ValueError, "scientific configuration"):
            LocalTracker(self.run_dir, config={"sigma": .5})
        with self.assertRaisesRegex(ValueError, "group"):
            LocalTracker(self.run_dir, config=self.config, group="changed")

    def test_append_resume_and_summary(self):
        self.tracker.log({"lambda": .02, "loss": {"critic": 2.0}}, step=1001)
        other = LocalTracker(self.run_dir, config=self.config)
        other.event("stage", stage="training_complete")
        other.update_summary({"training_decisions": 5000})
        self.tracker.update_summary({"calibration_budget": 1.2})
        events = read_events(self.tracker.journal)
        self.assertEqual([event["sequence"] for event in events], list(range(4)))
        self.assertEqual(json.loads((self.tracker.directory / "summary.json").read_text()),
                         {"training_decisions": 5000, "calibration_budget": 1.2})
        self.assertFalse(any(event["kind"] == "finish" for event in events))

    def test_refuses_nonfinite_before_appending(self):
        with self.assertRaises(ValueError):
            self.tracker.log({"loss": float("nan")}, step=1)
        self.assertEqual(read_events(self.tracker.journal), [])
        with self.assertRaises(ValueError):
            self.tracker.log({"loss": float("inf")}, step=1)

    def test_refuses_partial_duplicate_and_wrong_grid(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.tracker.evaluation(self.rows()[:1], self.summary(), expected_count=2)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.tracker.evaluation([self.rows()[0]] * 2, self.summary(), expected_count=2)
        with self.assertRaisesRegex(ValueError, "planned"):
            self.tracker.evaluation(self.rows(), self.summary(), expected_count=2,
                                    expected_keys=[(1, 0, 0, 0), (1, 0, 7, 0)])
        self.assertFalse((self.tracker.directory / "evaluation.json").exists())
        self.assertEqual(read_events(self.tracker.journal), [])

    def test_refuses_unrecognized_identity_and_summary(self):
        with self.assertRaisesRegex(ValueError, "identity schema"):
            self.tracker.evaluation([{"meta": 1}, {"meta": 2}], self.summary(), expected_count=2)
        with self.assertRaisesRegex(ValueError, "Summary"):
            self.tracker.evaluation(self.rows(), {"complete": False, "episodes": 2}, expected_count=2)

    def test_complete_evaluation_persists_both_sigma_metrics_and_csv(self):
        result = self.publish()
        self.assertEqual(result["coverage_check"], "exact_planned_grid")
        with (self.tracker.directory / "evaluation.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)
        self.assertIn("intervention_cost_configured", rows[0])
        self.assertIn("intervention_cost_common_sigma05", rows[0])
        count = len(read_events(self.tracker.journal))
        self.publish()
        self.assertEqual(len(read_events(self.tracker.journal)), count)
        changed = self.summary()
        changed["new_statistic"] = .8
        with self.assertRaisesRegex(ValueError, "replace"):
            self.tracker.evaluation(self.rows(), changed, expected_count=2)

    def test_refuses_wrong_aggregate_and_noninteger_identity(self):
        changed = self.summary()
        changed["SR"] = 1.0
        with self.assertRaisesRegex(ValueError, "SR disagrees"):
            self.tracker.evaluation(self.rows(), changed, expected_count=2)
        rows = self.rows()
        rows[0]["task_id"] = False
        with self.assertRaisesRegex(ValueError, "integer indices"):
            self.tracker.evaluation(rows, self.summary(), expected_count=2)

    def test_dev_phases_and_test_have_separate_tables(self):
        for phase in ("dev-02500", "dev-05000", "test"):
            self.publish(phase)
        self.assertTrue((self.tracker.directory / "dev-02500.csv").exists())
        self.assertTrue((self.tracker.directory / "dev-05000.csv").exists())
        self.assertTrue((self.tracker.directory / "test.csv").exists())
        self.assertEqual(len([event for event in read_events(self.tracker.journal)
                              if event["kind"] == "evaluation"]), 3)

    def test_partial_tail_ignored_by_reader_but_writer_refuses_corruption(self):
        self.tracker.event("start")
        with self.tracker.journal.open("ab") as handle:
            handle.write(b'{"schema":')
        self.assertEqual(len(read_events(self.tracker.journal)), 1)
        with self.assertRaisesRegex(ValueError, "Incomplete journal tail"):
            self.tracker.event("resume")

    def test_offline_sync_tables_axes_and_terminal_artifact(self):
        self.tracker.log({"lambda": .02, "loss": {"critic": 2.0}}, step=1001)
        self.publish()
        self.tracker.finish("completed")
        fake = FakeWandb()
        with mock.patch("cbf_dsrl_v2.tracking.credentials_present", return_value=False):
            self.assertTrue(sync_run(self.run_dir, mode="auto", wandb_module=fake))
        self.assertEqual(fake.init_kwargs["mode"], "offline")
        self.assertNotIn("resume", fake.init_kwargs)
        self.assertIn((("training/*",), {"step_metric": "training/decisions"}), fake.run.metrics)
        self.assertEqual(fake.run.logs[0][1]["training/decisions"], 1001)
        self.assertEqual(fake.run.logs[0][1]["training/loss/critic"], 2.0)
        table_log = next(data for _, data in fake.run.logs if "evaluation/episodes_table" in data)
        self.assertEqual(len(table_log["evaluation/episodes_table"]["table"]["data"]), 2)
        self.assertEqual(fake.run.summary["evaluation/by_level/1/SR"], .5)
        self.assertEqual(fake.run.exit_codes, [0])
        self.assertEqual(len(fake.run.artifacts), 1)

    def test_online_resume_uses_server_next_step(self):
        self.tracker.log({"lambda": .02}, step=1001)
        self.tracker.log({"lambda": .03}, step=1002)
        fake = FakeWandb(step=1)
        with mock.patch("cbf_dsrl_v2.tracking.credentials_present", return_value=True):
            self.assertTrue(sync_run(self.run_dir, mode="online", entity="team", project="project",
                                     wandb_module=fake))
        self.assertEqual(fake.init_kwargs["resume"], "allow")
        self.assertEqual([step for step, _ in fake.run.logs], [1])
        self.assertEqual(fake.run.logs[0][1]["training/decisions"], 1002)
        self.assertFalse(fake.run.artifacts)

    def test_online_requires_destination_and_auth_without_prompt(self):
        fake = FakeWandb()
        with mock.patch("cbf_dsrl_v2.tracking.credentials_present", return_value=False):
            self.assertFalse(sync_run(self.run_dir, mode="online", entity="team", project="project",
                                      wandb_module=fake))
        self.assertIsNone(fake.init_kwargs)

    def test_network_failure_preserves_local_data_and_redacts_exception(self):
        self.tracker.log({"lambda": .02}, step=1001)
        before = self.tracker.journal.read_bytes()
        fake = FakeWandb()
        fake.init = mock.Mock(side_effect=RuntimeError("secret-api-key-do-not-record"))
        self.assertFalse(sync_run(self.run_dir, mode="offline", wandb_module=fake))
        self.assertEqual(self.tracker.journal.read_bytes(), before)
        text = (self.tracker.directory / "wandb-status.json").read_text()
        self.assertNotIn("secret-api-key", text)
        self.assertEqual(json.loads(text)["error_type"], "RuntimeError")

    def test_changed_evaluation_artifact_refuses_export(self):
        self.publish()
        path = self.tracker.directory / "evaluation.json"
        changed = json.loads(path.read_text())
        changed["summary"]["SR"] = 1.0
        path.write_text(json.dumps(changed))
        self.assertFalse(sync_run(self.run_dir, mode="offline", wandb_module=FakeWandb()))
        status = json.loads((self.tracker.directory / "wandb-status.json").read_text())
        self.assertEqual(status["error_type"], "ValueError")


if __name__ == "__main__":
    unittest.main()
