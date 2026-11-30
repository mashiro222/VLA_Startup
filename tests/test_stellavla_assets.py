"""Manifest-only controls: no model imports, image decoding, network, or Slurm."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_stellavla_assets.py"
SPEC = importlib.util.spec_from_file_location("audit_stellavla_assets", SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def proposal():
    return {"tasks": [{"suite": suite, "level": level, "task_id": task}
                      for suite in audit.SUITES for level in range(3) for task in range(5)],
            "initial_state_indices": list(range(50)), "expected_episodes": 1500}


def demo():
    return {"demo_unit": "shared_unit", "demo_ep_idx": 0, "frames": ["one.png"],
            "demo_frame_states": ["robot state"],
            **{field: "full structured text" for field in audit.TEXT_FIELDS}}


class ManifestControls(unittest.TestCase):
    def test_exact_grid(self):
        self.assertEqual(len(audit.validate_selection(proposal())), 30)

    def test_duplicate_cell_rejected(self):
        data = proposal()
        data["tasks"][-1] = copy.deepcopy(data["tasks"][0])
        with self.assertRaisesRegex(audit.PreflightError, "Duplicate"):
            audit.validate_selection(data)

    def test_missing_or_null_demo_not_absence(self):
        for cell in ({}, {"demos": None}):
            result = audit.audit_demo_cells({"cells": {"key": cell}}, [("key", {})], Path("."), lambda *a: None)
            self.assertEqual(len(result["errors"]), 1)

    def test_explicit_empty_demo_allowed(self):
        result = audit.audit_demo_cells({"cells": {"key": {"demos": []}}}, [("key", {})], Path("."), lambda *a: None)
        self.assertFalse(result["errors"])
        self.assertEqual(result["declared_no_demo_cells"], 1)

    def test_language_fallback_forbidden(self):
        result = audit.audit_demo_cells({"cells": {"other": {"demos": [], "instruction_norm": "same"}}},
                                       [("required", {"prompt": "same"})], Path("."), lambda *a: None)
        self.assertIn("Exact cell key absent", result["errors"][0])

    def test_six_fields_and_aligned_states_required(self):
        for field in (*audit.TEXT_FIELDS, "demo_frame_states"):
            value = demo()
            value.pop(field)
            with self.assertRaises(audit.PreflightError):
                audit.validate_payload_shape(value)
        value = demo()
        value["demo_frame_states"] = []
        with self.assertRaises(audit.PreflightError):
            audit.validate_payload_shape(value)

    def test_cache_alias_compares_text_and_decoded_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "one.png").write_bytes(b"not decoded by this pure manifest test")
            def run(second, image_reader):
                return audit.audit_demo_cells({"cells": {"a": {"demos": [demo()]}, "b": {"demos": [second]}}},
                    [("a", {}), ("b", {})], root, lambda *a: None, image_reader=image_reader)
            reader = lambda path: {"size": [256, 256], "mode": "RGB", "rgb_sha256": "a" * 64}
            self.assertFalse(run(demo(), reader)["errors"])
            changed = demo()
            changed["demo_task_plan"] = "different plan"
            self.assertIn("Conflicting official cache key", run(changed, reader)["errors"][0])
            calls = iter(("a", "b"))
            changed_reader = lambda path: {"size": [256, 256], "mode": "RGB", "rgb_sha256": next(calls) * 64}
            self.assertIn("Conflicting official cache key", run(demo(), changed_reader)["errors"][0])

    def test_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(audit.PreflightError, "escapes"):
                audit.contained_path(Path(directory), "../outside.png")


if __name__ == "__main__":
    unittest.main()
