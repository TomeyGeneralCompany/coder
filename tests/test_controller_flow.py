# Copyright (c) 2026 Tomey General Company, LLC. All rights reserved.
"""End-to-end stage machine tests for the Coder controller."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from coder.controller import Controller, Job, JobStore, Settings, run_assignment, self_check
from coder.ollama import NativeOllamaClient


class ControllerFlowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.project = self.root / "project"
        self.project.mkdir()
        (self.project / "src").mkdir()
        (self.project / "src" / "main.py").write_text("value = 0\n", encoding="utf-8")
        self.store = JobStore(self.root / "state")
        self.settings = Settings(max_correction_rounds=2)

    def tearDown(self):
        self.temp.cleanup()

    def run_with_stub(self, stub):
        with patch.object(NativeOllamaClient, "ensure_model", return_value=32768), patch.object(
            Controller, "_ask_agent", side_effect=stub
        ):
            return Controller(self.settings, self.store).run("job")

    def test_valid_edit_and_test_pass(self):
        self.store.save("job", Job(
            project=str(self.project),
            objective="Set the value",
            allowed_paths=["src"],
            test_command=[
                sys.executable, "-c",
                "from src.main import value; assert value == 3",
            ],
        ))

        def stub(_bridge, _id, job, _prompt, *, coding):
            if coding:
                (Path(job._execution_workspace) / "src" / "main.py").write_text("value = 3\n", encoding="utf-8")
                return "Completed operation"
            return '<think>plan</think>["Set the value to 3"]'

        result = self.run_with_stub(stub)
        self.assertEqual(result.stage, "complete")
        self.assertEqual(result.verification["status"], "passed")
        self.assertTrue(result.complete)
        self.assertEqual(self.store.load("job").stage, "complete")
        self.assertIn("verify", [item["to"] for item in result.history])

    def test_repeated_failed_test_blocks_instead_of_claiming_success(self):
        self.store.save("job", Job(
            project=str(self.project),
            objective="Fail a check",
            allowed_paths=["src"],
            test_command=[sys.executable, "-c", "raise SystemExit(1)"],
        ))

        def stub(_bridge, _id, job, _prompt, *, coding):
            if not coding:
                return '["Update the source file"]'
            path = Path(job._execution_workspace) / "src" / "main.py"
            path.write_text(f"value = {job.attempts + 1}\n", encoding="utf-8")
            return "Changed source"

        result = self.run_with_stub(stub)
        self.assertEqual(result.stage, "blocked")
        self.assertFalse(result.complete)
        self.assertEqual(result.verification["status"], "failed")
        self.assertEqual(result.attempts, 2)

    def test_multi_operation_plan_verifies_every_stage(self):
        self.store.save("job", Job(
            project=str(self.project),
            objective="Make two changes",
            allowed_paths=["src"],
            test_command=[
                sys.executable, "-c",
                "from src.main import value; assert value >= 1",
            ],
        ))

        def stub(_bridge, _id, job, _prompt, *, coding):
            if not coding:
                return '["Set value to one", "Set value to two"]'
            path = Path(job._execution_workspace) / "src" / "main.py"
            path.write_text(f"value = {job.operation_index + 1}\n", encoding="utf-8")
            return "Applied current operation"

        result = self.run_with_stub(stub)
        self.assertTrue(result.complete)
        self.assertEqual(result.operation_index, 2)
        self.assertEqual(result.verified_operations, ["step-01", "step-02"])
        self.assertEqual(
            [item["status"] for item in result.operations],
            ["verified", "verified"],
        )
        self.assertEqual((self.project / "src/main.py").read_text(), "value = 2\n")

    def test_legacy_unverified_complete_state_becomes_blocked(self):
        self.store.save("job", Job(
            project=str(self.project),
            objective="Legacy task",
            stage="complete",
            complete=True,
            verification={"status": "unverified"},
        ))
        result = self.run_with_stub(lambda *_args, **_kwargs: "unused")
        self.assertFalse(result.complete)
        self.assertEqual(result.stage, "blocked")

    def test_detects_edit_outside_authorized_scope(self):
        self.store.save("job", Job(
            project=str(self.project),
            objective="Restricted edit",
            allowed_paths=["src"],
            test_command=[sys.executable, "-c", "print('ok')"],
        ))

        def stub(_bridge, _id, job, _prompt, *, coding):
            if coding:
                (Path(job._execution_workspace) / "outside.txt").write_text("unauthorized", encoding="utf-8")
                return "Completed operation"
            return '["Make the requested restricted edit"]'

        with self.assertRaisesRegex(PermissionError, "Unauthorized staging changes"):
            self.run_with_stub(stub)
        persisted = self.store.load("job")
        self.assertIn("Unauthorized staging changes", persisted.last_error)
        self.assertFalse((self.project / "outside.txt").exists())

    def test_run_assignment_helper_and_self_check(self):
        def stub(_bridge, _id, job, _prompt, *, coding):
            if coding:
                (Path(job._execution_workspace) / "src" / "main.py").write_text("value = 5\n", encoding="utf-8")
                return "Done"
            return '["Set value to 5"]'

        with patch.object(NativeOllamaClient, "ensure_model", return_value=32768), patch.object(
            Controller, "_ask_agent", side_effect=stub
        ):
            job_id, job = run_assignment(
                project=self.project,
                objective="Set value to 5",
                allowed_paths=["src"],
                test_command=[sys.executable, "-c", "from src.main import value; assert value == 5"],
                state_dir=self.root / "state2",
            )
        self.assertTrue(job_id)
        self.assertTrue(job.complete)

        with patch("coder.controller.shutil.which", return_value=None):
            report = self_check(ollama_url="http://127.0.0.1:1")
        self.assertFalse(report["ready"])
        self.assertFalse(report["bwrap_ok"])


if __name__ == "__main__":
    unittest.main()
