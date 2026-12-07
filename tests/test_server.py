# Copyright (c) 2026 Tomey General Company, LLC. All rights reserved.
"""Contract checks for the loopback-only Coder HTTP API and Studio UI."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from coder.controller import Controller, Job, JobStore, Settings
from coder.server import create_server


class LocalServerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.project = Path(self.temp.name) / "project"
        self.project.mkdir()
        (self.project / "src").mkdir()
        (self.project / "src" / "main.py").write_text("x = 1\n", encoding="utf-8")
        self.store = JobStore(Path(self.temp.name) / "state")
        self.patch = patch("coder.server.Controller.run")
        self.fake_run = self.patch.start()
        self.server, self.queue = create_server(Settings(), self.store, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.queue.stop()
        self.patch.stop()
        self.temp.cleanup()

    def request(self, path, payload=None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            self.base + path,
            data=data,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            return resp.status, resp.headers, resp.read()

    def test_dashboard_is_local_and_served_with_security_headers(self):
        status, headers, content = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        self.assertEqual(headers.get("X-Frame-Options"), "DENY")
        self.assertIn("frame-ancestors 'none'", headers.get("Content-Security-Policy", ""))
        self.assertIn(b"Tomey General Company, LLC", content)
        with self.assertRaises(ValueError):
            create_server(Settings(), self.store, host="0.0.0.0", port=0)

    def test_submit_query_and_reconcile_assignment(self):
        status, _, body = self.request("/jobs", {
            "project": str(self.project),
            "objective": "Change the site title",
            "test_command": [sys.executable, "-c", "print('ok')"],
            "allowed_paths": ["src"],
        })
        self.assertEqual(status, 202)
        identifier = json.loads(body)["id"]
        status, _, body = self.request("/jobs/" + identifier)
        self.assertEqual(status, 200)
        job = json.loads(body)
        self.assertEqual(job["objective"], "Change the site title")
        self.assertEqual(job["allowed_paths"], ["src"])
        self.queue.items.join()
        status, _, body = self.request("/jobs")
        self.assertEqual(status, 200)
        self.assertIn(identifier, [entry["id"] for entry in json.loads(body)["jobs"]])

        ctrl = Controller(Settings(), self.store)
        j = Job(project=str(self.project), objective="Interrupted", allowed_paths=["src"], stage="implement")
        self.store.save("ckpt1", j)
        ctrl._checkpoint("ckpt1", j, "step-01")
        status, _, body = self.request("/jobs/ckpt1/reconcile", {})
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["reconciled"])

    def test_reject_unknown_project(self):
        with self.assertRaises(urllib.error.HTTPError) as caught:
            self.request("/jobs", {
                "project": str(self.project / "does-not-exist"),
                "objective": "Do work",
            })
        self.assertEqual(caught.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
