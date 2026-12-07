# Copyright (c) 2026 Tomey General Company, LLC. All rights reserved.
"""Unit tests for proprietary WorkspaceToolbox, ContextCondenser, and agent_worker."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import MagicMock

from coder.agent_worker import ContextCondenser, run_agent_loop, strip_thinking
from coder.ollama import (
    MODEL,
    NativeChatResponse,
    NativeToolCall,
    NativeUsage,
)
from coder.tools import WorkspaceToolbox


class ToolboxTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.ws = Path(self.temp.name) / "ws"
        (self.ws / "src").mkdir(parents=True)
        (self.ws / "src" / "app.py").write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")
        (self.ws / "README.md").write_text("Top doc\n", encoding="utf-8")
        self.tb = WorkspaceToolbox(self.ws, allowed_paths=["src"])

    def test_file_editor_crud_and_scope_enforcement(self):
        v = self.tb.execute("file_editor", {"command": "view", "path": "src/app.py"}, coding=True)
        self.assertTrue(v.ok)
        self.assertIn("alpha = 1", v.output)

        r = self.tb.execute(
            "file_editor",
            {"command": "str_replace", "path": "src/app.py", "old_str": "alpha = 1", "new_str": "alpha = 9"},
            coding=True,
        )
        self.assertTrue(r.ok)
        self.assertIn("alpha = 9", (self.ws / "src" / "app.py").read_text())

        ins = self.tb.execute(
            "file_editor",
            {"command": "insert", "path": "src/app.py", "insert_line": 2, "new_str": "gamma = 3"},
            coding=True,
        )
        self.assertTrue(ins.ok)
        self.assertIn("gamma = 3", (self.ws / "src" / "app.py").read_text())

        created = self.tb.execute(
            "file_editor",
            {"command": "create", "path": "src/new_mod.py", "file_text": "x = 42\n"},
            coding=True,
        )
        self.assertTrue(created.ok)
        self.assertTrue((self.ws / "src" / "new_mod.py").is_file())

        deleted = self.tb.execute(
            "file_editor",
            {"command": "delete", "path": "src/new_mod.py"},
            coding=True,
        )
        self.assertTrue(deleted.ok)
        self.assertFalse((self.ws / "src" / "new_mod.py").exists())

        blocked = self.tb.execute(
            "file_editor",
            {"command": "str_replace", "path": "README.md", "old_str": "Top", "new_str": "Bad"},
            coding=True,
        )
        self.assertFalse(blocked.ok)
        self.assertIn("outside authorized scope", blocked.output)

        escape = self.tb.execute(
            "file_editor",
            {"command": "view", "path": "../../etc/passwd"},
            coding=True,
        )
        self.assertFalse(escape.ok)
        self.assertIn("escapes workspace", escape.output)

    def test_search_files_and_terminal(self):
        found = self.tb.execute("search_files", {"query": "beta", "glob": "*.py"}, coding=True)
        self.assertTrue(found.ok)
        self.assertIn("src/app.py:2:", found.output)

        ok = self.tb.execute(
            "terminal",
            {"command": f'{sys.executable} -c "print(6 * 7)"'},
            coding=True,
        )
        self.assertTrue(ok.ok)
        self.assertIn("42", ok.output)

        rejected = self.tb.execute("terminal", {"command": "echo hi && echo bye"}, coding=True)
        self.assertFalse(rejected.ok)
        self.assertIn("shell operators", rejected.output)

        plan_err = self.tb.execute("file_editor", {"command": "view", "path": "src/app.py"}, coding=False)
        self.assertFalse(plan_err.ok)


class AgentLoopAndWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.ws = Path(self.temp.name) / "ws"
        (self.ws / "src").mkdir(parents=True)
        (self.ws / "src" / "calc.py").write_text("RESULT = 1\n", encoding="utf-8")

    def test_strip_thinking_and_direct_planning_completion(self):
        self.assertEqual(strip_thinking('<think>plan</think>\n["Step 1"]'), '["Step 1"]')
        client = MagicMock()
        client.chat.return_value = NativeChatResponse(
            id="r1",
            model=MODEL,
            content='<think>analyzing</think>["Update RESULT in src/calc.py"]',
            thinking=None,
            tool_calls=(),
            usage=NativeUsage(50, 20),
            done_reason="stop",
            raw={},
        )
        tb = WorkspaceToolbox(self.ws)
        out = run_agent_loop(
            client=client,
            toolbox=tb,
            instruction="Plan this",
            coding=False,
            ctx_tokens=8192,
            output_tokens=512,
            max_iterations=3,
        )
        self.assertTrue(out["finished"])
        self.assertEqual(out["response"], '["Update RESULT in src/calc.py"]')

    def test_multi_turn_edit_and_finish_tool(self):
        client = MagicMock()
        client.chat.side_effect = [
            NativeChatResponse(
                id="r1",
                model=MODEL,
                content="",
                thinking="editing",
                tool_calls=(
                    NativeToolCall(
                        id="c1",
                        name="file_editor",
                        arguments={
                            "command": "str_replace",
                            "path": "src/calc.py",
                            "old_str": "RESULT = 1",
                            "new_str": "RESULT = 99",
                        },
                    ),
                ),
                usage=NativeUsage(80, 25),
                done_reason="stop",
                raw={},
            ),
            NativeChatResponse(
                id="r2",
                model=MODEL,
                content="",
                thinking=None,
                tool_calls=(
                    NativeToolCall(
                        id="c2",
                        name="finish",
                        arguments={"message": "Updated RESULT to 99"},
                    ),
                ),
                usage=NativeUsage(90, 15),
                done_reason="stop",
                raw={},
            ),
        ]
        tb = WorkspaceToolbox(self.ws, allowed_paths=["src"])
        out = run_agent_loop(
            client=client,
            toolbox=tb,
            instruction="Update RESULT",
            coding=True,
            ctx_tokens=8192,
            output_tokens=512,
            max_iterations=5,
        )
        self.assertTrue(out["finished"])
        self.assertEqual(out["response"], "Updated RESULT to 99")
        self.assertEqual((self.ws / "src" / "calc.py").read_text(), "RESULT = 99\n")

    def test_context_condenser_reduces_long_history(self):
        client = MagicMock()
        client.chat.return_value = NativeChatResponse(
            id="s1",
            model=MODEL,
            content="- Inspected src/calc.py",
            thinking=None,
            tool_calls=(),
            usage=NativeUsage(40, 15),
            done_reason="stop",
            raw={},
        )
        condenser = ContextCondenser(
            client, ctx_tokens=4096, output_tokens=512, max_messages=8, keep_first=2, keep_recent=3
        )
        messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "goal"}]
        for i in range(10):
            messages.append({"role": "user", "content": f"step {i} " + ("x" * 100)})
        events: list[dict] = []
        condensed = condenser.maybe_condense(messages, events)
        self.assertEqual(len(condensed), 6)
        self.assertEqual(events[0]["type"], "condense")

    def test_worker_cli_end_to_end_without_bwrap(self):
        class WorkerFakeOllama(BaseHTTPRequestHandler):
            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                messages = payload.get("messages", [])
                if any(m.get("role") == "tool" for m in messages):
                    call = {"name": "finish", "arguments": {"message": "Done editing"}}
                else:
                    call = {
                        "name": "file_editor",
                        "arguments": {
                            "command": "str_replace",
                            "path": "src/calc.py",
                            "old_str": "RESULT = 1",
                            "new_str": "RESULT = 7",
                        },
                    }
                body = json.dumps({
                    "model": MODEL,
                    "message": {"role": "assistant", "content": "", "tool_calls": [{"function": call}]},
                    "prompt_eval_count": 40,
                    "eval_count": 20,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                return

        srv = HTTPServer(("127.0.0.1", 0), WorkerFakeOllama)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            pers = Path(self.temp.name) / "conv"
            pers.mkdir()
            req_path = Path(self.temp.name) / "in.json"
            out_path = Path(self.temp.name) / "out.json"
            req_path.write_text(
                json.dumps({
                    "model": MODEL,
                    "ollama_url": f"http://127.0.0.1:{srv.server_port}",
                    "context_tokens": 8192,
                    "output_tokens": 512,
                    "timeout": 30,
                    "coding": True,
                    "max_iterations": 5,
                    "workspace": str(self.ws),
                    "allowed_paths": ["src"],
                    "persistence_dir": str(pers),
                    "instruction": "Set RESULT to 7",
                }),
                encoding="utf-8",
            )
            repo_root = Path(__file__).resolve().parent.parent
            proc = subprocess.run(
                [sys.executable, "-m", "coder.agent_worker", str(req_path), str(out_path)],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            result = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(result["finished"])
            self.assertEqual(result["response"], "Done editing")
            self.assertEqual((self.ws / "src" / "calc.py").read_text(), "RESULT = 7\n")
            self.assertTrue((pers / result["trace"]).is_file())
        finally:
            srv.shutdown()
            srv.server_close()
            t.join()


if __name__ == "__main__":
    unittest.main()
