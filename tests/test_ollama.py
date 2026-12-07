# Copyright (c) 2026 Tomey General Company, LLC. All rights reserved.
"""Unit tests for the pure-stdlib loopback NativeOllamaClient."""
from __future__ import annotations

import asyncio
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from coder.ollama import (
    MODEL,
    NativeOllamaClient,
    OllamaContextError,
    OllamaModelNotFoundError,
    OllamaResponseError,
    _complete,
    require_loopback,
)


class FakeOllamaHandler(BaseHTTPRequestHandler):
    requests: list[tuple[str, dict | None]] = []
    next_status: int = 200
    next_body: bytes | None = None

    def do_GET(self):
        FakeOllamaHandler.requests.append((self.path, None))
        if self.path == "/api/tags":
            self._reply(200, {"models": [{"name": MODEL}]})
            return
        self._reply(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length)) if length else {}
        FakeOllamaHandler.requests.append((self.path, payload))

        if FakeOllamaHandler.next_status != 200:
            status = FakeOllamaHandler.next_status
            body = FakeOllamaHandler.next_body or b"error"
            FakeOllamaHandler.next_status = 200
            FakeOllamaHandler.next_body = None
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/api/show":
            self._reply(200, {"model_info": {"qwen3.context_length": 32768}})
            return

        if payload.get("stream"):
            chunks = [
                {"message": {"role": "assistant", "content": "Hi "}, "done": False},
                {
                    "message": {"role": "assistant", "content": "there"},
                    "done": True,
                    "prompt_eval_count": 30,
                    "eval_count": 20,
                },
            ]
            body = ("\n".join(json.dumps(c) for c in chunks) + "\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self._reply(
            200,
            {
                "model": MODEL,
                "message": {
                    "role": "assistant",
                    "content": "Ready",
                    "tool_calls": [
                        {"function": {"name": "finish", "arguments": {"message": "Done"}}}
                    ],
                },
                "prompt_eval_count": 128,
                "eval_count": 25,
                "done_reason": "stop",
            },
        )

    def _reply(self, status: int, data: dict) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        return


class NativeOllamaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), FakeOllamaHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        FakeOllamaHandler.requests.clear()
        FakeOllamaHandler.next_status = 200
        FakeOllamaHandler.next_body = None

    def client(self) -> NativeOllamaClient:
        return NativeOllamaClient(self.url, timeout=10)

    def test_loopback_and_model_guards(self):
        for bad in (
            "https://127.0.0.1:11434",
            "http://example.com:11434",
            "http://127.0.0.1",
            "http://user:pass@127.0.0.1:11434",
            "http://127.0.0.1:11434/v1",
            "http://127.0.0.1:11434?x=1",
        ):
            with self.subTest(url=bad), self.assertRaises(ValueError):
                require_loopback(bad)
        with self.assertRaises(ValueError):
            NativeOllamaClient(self.url, model="gpt-4o")

    def test_ensure_model_returns_context_length(self):
        self.assertEqual(self.client().ensure_model(), 32768)

    def test_chat_and_tool_calls(self):
        result = self.client().chat(
            [{"role": "user", "content": "Inspect"}],
            num_ctx=16384,
            num_predict=600,
        )
        self.assertEqual(result.content, "Ready")
        self.assertEqual(len(result.tool_calls), 1)
        self.assertEqual(result.tool_calls[0].name, "finish")
        self.assertEqual(result.usage.total_tokens, 153)
        path, request = FakeOllamaHandler.requests[-1]
        self.assertEqual(path, "/api/chat")
        self.assertEqual(request["options"]["num_ctx"], 16384)
        self.assertEqual(request["options"]["num_predict"], 600)

    def test_async_chat(self):
        answer = asyncio.run(
            self.client().achat(
                [{"role": "user", "content": "Inspect"}],
                num_ctx=8192,
                num_predict=512,
            )
        )
        self.assertEqual(answer.usage.prompt_tokens, 128)

    def test_sync_and_async_stream(self):
        deltas = list(
            self.client().stream(
                [{"role": "user", "content": "Hello"}],
                num_ctx=4096,
                num_predict=128,
            )
        )
        self.assertEqual("".join(x.content for x in deltas), "Hi there")
        self.assertTrue(deltas[-1].done)
        self.assertEqual(deltas[-1].usage.total_tokens, 50)

        async def collect():
            return [
                x
                async for x in self.client().astream(
                    [{"role": "user", "content": "Hello"}],
                    num_ctx=4096,
                    num_predict=128,
                )
            ]

        async_deltas = asyncio.run(collect())
        self.assertEqual("".join(x.content for x in async_deltas), "Hi there")
        self.assertEqual(async_deltas[-1].usage.total_tokens, 50)

    def test_error_translation_and_empty_rejection(self):
        with self.assertRaises(OllamaResponseError):
            _complete({"message": {"role": "assistant", "content": ""}})

        FakeOllamaHandler.next_status = 404
        FakeOllamaHandler.next_body = b"model not found"
        with self.assertRaises(OllamaModelNotFoundError):
            self.client().chat([{"role": "user", "content": "hi"}], num_ctx=4096, num_predict=128)

        FakeOllamaHandler.next_status = 400
        FakeOllamaHandler.next_body = b"exceeds context length"
        with self.assertRaises(OllamaContextError):
            self.client().chat([{"role": "user", "content": "hi"}], num_ctx=4096, num_predict=128)


if __name__ == "__main__":
    unittest.main()
