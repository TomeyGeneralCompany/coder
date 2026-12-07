# Copyright (c) 2026 Tomey General Company, LLC. All rights reserved.
"""Isolated proprietary coding worker invoked inside a bubblewrap OS sandbox.

The parent controller owns stage transitions, staging copies, and promotion.
This worker receives an immutable JSON request, executes a bounded multi-turn
tool-calling loop against local loopback Ollama (qwen3:4b), persists an audit
trace under persistence_dir, and atomically writes its result JSON.
"""
from __future__ import annotations

import json
import os
import re
import secrets
import sys
import time
from pathlib import Path
from typing import Any

from coder.ollama import MODEL, NativeOllamaClient, OllamaError, require_loopback
from coder.tools import WorkspaceToolbox


SYSTEM_PROMPT = (
    "You are Coder, a local software engineer owned by Tomey General Company, LLC, "
    "working inside an isolated filesystem sandbox. "
    "Complete only the requested bounded operation. Never use hosted or cloud AI. "
    "Never modify files outside the authorized paths. "
    "Report actual tool results accurately and never invent test outcomes. "
    "When finished, call the finish tool with your concise result."
)

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove leading or embedded <think> reasoning tags from model output."""
    return THINK_BLOCK_RE.sub("", text or "").strip()


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Conservative token count estimate for local context budget enforcement."""
    return sum(len(json.dumps(msg, ensure_ascii=False)) // 3 + 12 for msg in messages)


class ContextCondenser:
    """Rolling message condenser keeping the conversation within local num_ctx."""

    def __init__(
        self,
        client: NativeOllamaClient,
        *,
        ctx_tokens: int,
        output_tokens: int,
        max_messages: int = 28,
        keep_first: int = 2,
        keep_recent: int = 6,
    ) -> None:
        self.client = client
        self.ctx_tokens = ctx_tokens
        self.output_tokens = output_tokens
        self.max_tokens = max(2048, ctx_tokens - output_tokens - 1024)
        self.max_messages = max_messages
        self.keep_first = keep_first
        self.keep_recent = keep_recent

    def maybe_condense(
        self,
        messages: list[dict[str, Any]],
        events: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if len(messages) <= self.keep_first + self.keep_recent + 1:
            return messages
        if len(messages) <= self.max_messages and estimate_tokens(messages) <= self.max_tokens:
            return messages

        head = messages[: self.keep_first]
        middle = messages[self.keep_first : -self.keep_recent]
        tail = messages[-self.keep_recent :]

        summary_text = self._summarize(middle)
        events.append({
            "time": int(time.time()),
            "type": "condense",
            "dropped_messages": len(middle),
            "summary_chars": len(summary_text),
        })
        condensed_marker = {
            "role": "user",
            "content": f"[Condensed earlier steps]\n{summary_text}",
        }
        return [*head, condensed_marker, *tail]

    def _summarize(self, middle: list[dict[str, Any]]) -> str:
        compact_lines: list[str] = []
        for msg in middle:
            role = msg.get("role", "unknown")
            content = str(msg.get("content", "")).strip()[:400]
            if msg.get("tool_calls"):
                names = [
                    str(c.get("function", {}).get("name", "tool"))
                    for c in msg["tool_calls"]
                    if isinstance(c, dict)
                ]
                compact_lines.append(f"{role} called {', '.join(names)}: {content}")
            else:
                compact_lines.append(f"{role}: {content}")
        transcript = "\n".join(compact_lines)[:6000]
        try:
            resp = self.client.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "Summarize the completed software engineering steps below in "
                            "bullet points: files inspected, edits made, and errors seen. "
                            "Be factual and under 200 words."
                        ),
                    },
                    {"role": "user", "content": transcript},
                ],
                num_ctx=min(self.ctx_tokens, 8192),
                num_predict=min(384, max(128, self.output_tokens // 2)),
                temperature=0.0,
            )
            cleaned = strip_thinking(resp.content)
            if cleaned:
                return cleaned[:2000]
        except (OllamaError, ValueError, RuntimeError):
            pass
        return transcript[:2000]


def run_agent_loop(
    *,
    client: NativeOllamaClient,
    toolbox: WorkspaceToolbox,
    instruction: str,
    coding: bool,
    ctx_tokens: int,
    output_tokens: int,
    max_iterations: int,
) -> dict[str, Any]:
    """Execute a bounded sequential tool-calling loop and return structured results."""
    tools = toolbox.schemas(coding=coding)
    condenser = ContextCondenser(
        client,
        ctx_tokens=ctx_tokens,
        output_tokens=output_tokens,
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": instruction},
    ]
    events: list[dict[str, Any]] = [
        {"time": int(time.time()), "type": "start", "coding": coding, "ctx_tokens": ctx_tokens}
    ]
    total_prompt_tokens = 0
    total_completion_tokens = 0

    for iteration in range(1, max_iterations + 1):
        messages = condenser.maybe_condense(messages, events)
        response = client.chat(
            messages,
            num_ctx=ctx_tokens,
            num_predict=output_tokens,
            tools=tools,
            temperature=0.1,
        )
        total_prompt_tokens += response.usage.prompt_tokens
        total_completion_tokens += response.usage.completion_tokens

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": response.content,
        }
        if response.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in response.tool_calls
            ]
        messages.append(assistant_msg)
        events.append({
            "time": int(time.time()),
            "type": "assistant",
            "iteration": iteration,
            "content_chars": len(response.content),
            "tool_calls": [call.name for call in response.tool_calls],
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
        })

        if not response.tool_calls:
            cleaned = strip_thinking(response.content)
            if cleaned:
                events.append({"time": int(time.time()), "type": "finish", "mode": "direct"})
                return {
                    "finished": True,
                    "response": cleaned,
                    "context_tokens": ctx_tokens,
                    "iterations": iteration,
                    "usage": {
                        "prompt_tokens": total_prompt_tokens,
                        "completion_tokens": total_completion_tokens,
                    },
                    "events": events,
                }
            messages.append({
                "role": "user",
                "content": "Call the finish tool with your final result, or reply concisely now.",
            })
            continue

        for call in response.tool_calls:
            result = toolbox.execute(call.name, call.arguments, coding=coding)
            events.append({
                "time": int(time.time()),
                "type": "tool",
                "iteration": iteration,
                "name": call.name,
                "ok": result.ok,
                "finished": result.finished,
            })
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "name": call.name,
                "content": result.output[:4500],
            })
            if result.finished and result.final_message is not None:
                return {
                    "finished": True,
                    "response": strip_thinking(result.final_message) or result.final_message,
                    "context_tokens": ctx_tokens,
                    "iterations": iteration,
                    "usage": {
                        "prompt_tokens": total_prompt_tokens,
                        "completion_tokens": total_completion_tokens,
                    },
                    "events": events,
                }

    raise RuntimeError(
        f"Coder worker reached max_iterations ({max_iterations}) without finishing"
    )


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 -m coder.agent_worker INPUT OUTPUT")
    request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    response_path = Path(sys.argv[2])

    if request.get("model") != MODEL:
        raise ValueError(f"Only local {MODEL} is permitted")
    ollama_url = require_loopback(str(request.get("ollama_url", "")))

    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["CODER_LOCAL_ONLY"] = "1"

    ctx = int(request["context_tokens"])
    output = int(request["output_tokens"])
    coding = bool(request["coding"])
    max_iterations = int(request["max_iterations"]) if coding else min(3, int(request.get("max_iterations", 3)))
    workspace = Path(request["workspace"]).resolve(strict=True)
    persistence_dir = Path(request["persistence_dir"]).resolve(strict=True)
    allowed_paths = list(request.get("allowed_paths") or [])
    timeout = int(request.get("timeout", 1200))

    client = NativeOllamaClient(url=ollama_url, model=MODEL, timeout=timeout)
    toolbox = WorkspaceToolbox(
        workspace,
        allowed_paths=allowed_paths if coding else [],
        command_timeout=min(45, max(5, timeout)),
    )

    outcome = run_agent_loop(
        client=client,
        toolbox=toolbox,
        instruction=str(request["instruction"]),
        coding=coding,
        ctx_tokens=ctx,
        output_tokens=output,
        max_iterations=max_iterations,
    )

    trace_file = persistence_dir / f"run-{int(time.time())}-{secrets.token_hex(4)}.json"
    trace_file.write_text(
        json.dumps(
            {
                "coding": coding,
                "context_tokens": ctx,
                "iterations": outcome["iterations"],
                "usage": outcome["usage"],
                "events": outcome["events"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    result = {
        "finished": True,
        "response": str(outcome["response"]),
        "context_tokens": ctx,
        "iterations": outcome["iterations"],
        "usage": outcome["usage"],
        "trace": trace_file.name,
    }
    tmp = response_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result), encoding="utf-8")
    os.replace(tmp, response_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
