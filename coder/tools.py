# Copyright (c) 2026 Tomey General Company, LLC. All rights reserved.
"""Proprietary path-jailed tool suite for Tomey General Company Coder.

Provides bounded, non-shell workspace tools for local agent execution:
  - file_editor: view, create, str_replace, insert, delete (strictly confined)
  - search_files: bounded workspace search with glob filtering
  - terminal: single non-shell command execution inside the staged workspace
  - finish: explicit operation completion signal
"""
from __future__ import annotations

import fnmatch
import os
import re
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coder.safety import EXCLUDE, permitted, validate_scope


MAX_VIEW_CHARS = 12_000
MAX_FILE_BYTES = 512_000
MAX_SEARCH_FILE_BYTES = 256_000
MAX_SEARCH_MATCHES = 60
MAX_SEARCH_CHARS = 12_000
MAX_TERMINAL_CHARS = 16_000
MAX_TERMINAL_ARGS = 64
SHELL_OPERATORS = {"|", "||", "&&", ";", ">", ">>", "<", "<<", "&", "`"}


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    output: str
    finished: bool = False
    final_message: str | None = None


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


class WorkspaceToolbox:
    """Confined workspace tools enforcing root jail and optional allowed paths."""

    def __init__(
        self,
        workspace: Path,
        *,
        allowed_paths: list[str] | tuple[str, ...] = (),
        command_timeout: int = 45,
    ) -> None:
        self.workspace = workspace.resolve(strict=True)
        self.allowed_paths: tuple[str, ...] = (
            validate_scope(list(allowed_paths)) if allowed_paths else ()
        )
        self.command_timeout = max(1, int(command_timeout))

    @staticmethod
    def schemas(*, coding: bool) -> list[dict[str, Any]]:
        finish_schema = {
            "type": "function",
            "function": {
                "name": "finish",
                "description": (
                    "Complete the current operation and return your final concise summary "
                    "or requested JSON output."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "message": {
                            "type": "string",
                            "description": "Final response or summary of verified changes.",
                        }
                    },
                    "required": ["message"],
                },
            },
        }
        if not coding:
            return [finish_schema]
        return [
            {
                "type": "function",
                "function": {
                    "name": "file_editor",
                    "description": (
                        "Inspect or edit files inside the staged workspace. "
                        "Commands: view, create, str_replace, insert, delete."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "enum": ["view", "create", "str_replace", "insert", "delete"],
                            },
                            "path": {
                                "type": "string",
                                "description": "Relative or absolute path within the staged workspace.",
                            },
                            "view_range": {
                                "type": "array",
                                "items": {"type": "integer"},
                                "description": "Optional [start_line, end_line] 1-indexed range for view.",
                            },
                            "file_text": {
                                "type": "string",
                                "description": "Full file contents for create.",
                            },
                            "old_str": {
                                "type": "string",
                                "description": "Exact unique text to replace for str_replace.",
                            },
                            "new_str": {
                                "type": "string",
                                "description": "Replacement text for str_replace or inserted text for insert.",
                            },
                            "insert_line": {
                                "type": "integer",
                                "description": "Line number (0-indexed) after which to insert new_str.",
                            },
                        },
                        "required": ["command", "path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_files",
                    "description": "Search workspace source files for a literal string or regex pattern.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Text or regex pattern to find."},
                            "path": {
                                "type": "string",
                                "description": "Optional relative subdirectory or file (default '.').",
                            },
                            "glob": {
                                "type": "string",
                                "description": "Optional filename glob filter such as '*.py'.",
                            },
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "terminal",
                    "description": (
                        "Run a single non-shell command inside the staged workspace "
                        "(for example tests, linters, or inspection commands)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "Single command without shell operators or pipelines.",
                            },
                            "cwd": {
                                "type": "string",
                                "description": "Optional relative working directory inside the workspace.",
                            },
                        },
                        "required": ["command"],
                    },
                },
            },
            finish_schema,
        ]

    def _resolve_path(self, raw_path: str, *, for_write: bool) -> tuple[Path, str]:
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("Path must be a non-empty string")
        candidate = Path(raw_path.strip())
        if not candidate.is_absolute():
            candidate = self.workspace / candidate
        resolved = candidate.resolve(strict=False)
        if resolved != self.workspace and not resolved.is_relative_to(self.workspace):
            raise PermissionError(f"Path escapes workspace: {raw_path}")
        if candidate.is_symlink():
            raise PermissionError(f"Symbolic links are not permitted: {raw_path}")
        cur = candidate.parent
        while cur != cur.parent and cur.is_relative_to(self.workspace):
            if cur.is_symlink():
                raise PermissionError(f"Symbolic directory is not permitted: {raw_path}")
            if cur == self.workspace:
                break
            cur = cur.parent
        relative = resolved.relative_to(self.workspace).as_posix()
        if relative != "." and any(part in EXCLUDE for part in Path(relative).parts):
            raise PermissionError(f"Excluded path cannot be accessed: {relative}")
        if for_write:
            if relative == ".":
                raise PermissionError("Cannot modify workspace root directly")
            if self.allowed_paths and not permitted(relative, self.allowed_paths):
                raise PermissionError(f"Path is outside authorized scope: {relative}")
        return resolved, relative

    def execute(self, name: str, arguments: dict[str, Any], *, coding: bool) -> ToolResult:
        if not isinstance(arguments, dict):
            return ToolResult(ok=False, output="Error: tool arguments must be a JSON object")
        if name == "finish":
            message = str(arguments.get("message", "")).strip()
            if not message:
                return ToolResult(ok=False, output="Error: finish requires a non-empty message")
            return ToolResult(ok=True, output="Operation finished.", finished=True, final_message=message)
        if not coding:
            return ToolResult(ok=False, output=f"Error: tool {name!r} is not available in planning mode")
        try:
            if name == "file_editor":
                return self._file_editor(arguments)
            if name == "search_files":
                return self._search_files(arguments)
            if name == "terminal":
                return self._terminal(arguments)
            return ToolResult(ok=False, output=f"Error: unknown tool {name!r}")
        except (OSError, ValueError, PermissionError, re.error) as exc:
            return ToolResult(ok=False, output=f"Error: {exc}")

    def _file_editor(self, args: dict[str, Any]) -> ToolResult:
        command = str(args.get("command", "")).strip()
        raw_path = args.get("path")
        if not isinstance(raw_path, str):
            return ToolResult(ok=False, output="Error: file_editor requires 'path'")

        if command == "view":
            target, relative = self._resolve_path(raw_path, for_write=False)
            if target.is_dir():
                entries = sorted(
                    p.name + ("/" if p.is_dir() else "")
                    for p in target.iterdir()
                    if p.name not in EXCLUDE
                )
                listing = "\n".join(entries[:200]) if entries else "(empty directory)"
                return ToolResult(ok=True, output=f"Directory {relative}:\n{listing}")
            if not target.is_file():
                return ToolResult(ok=False, output=f"Error: file not found: {relative}")
            if target.stat().st_size > MAX_FILE_BYTES:
                return ToolResult(ok=False, output=f"Error: file exceeds {MAX_FILE_BYTES} bytes: {relative}")
            lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
            start, end = 1, len(lines)
            view_range = args.get("view_range")
            if isinstance(view_range, list) and len(view_range) == 2:
                start = max(1, int(view_range[0]))
                end_req = int(view_range[1])
                end = len(lines) if end_req < 0 else min(len(lines), end_req)
                if start > end and lines:
                    return ToolResult(ok=False, output="Error: invalid view_range")
            numbered = [f"{i:4d}: {lines[i - 1]}" for i in range(start, end + 1)]
            body = "\n".join(numbered) if numbered else "(empty file)"
            return ToolResult(ok=True, output=_clip(f"File {relative}:\n{body}", MAX_VIEW_CHARS))

        if command == "create":
            target, relative = self._resolve_path(raw_path, for_write=True)
            content = args.get("file_text")
            if not isinstance(content, str):
                return ToolResult(ok=False, output="Error: create requires string 'file_text'")
            if len(content.encode("utf-8")) > MAX_FILE_BYTES:
                return ToolResult(ok=False, output="Error: file_text exceeds size limit")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return ToolResult(ok=True, output=f"Created {relative} ({len(content)} chars)")

        if command == "str_replace":
            target, relative = self._resolve_path(raw_path, for_write=True)
            if not target.is_file():
                return ToolResult(ok=False, output=f"Error: file not found: {relative}")
            old_str = args.get("old_str")
            new_str = args.get("new_str", "")
            if not isinstance(old_str, str) or not old_str:
                return ToolResult(ok=False, output="Error: str_replace requires non-empty 'old_str'")
            if not isinstance(new_str, str):
                return ToolResult(ok=False, output="Error: str_replace requires string 'new_str'")
            original = target.read_text(encoding="utf-8")
            occurrences = original.count(old_str)
            if occurrences == 0:
                return ToolResult(ok=False, output=f"Error: old_str not found in {relative}")
            if occurrences > 1:
                return ToolResult(
                    ok=False,
                    output=f"Error: old_str matched {occurrences} times in {relative}; provide more context",
                )
            updated = original.replace(old_str, new_str, 1)
            target.write_text(updated, encoding="utf-8")
            return ToolResult(ok=True, output=f"Replaced text in {relative}")

        if command == "insert":
            target, relative = self._resolve_path(raw_path, for_write=True)
            if not target.is_file():
                return ToolResult(ok=False, output=f"Error: file not found: {relative}")
            insert_line = args.get("insert_line")
            new_str = args.get("new_str")
            if not isinstance(insert_line, int) or not isinstance(new_str, str):
                return ToolResult(ok=False, output="Error: insert requires integer 'insert_line' and string 'new_str'")
            lines = target.read_text(encoding="utf-8").splitlines(keepends=True)
            if not 0 <= insert_line <= len(lines):
                return ToolResult(ok=False, output=f"Error: insert_line {insert_line} out of range (0..{len(lines)})")
            insertion = new_str if new_str.endswith("\n") else new_str + "\n"
            lines.insert(insert_line, insertion)
            target.write_text("".join(lines), encoding="utf-8")
            return ToolResult(ok=True, output=f"Inserted text at line {insert_line} in {relative}")

        if command == "delete":
            target, relative = self._resolve_path(raw_path, for_write=True)
            if not target.is_file():
                return ToolResult(ok=False, output=f"Error: file not found: {relative}")
            target.unlink()
            return ToolResult(ok=True, output=f"Deleted {relative}")

        return ToolResult(ok=False, output=f"Error: unsupported file_editor command {command!r}")

    def _search_files(self, args: dict[str, Any]) -> ToolResult:
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(ok=False, output="Error: search_files requires non-empty 'query'")
        base_raw = str(args.get("path") or ".")
        pattern_glob = args.get("glob")
        target, _ = self._resolve_path(base_raw, for_write=False)
        try:
            compiled = re.compile(query)
        except re.error:
            compiled = re.compile(re.escape(query))
        hits: list[str] = []
        files_to_scan: list[Path] = []
        if target.is_file():
            files_to_scan.append(target)
        elif target.is_dir():
            for current, dirs, files in os.walk(target, followlinks=False):
                dirs[:] = sorted(d for d in dirs if d not in EXCLUDE and not d.startswith("."))
                for name in sorted(files):
                    if name in EXCLUDE or name.startswith("."):
                        continue
                    if isinstance(pattern_glob, str) and pattern_glob and not fnmatch.fnmatch(name, pattern_glob):
                        continue
                    files_to_scan.append(Path(current) / name)
        else:
            return ToolResult(ok=False, output=f"Error: path not found: {base_raw}")

        for file_path in files_to_scan:
            if len(hits) >= MAX_SEARCH_MATCHES:
                break
            try:
                if file_path.is_symlink() or file_path.stat().st_size > MAX_SEARCH_FILE_BYTES:
                    continue
                text = file_path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            rel = file_path.relative_to(self.workspace).as_posix()
            for lineno, line in enumerate(text.splitlines(), 1):
                if compiled.search(line):
                    hits.append(f"{rel}:{lineno}: {line.strip()[:220]}")
                    if len(hits) >= MAX_SEARCH_MATCHES:
                        break
        if not hits:
            return ToolResult(ok=True, output="No matches found.")
        return ToolResult(ok=True, output=_clip("\n".join(hits), MAX_SEARCH_CHARS))

    def _terminal(self, args: dict[str, Any]) -> ToolResult:
        command = args.get("command")
        if not isinstance(command, str) or not command.strip() or len(command) > 4096:
            return ToolResult(ok=False, output="Error: provide a command string up to 4096 chars")
        try:
            argv = shlex.split(command, posix=True)
        except ValueError as exc:
            return ToolResult(ok=False, output=f"Error: invalid command syntax: {exc}")
        if not argv or len(argv) > MAX_TERMINAL_ARGS:
            return ToolResult(ok=False, output="Error: invalid number of command arguments")
        if any(token in SHELL_OPERATORS for token in argv) or any(
            "$(" in token or "`" in token for token in argv
        ):
            return ToolResult(
                ok=False,
                output="Error: shell operators, pipelines, and command substitution are not supported",
            )
        cwd_raw = args.get("cwd")
        if cwd_raw:
            cwd, _ = self._resolve_path(str(cwd_raw), for_write=False)
            if not cwd.is_dir():
                return ToolResult(ok=False, output=f"Error: cwd is not a directory: {cwd_raw}")
        else:
            cwd = self.workspace
        try:
            completed = subprocess.run(
                argv,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=self.command_timeout,
                check=False,
            )
            output = completed.stdout.decode("utf-8", errors="replace")
            clipped = _clip(output, MAX_TERMINAL_CHARS)
            return ToolResult(
                ok=completed.returncode == 0,
                output=f"[exit {completed.returncode}]\n{clipped}",
            )
        except subprocess.TimeoutExpired as exc:
            partial = (exc.stdout or b"").decode("utf-8", errors="replace")
            return ToolResult(
                ok=False,
                output=f"[timeout after {self.command_timeout}s]\n{_clip(partial, MAX_TERMINAL_CHARS)}",
            )
        except OSError as exc:
            return ToolResult(ok=False, output=f"Error: cannot start command: {exc}")
