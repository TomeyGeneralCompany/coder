# Copyright (c) 2026 Tomey General Company, LLC. All rights reserved.
"""Unified CLI for Tomey General Company, LLC Coder.

Examples:
  python3 -m coder self-check
  python3 -m coder serve --open-browser
  python3 -m coder install-desktop
  python3 -m coder run --project ~/repo --task "Fix parser" --allow src --test "python3 -m unittest"
  python3 -m coder status --id <job-id>
  python3 -m coder reconcile --id <job-id>
  python3 -m coder resume --id <job-id>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from coder.controller import (
    DEFAULT_STATE_DIR,
    Controller,
    Job,
    JobStore,
    Settings,
    parse_test_command,
    self_check,
)
from coder.desktop import install_launcher
from coder.server import main as serve_main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="coder",
        description="Tomey General Company, LLC proprietary local coding engine",
    )
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    parser.add_argument("--max-context", type=int, default=32768)
    parser.add_argument("--ollama", default="http://127.0.0.1:11434")
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Create and execute a scoped development assignment")
    run_cmd.add_argument("--id", help="Optional stable assignment id")
    run_cmd.add_argument("--project", required=True, type=Path)
    run_cmd.add_argument("--task", required=True)
    run_cmd.add_argument("--test", default="", help="Project verification command (no shell)")
    run_cmd.add_argument("--allow", action="append", default=[], help="Allowed relative path")

    resume_cmd = sub.add_parser("resume", help="Resume an interrupted assignment")
    resume_cmd.add_argument("--id", required=True)

    reconcile_cmd = sub.add_parser("reconcile", help="Explicitly reconcile an interrupted stage")
    reconcile_cmd.add_argument("--id", required=True)

    status_cmd = sub.add_parser("status", help="Read persisted job state without running the model")
    status_cmd.add_argument("--id", required=True)

    serve_cmd = sub.add_parser("serve", help="Start the local loopback Coder Studio web interface")
    serve_cmd.add_argument("--port", type=int, default=8765)
    serve_cmd.add_argument("--open-browser", action="store_true")

    sub.add_parser("install-desktop", help="Install a Linux desktop/application menu launcher")
    sub.add_parser("self-check", help="Check Python, bubblewrap, and local Ollama readiness")

    args = parser.parse_args(argv)

    if args.command == "self-check":
        report = self_check(ollama_url=args.ollama)
        print(json.dumps(report, indent=2))
        return 0 if report["ready"] else 1

    if args.command == "install-desktop":
        details = install_launcher()
        print(json.dumps(details, indent=2))
        return 0

    if args.command == "serve":
        serve_args = [
            "--port", str(args.port),
            "--state-dir", str(args.state_dir),
            "--max-context", str(args.max_context),
            "--ollama", str(args.ollama),
        ]
        if args.open_browser:
            serve_args.append("--open-browser")
        return serve_main(serve_args)

    store = JobStore(args.state_dir)
    if args.command == "status":
        print(json.dumps(vars(store.load(args.id)), indent=2))
        return 0

    settings = Settings(ollama_url=args.ollama, max_context=args.max_context)
    controller = Controller(settings, store)

    if args.command == "reconcile":
        try:
            job = controller.reconcile(args.id)
        except (ValueError, RuntimeError, OSError) as exc:
            print(json.dumps({"id": args.id, "error": str(exc)}))
            return 2
        print(json.dumps({"id": args.id, "stage": job.stage, "reconciled": True}))
        return 0

    if args.command == "run":
        project = args.project.expanduser().resolve()
        identifier = args.id or hashlib.sha256(
            (str(project) + "\n" + args.task).encode("utf-8")
        ).hexdigest()[:16]
        if store.path(identifier).exists():
            parser.error(
                f"Assignment {identifier} already exists. Use 'resume --id {identifier}'."
            )
        job = Job(
            project=str(project),
            objective=args.task,
            allowed_paths=args.allow,
            test_command=parse_test_command(args.test) if args.test else [],
        )
        store.save(identifier, job)
    else:
        identifier = args.id

    try:
        result = controller.run(identifier, resume=args.command == "resume")
    except (RuntimeError, ValueError, OSError, ConnectionError) as exc:
        print(json.dumps({
            "id": identifier,
            "status": "interrupted",
            "error": str(exc),
        }, indent=2))
        return 2

    print(json.dumps({
        "id": identifier,
        "stage": result.stage,
        "verification": result.verification,
        "attempts": result.attempts,
        "state_file": str(store.path(identifier)),
    }, indent=2))
    return (
        0
        if result.stage == "complete" and result.verification.get("status") == "passed"
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
