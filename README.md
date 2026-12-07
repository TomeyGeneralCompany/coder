# Coder

**Copyright (c) 2026 Tomey General Company, LLC. All rights reserved.**

Proprietary, zero-dependency, local-only autonomous coding engine built entirely
with Python 3.11+ standard library modules.

## Guarantees

- **100% Tomey General Company, LLC code**: zero third-party SDKs, zero cloud
  model adapters, zero telemetry, zero external Python runtime dependencies.
- **Loopback-only local inference**: talks exclusively to Ollama's native
  `/api/chat`, `/api/tags`, and `/api/show` endpoints on `http://127.0.0.1:<port>`
  using local `qwen3:4b`.
- **Fail-closed OS sandbox**: every coding and planning worker executes inside
  `bubblewrap` (`bwrap`) with `--ro-bind / /`, `--unshare-user`, `--unshare-pid`,
  and `--clearenv`. Only the disposable staging workspace, conversation trace
  directory, and result folder are writable.
- **Explicit path scope & atomic promotion**: edits occur in a staged copy of
  the target project, rejecting symlinks, path traversal, out-of-scope edits,
  and external file conflicts before atomic promotion.
- **Mandatory real verification**: an assignment can only reach `complete` after
  every planned operation executes and the real project test command exits `0`.
- **Durable checkpoints & reconciliation**: state persists atomically to disk
  under an OS file lock. Interrupted in-flight operations are never silently
  replayed; they require explicit inspection and `reconcile`.

## Quick Start

Verify local readiness (Python, `bubblewrap`, loopback Ollama, `qwen3:4b`):

```bash
python3 -m coder self-check
```

Launch the local browser studio on `http://127.0.0.1:8765`:

```bash
python3 -m coder serve --open-browser
```

Install a Linux application menu / Desktop shortcut (no sudo required):

```bash
python3 -m coder install-desktop
```

Run a scoped development assignment from the CLI:

```bash
python3 -m coder run \
  --project /path/to/repo \
  --task "Fix the parser edge case" \
  --allow src --allow tests \
  --test "python3 -m unittest discover -s tests -v"
```

Inspect, reconcile, or resume an assignment:

```bash
python3 -m coder status --id <job-id>
python3 -m coder reconcile --id <job-id>
python3 -m coder resume --id <job-id>
```

## Programmatic Integration

```python
from pathlib import Path
from coder import Controller, Job, JobStore, Settings, run_assignment

result = run_assignment(
    project=Path("/path/to/repo"),
    objective="Repair the failing regression in src/module.py",
    allowed_paths=["src", "tests"],
    test_command=["python3", "-m", "unittest", "discover", "-s", "tests"],
)
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
