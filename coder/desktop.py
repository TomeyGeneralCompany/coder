# Copyright (c) 2026 Tomey General Company, LLC. All rights reserved.
"""Install a Linux application-menu / Desktop shortcut for Coder Studio.

Usage:
    python3 -m coder install-desktop

Requires no sudo, no system service, and no third-party launcher tools.
"""
from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
from pathlib import Path


def install_launcher(home: Path | None = None, checkout: Path | None = None) -> dict[str, str]:
    home = (home or Path.home()).expanduser().resolve()
    checkout = (checkout or Path(__file__).resolve().parent.parent).resolve()
    if not (checkout / "coder" / "server.py").is_file():
        raise ValueError("Coder source checkout is missing")

    bin_dir = home / ".local" / "bin"
    applications = home / ".local" / "share" / "applications"
    bin_dir.mkdir(parents=True, exist_ok=True)
    applications.mkdir(parents=True, exist_ok=True)

    python_bin = shlex.quote(sys.executable)
    wrapper = bin_dir / "coder-local-studio"
    script = (
        "#!/bin/sh\n"
        "set -eu\n"
        'export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"\n'
        f"export PYTHONPATH={shlex.quote(str(checkout))}\n"
        'if command -v curl >/dev/null 2>&1 && '
        'curl --silent --fail --max-time 1 http://127.0.0.1:8765/health >/dev/null; then\n'
        f'  exec {python_bin} -m webbrowser http://127.0.0.1:8765\n'
        "fi\n"
        f"exec {python_bin} -m coder serve --open-browser\n"
    )
    wrapper.write_text(script, encoding="utf-8")
    wrapper.chmod(0o755)

    escaped_exec = str(wrapper).replace('"', '\\"')
    entry = (
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Version=1.0\n"
        "Name=Coder\n"
        "GenericName=Tomey General Company Local Coding Studio\n"
        "Comment=Local sandboxed software development with Qwen3:4b\n"
        f'Exec="{escaped_exec}"\n'
        "Icon=applications-development\n"
        "Terminal=false\n"
        "StartupNotify=true\n"
        "Categories=Development;IDE;\n"
        "Keywords=Coder;Tomey;Ollama;Qwen;Git;\n"
    )
    application_entry = applications / "coder-local.desktop"
    application_entry.write_text(entry, encoding="utf-8")
    application_entry.chmod(0o755)

    result = {"launcher": str(application_entry), "command": str(wrapper)}
    desktop = home / "Desktop"
    if desktop.is_dir():
        desktop_entry = desktop / "Coder.desktop"
        desktop_entry.write_text(entry, encoding="utf-8")
        desktop_entry.chmod(0o755)
        result["desktop_icon"] = str(desktop_entry)
        gio = shutil.which("gio")
        if gio:
            subprocess.run(
                [gio, "set", str(desktop_entry), "metadata::trusted", "true"],
                timeout=5,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    return result


def main() -> int:
    details = install_launcher()
    print("Coder launcher installed:")
    for label, value in details.items():
        print(f"  {label}: {value}")
    print("Open Coder from your application menu or desktop shortcut.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
