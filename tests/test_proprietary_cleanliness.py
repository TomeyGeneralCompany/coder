# Copyright (c) 2026 Tomey General Company, LLC. All rights reserved.
"""Audit ensuring Coder is 100% proprietary Tomey General Company, LLC stdlib code."""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
CODER_DIR = REPO_ROOT / "coder"
FORBIDDEN_TOKENS = (
    "openhands",
    "litellm",
    "all-hands",
    "openai.com",
    "anthropic.com",
    "generativelanguage.googleapis.com",
)


class ProprietaryCleanlinessTests(unittest.TestCase):
    def test_no_upstream_sdk_archive_or_directory_remains(self):
        self.assertFalse((REPO_ROOT / "software-agent-sdk-main").exists())
        self.assertFalse((REPO_ROOT / "software-agent-sdk-main.zip").exists())
        self.assertEqual(list(REPO_ROOT.glob("*.zip")), [])

    def test_proprietary_license_and_copyright_headers(self):
        license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Tomey General Company, LLC", license_text)
        self.assertIn("All rights reserved", license_text)
        for py_file in sorted(CODER_DIR.glob("*.py")):
            first_line = py_file.read_text(encoding="utf-8").splitlines()[0]
            self.assertIn(
                "Tomey General Company, LLC",
                first_line,
                f"Missing copyright header in {py_file.name}",
            )

    def test_runtime_uses_only_python_stdlib_and_coder_modules(self):
        allowed_roots = set(sys.stdlib_module_names) | {"coder", "__future__"}
        for py_file in sorted(CODER_DIR.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(top, allowed_roots, f"Non-stdlib import {top!r} in {py_file.name}")
                elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    top = node.module.split(".")[0]
                    self.assertIn(top, allowed_roots, f"Non-stdlib import {top!r} in {py_file.name}")

    def test_zero_third_party_or_cloud_references_in_runtime(self):
        for asset in sorted(CODER_DIR.iterdir()):
            if asset.is_file() and asset.suffix in {".py", ".html"}:
                lower = asset.read_text(encoding="utf-8").lower()
                for token in FORBIDDEN_TOKENS:
                    self.assertNotIn(token, lower, f"Forbidden token {token!r} found in {asset.name}")
                if asset.suffix == ".html":
                    self.assertNotIn("innerhtml", lower, "Avoid innerHTML in index.html")


if __name__ == "__main__":
    unittest.main()
