# Copyright (c) 2026 Tomey General Company, LLC. All rights reserved.
"""Coder: proprietary local-only sandboxed coding engine by Tomey General Company, LLC."""
from __future__ import annotations

from coder.controller import (
    DEFAULT_STATE_DIR,
    ContextAllocator,
    Controller,
    Job,
    JobStore,
    Settings,
    parse_test_command,
    run_assignment,
    self_check,
)
from coder.ollama import (
    MODEL,
    NativeChatDelta,
    NativeChatResponse,
    NativeOllamaClient,
    NativeToolCall,
    NativeUsage,
    OllamaConnectionError,
    OllamaContextError,
    OllamaError,
    OllamaModelNotFoundError,
    OllamaResponseError,
    OllamaTimeoutError,
    require_loopback,
)
from coder.safety import StagedWorkspace, permitted, validate_scope
from coder.tools import ToolResult, WorkspaceToolbox

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "DEFAULT_STATE_DIR",
    "MODEL",
    "ContextAllocator",
    "Controller",
    "Job",
    "JobStore",
    "NativeChatDelta",
    "NativeChatResponse",
    "NativeOllamaClient",
    "NativeToolCall",
    "NativeUsage",
    "OllamaConnectionError",
    "OllamaContextError",
    "OllamaError",
    "OllamaModelNotFoundError",
    "OllamaResponseError",
    "OllamaTimeoutError",
    "Settings",
    "StagedWorkspace",
    "ToolResult",
    "WorkspaceToolbox",
    "parse_test_command",
    "permitted",
    "require_loopback",
    "run_assignment",
    "self_check",
    "validate_scope",
]
