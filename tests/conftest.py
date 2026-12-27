"""Keep temporary test files local, including on Windows."""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".work"
LOCAL.mkdir(exist_ok=True)
sys.dont_write_bytecode = True
KIT = ROOT.parent / "ple-kit"
if KIT.is_dir():
    sys.path.insert(0, str(KIT))


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch):
    for key in list(os.environ):
        if key.upper().startswith(("OPENAI_", "MODEL_", "ENABLE_", "ANTHROPIC_", "GEMINI_")) or key in {
            "TRACE_PATH", "MAX_OUTPUT_TOKENS", "COMPACT_AT_TOKENS", "COST_BUDGET_USD",
            "DIRECT_MCP_CHARS", "MAX_DIRECT_TOOLS", "REASONING_EFFORT", "MAX_FIX_ROUNDS",
        }:
            monkeypatch.delenv(key)
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1")
    monkeypatch.setenv("MPLCONFIGDIR", str(LOCAL / "mpl"))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
