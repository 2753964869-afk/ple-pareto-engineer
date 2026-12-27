"""Release gates. Use the audited kit read-only, without importing Docker code."""

import ast
import hashlib
import pathlib
import re
import shlex
import time
from types import SimpleNamespace

import pytest
import yaml

from harness.config import PROFILES, get_profile
from harness.llm_client import HOSTED, validate_tools
from harness.tools import BUILTINS, LAZY, LEDGER, WRITERS
from tests.conftest import KIT, ROOT


def source_files():
    ignored = {".git", ".work", "__pycache__", ".pytest_cache", ".venv", ".mypy_cache",
               ".ruff_cache"}
    for base, dirs, files in ROOT.walk():
        dirs[:] = [d for d in dirs if d not in ignored]
        for name in files:
            path = base / name
            if path.suffix != ".pyc":
                yield path


def scanners():
    """Load only exact pure file checks. kit.check imports POSIX fcntl on Windows."""
    import kit.spec as spec

    path = KIT / "kit" / "check.py"
    tree = ast.parse(path.read_bytes(), filename=str(path))
    constants = {"KEY_RE", "KEY_SCAN_CHUNK", "KEY_OVERLAP", "KEY_CONTEXT"}
    functions = {"_generated", "key_lines", "crlf_scripts"}
    nodes = [node for node in tree.body if (
        isinstance(node, ast.FunctionDef) and node.name in functions or
        isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in constants
    )]
    scope = dict(pathlib=pathlib, re=re, shlex=shlex, time=time, spec=spec)
    exec(compile(ast.Module(nodes, type_ignores=[]), str(path), "exec"), scope)
    return SimpleNamespace(**{k: scope[k] for k in functions | constants})


@pytest.mark.skipif(not KIT.exists(), reason="sibling evaluation kit absent")
def test_kit_spec_and_actual_scanners():
    from kit import models, spec

    entry = spec.load(ROOT)
    assert entry.name == "ple-pareto-engineer"
    assert entry.model.api == "google-cloud/gemini-4-neon"
    assert not spec.local_only(entry.model)
    assert not set(entry.env) & spec.RESERVED
    assert set(PROFILES) == set(models.GOOGLE_CLOUD)
    checks = scanners()
    assert checks.crlf_scripts(entry, ROOT) == []
    deadline = time.monotonic() + 120
    for path in source_files():
        assert checks.key_lines(path, deadline) == [], path
        assert not checks.KEY_RE.search(path.read_bytes()), path


def test_submission_contract():
    text = (ROOT / "submission.yaml").read_bytes()
    assert len(text) <= 16 * 1024
    entry = yaml.safe_load(text)
    assert set(entry) == {"name", "model_api", "install", "serve", "env"}
    assert entry["name"] == "ple-pareto-engineer"
    assert entry["model_api"] == "google-cloud/gemini-4-neon"
    assert entry["serve"] == "/opt/harness/venv/bin/python {src}/serve.py"
    assert entry["install"] == ("uv venv --python 3.12 /opt/harness/venv && uv pip install "
                                "--python /opt/harness/venv/bin/python -r {src}/requirements.txt")
    assert all(isinstance(v, str) for v in entry["env"].values())
    assert all(k.startswith("ENABLE_") or k in {"REASONING_EFFORT", "MAX_FIX_ROUNDS",
               "DIRECT_MCP_CHARS", "MAX_DIRECT_TOOLS", "COST_BUDGET_USD"} for k in entry["env"])
    assert (ROOT / "requirements.txt").read_text().splitlines() == [
        "openai==3.76.1", "websockets==15.0.1",
    ]


def test_no_secrets_or_crlf_and_preserved_inputs():
    # Stronger than the kit's generated-key heuristic. Match even one-case bodies.
    pattern = re.compile(
        rb"(?:sk-(?:ant-|proj-)?|AIza|gh[pousr]_|hf_|xox[baprs]-)[A-Za-z0-9_-]{20,}"
        rb"|-----BEGIN [A-Z ]{0,64}PRIVATE" rb" KEY-----"
    )
    for path in source_files():
        assert not path.is_symlink(), path
        data = path.read_bytes()
        assert not pattern.search(data), path
        if b"\0" not in data:
            assert b"\r" not in data, path
    assert (ROOT / ".gitattributes").read_text().strip() == "* text=auto eol=lf"
    ignores = set((ROOT / ".gitignore").read_text().splitlines())
    assert {"__pycache__/", ".pytest_cache/", "*.pyc", ".env", "*.env", "runs/",
            ".ple_trace*"} <= ignores
    assert not any("artifacts" in rule for rule in ignores)
    for name, digest in {
        "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        "taskbridge.py": "2f15766091ff1be44d58128d690177c7756c75e06650a46f706533e6b31b12a6",
    }.items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest


def test_profiles_and_tool_surface():
    assert len(PROFILES) == 12
    for name, profile in PROFILES.items():
        assert get_profile("google-cloud/" + name) == profile
        assert 0 < profile.compact_at_tokens < profile.context_window
        assert 0 < profile.default_max_output < profile.context_window
        assert profile.default_effort in profile.supported_efforts or not profile.supported_efforts
    validate_tools(BUILTINS + WRITERS + LEDGER + LAZY)
    for name in HOSTED:
        with pytest.raises(ValueError):
            validate_tools([{"type": "function", "function": {"name": name}}])
        with pytest.raises(ValueError):
            validate_tools([{"type": name}])


def test_no_benchmark_ids_in_runtime():
    runtime = "\n".join(path.read_text(encoding="utf-8")
                        for path in (ROOT / "harness").glob("*.py"))
    if KIT.exists():
        data = yaml.safe_load((KIT / "eval/dev_set.yaml").read_bytes())
        assert all(row["id"] not in runtime for row in data["tasks"])
    assert not re.search(r"\b(?:task[_-]?\d{2,}|seed\d{3,})\b", runtime, re.I)
