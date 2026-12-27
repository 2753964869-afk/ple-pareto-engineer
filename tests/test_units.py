"""Checks on real data structures, generated scripts, provider replay and limits."""

import json
import math
import subprocess
import sys
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from harness.budget import BudgetTracker, select_effort
from harness.config import PROFILES, HarnessConfig, get_profile
from harness.context import ContextManager
from harness.domain_skills import build_skill_block, classify_task
from harness.engineering_tools import (
    build_inspect_workspace_script, build_verify_deliverables_script, parse_task_complexity,
)
from harness.ledger import EngineeringLedger, StallDetector
from harness.llm_client import (
    ChatAccumulator, InvalidReply, canonical_arguments, chat_messages, parse_context_error,
    response_input, usage_counts,
)
from harness.mcp_client import MCPCatalog, unique_name
from harness.protocol_client import ProtocolClient, binary, calculation_script


def test_config_defaults_and_environment():
    default = HarnessConfig.from_env({})
    assert default.model_name == "gemini-4-neon"
    assert default.max_fix_rounds == 2 and default.reasoning_effort == "dynamic"
    assert default.max_output_tokens == 65536 and default.cost_budget_usd == 0
    assert default.profile.context_window == 1048576
    assert not default.trace_path and default.max_direct_tools == 96
    assert default.direct_mcp_chars == 32000
    flags = [key for key in default.__slots__ if key.startswith("enable_")]
    assert len(flags) == 7 and all(getattr(default, name) for name in flags)
    override = HarnessConfig.from_env({
        **{key.upper(): "off" for key in flags},
        "MODEL_NAME": "gpt-oss-120b", "COST_BUDGET_USD": "inf",
        "OPENAI_BASE_URL": "http://localhost:9000/v1", "OPENAI_API_KEY": "mock-bearer-value",
        "MAX_FIX_ROUNDS": "-3", "MAX_DIRECT_TOOLS": "9999", "DIRECT_MCP_CHARS": "0",
        "MAX_OUTPUT_TOKENS": "bad", "TRACE_PATH": ".ple_trace.jsonl",
    })
    assert not any(getattr(override, name) for name in flags)
    assert override.base_url.endswith("/v1") and override.api_key == "mock-bearer-value"
    assert override.api_key not in repr(override)
    assert override.cost_budget_usd == 0 and override.max_fix_rounds == 0
    assert override.max_direct_tools == 96 and override.direct_mcp_chars == 0
    assert override.trace_path == ".ple_trace.jsonl"
    assert override.compact_at_tokens == 90_000
    assert override.profile.context_window == 131072
    primary = HarnessConfig.from_env({"OPENAI_API_KEY": "unused", "MODEL_API_KEY": "primary",
                                      "MODEL_BASE_URL": "primary", "OPENAI_BASE_URL": "unused",
                                      "COMPACT_AT_TOKENS": "8000", "MAX_OUTPUT_TOKENS": "200"})
    assert primary.api_key == primary.base_url == "primary"
    assert primary.max_output_tokens == 200 and primary.compact_at_tokens == 8000
    assert get_profile("openai/gpt-6-dev").uses_responses_api
    assert get_profile("anthropic/custom").needs_cache_control
    for name in ("openai-compatible/custom", "gemini/unspecified", "openai/custom"):
        assert not get_profile(name).supported_efforts


@pytest.mark.parametrize("name", list(PROFILES))
def test_effort_limits_across_every_model(name):
    config = HarnessConfig.from_env({"MODEL_NAME": name})
    profile = config.profile
    allowed = profile.supported_efforts or (None,)
    if name.startswith("gemini-4") or name == "gemini-helium":
        assert (profile.context_window, profile.default_max_output) == (1048576, 65536)
    if name in ("gemma-4-26b", "llama-4-maverick"):
        assert allowed == (None,)
    if name in {"gemini-4-argon", "gemini-4-carbon", "gemini-3.8-flash", "gpt-oss-120b"}:
        assert allowed == ("low", "medium", "high")
    if name in {"gemini-4-neon", "gemini-4-hydrogen", "gemini-helium"}:
        assert allowed[-1] == "xhigh"
    if name == "gemini-3.1-pro-preview":
        assert allowed == ("low", "high")
    if name in {"claude-opus-5-5", "glm-5.2"}:
        assert allowed[-1] == "max"
    for phase in ("FAST_PATH", "RECON", "PLAN", "EXECUTE", "REPAIR", "VERIFY", "WRAP_UP"):
        for intent in ("io", "reasoning"):
            for complexity in ("trivial", "standard", "complex"):
                assert select_effort(phase, intent, complexity, 0, profile) in allowed
    for effort in ("dynamic", "minimal", "low", "high", "xhigh", "max", "invalid"):
        tracker = BudgetTracker(replace(config, reasoning_effort=effort, cost_budget_usd=0.01))
        chosen = tracker.select_effort("VERIFY", "reasoning", "complex")
        assert chosen in allowed
        if effort in allowed:
            assert chosen == effort
        tracker.estimated_cost_usd = 0.02
        assert tracker.select_effort("PLAN", "reasoning", "complex") == (
            "low" if profile.supported_efforts else None)
        tracker.estimated_cost_usd = 0
        tracker.deadline = tracker.start + 1
        assert tracker.select_effort("VERIFY", "reasoning", "complex") in {"low", None}


def test_cost_usage_and_phase_budget():
    tracker = BudgetTracker(HarnessConfig.from_env({"COST_BUDGET_USD": "1"}), 3600)
    tracker.record_usage(100_000, 10_000, 40_000, "medium")
    assert tracker.estimated_cost_usd == pytest.approx((60_000*3 + 40_000*0.15 + 10_000*15)/1e6)
    tracker.record_usage(1_000_000, 0, 0, "low")
    assert tracker.tight and tracker.summary()["efforts"] == {"medium": 1, "low": 1}
    with tracker.phase("RECON", 2):
        assert 0 < tracker.remaining() <= 2
    assert tracker.remaining() > 3500
    assert tracker.phase_caps["RECON"] == 2
    assert usage_counts({"prompt_tokens": 2**55, "completion_tokens": -10,
                         "cache_read_tokens": -2}) == (2**53 - 1, 0, 0)
    assert usage_counts({"input_tokens": 30, "output_tokens": 15,
                         "input_tokens_details": {"cached_tokens": 80}}) == (30, 15, 30)


def test_ledger_transactional_merge():
    ledger = EngineeringLedger()
    result = ledger.apply_update({
        "task_summary": "Evaluate load",
        "domain_tags": ["structural"],
        "deliverables": [{"path": "/app/out.csv", "notes": "required"}],
        "hard_constraints": {"capacity": {"description": "Allowable stress", "unit": "MPa",
                                          "source_ref": "spec p.2", "limit_expr": "stress <= 40"}},
        "parameters": {"span": {"value": 12, "unit": "m", "source_ref": "drawing"}},
        "files_index": {"input.csv": "point coordinates"},
        "objectives": [{"metric_name": "mass", "direction": "min", "current_value": 12}],
        "soft_constraints": {"clearance": {"direction": "max", "current_value": 1}},
        "open_risks": ["unconfirmed version"],
        "decisions": [{"decision": "Use SI", "rationale": "source basis"}],
    })
    assert not result.startswith("ERROR")
    assert ledger.hard_constraint_stats()["pending"] == 1
    assert ledger.unresolved_hard_constraints()[0]["id"] == "capacity"
    assert ledger.deliverables["/app/out.csv"]["format"] == "csv"
    before = ledger.to_dict()
    for bad in ({"other": 1}, {"hard_constraints": [{"id": "capacity", "status": "pass"}]},
                {"parameters": {"invalid": {"value": float("nan")}}},
                {"objectives": [{"metric_name": "x", "direction": "bad"}]},
                {"hard_constraints": {"capacity": {"status": "mostly"}}},
                {"deliverables": [{"path": "/out", "verified_exists": "yes"}]},
                {"files_index": {"a": "\0"}}, {"parameters": {"span": False}}):
        assert ledger.apply_update({"task_summary": "partial", **bad}).startswith("ERROR")
        assert ledger.to_dict() == before
    ledger.apply_update({"hard_constraints": {"capacity": {"status": "pass", "evidence": "38 MPa"}},
                         "objectives": {"mass": {"current_value": 13}},
                         "soft_constraints": {"clearance": {"current_value": 5}},
                         "resolved_risks": ["unconfirmed version"]})
    assert ledger.objectives["mass"]["best_value"] == 12
    assert ledger.soft_constraints["clearance"]["best_value"] == 5
    assert not ledger.unresolved_hard_constraints() and not ledger.open_risks
    assert "38 MPa" in ledger.render_markdown() and "span" in ledger.render_markdown()
    assert len(ledger.render_markdown(110)) <= 110
    ledger.apply_update({"hard_constraints": {"capacity": {"limit_expr": "stress <= 30"}}})
    assert ledger.hard_constraint_stats()["unverified"] == 1
    assert before["hard_constraints"]["capacity"]["status"] == "pending"


def test_stall_detection_and_cooldown():
    detector = StallDetector()
    assert not detector.observe("bash", {"a": 1, "b": 2}, "ERROR: code 1")
    assert "failure" in detector.observe("bash", {"b": 2, "a": 1}, "ERROR: code 2")
    assert not detector.observe("bash", {"a": 1, "b": 2}, "ERROR: code 2")
    detector = StallDetector()
    for x in "ababa":
        assert not detector.observe("edit_file", {"value": x}, "ok")
    assert "cycle" in detector.observe("edit_file", {"value": "b"}, "ok")
    detector = StallDetector()
    for x in range(20):
        assert not detector.observe("read_file", {"line": x}, "ok")


def test_discipline_injection():
    tags = classify_task("Review a structural frame, soil bearing capacity, balanced 3-phase feeder, "
                         "pump head, NPV, fire CFD, MCP inbox. Minimize cost.", [".ifc", ".dxf"])
    assert set(tags) == {"structural", "civil_geotech", "electrical", "mechanical_hvac",
                         "mep_bim_ifc", "cad_dxf", "cost_lcc", "fire_cfd", "specs_memo",
                         "mcp_world", "optimization"}
    block = build_skill_block(tags)
    assert len(block) <= 2400 and "sqrt(3)" in block and "LRFD" in block
    assert all(x in block for x in ("IFC4", "DXF", "ZIP", "NPV", "#REF!", "nested", "SI"))
    assert len(build_skill_block(tags, 200)) <= 200
    assert "electrical" in classify_task("Design electrical connections", [])
    assert "structural" not in classify_task("Copy a word", [])


@pytest.mark.parametrize("text", [
    "Write an HVAC cooling design memo to output.txt.",
    "Create submission.zip with a script.", "Optimize the pressure drop.",
    "Write the result of a discounted cost calculation to result.txt.",
    "Create output.txt with code implementing a solver.", "Create solution.py",
    "Write a note with breaker sizing into design.txt", "Check the CAD plan.",
    "Calculate the stress at a beam support. Save to check.txt.", "Create an IFC model.",
    "Write the contents of the Excel workbook to output.txt.", "Write to a.txt and b.txt.",
    "Use a Python solver to save x.txt with solution", "Write an FEA analysis to notes.txt.",
    "Write text into output.txt with 10 kW.", "Return the answer.",
    "Write text with peak moment to response.txt.", "Create a.txt containing mass.",
    "Write a note with estimates to quote.txt.", "Create response.txt with required thickness.",
    "Create answer.txt with the value of the unknown.", "Write the governing limit to a.txt.",
])
def test_fast_path_cannot_swallow_engineering(text):
    assert parse_task_complexity(text, {"files": []}, 0) != "trivial"


def test_fast_path_requires_verified_tiny_workspace():
    prompt = "Write the word requested to output.txt"
    assert parse_task_complexity(prompt, {"files": []}, 0) == "trivial"
    assert parse_task_complexity(prompt, {"files": []}, 1) == "trivial"
    assert parse_task_complexity(prompt, {"files": []}, 260) == "complex"
    for workspace in ({}, {"truncated": True}, {"error": "timeout"}, {"file_count": 2},
                      {"files": [{"path": "big.txt", "size_bytes": 4100}]},
                      {"files": [{"path": "small.pdf", "size_bytes": 1}]}):
        assert parse_task_complexity(prompt, workspace, 0) != "trivial"


def run_probe(script: str, cwd: Path):
    result = subprocess.run([sys.executable, "-I", "-B", "-X", "utf8", "-"],
                            input=script.encode(), cwd=cwd, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr.decode()
    return json.loads(result.stdout)


def test_audit_files_real_probes_preserve_workspace(tmp_path):
    files = {
        "compute.py": "x = 3 * 4", "broken.py": "return 3", "malformed.py": "if (",
        "data.json": '{"size":12}', "invalid.json": '{"area": NaN}', "data.yml": "value: 3\n",
        "values.csv": "case,a,b\nrun,NaN,\nnext,1,2\n", "blank.csv": "",
        "notes.md": "Review TODO by design lead", "description.txt": "readable",
        "markup.xml": "<root>data</root>", "bad.xml": "<open>", "web.html": "<p>OK</p>",
        "bad.pdf": "invalid header", "broken.zip": "invalid", "bad.xlsx": "also invalid",
        "sample.ifc": ("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('ViewDefinition'), '2;1');\n"
                       "FILE_NAME('example','2026-01-01',('a'),('b'),'p','s','');\n"
                       "FILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n#1=IFCCARTESIANPOINT((1.,2.));\n"
                       "ENDSEC;\nEND-ISO-10303-21;\n"),
        "bad.ifc": "ISO-10303-21;\nEND-ISO-10303-21;",
        "bad.dxf": "0\nSECTION\n2\nHEADER\n", "broken.docx": "invalid ZIP",
    }
    for name, body in files.items():
        (tmp_path / name).write_bytes(body.encode())
    with zipfile.ZipFile(tmp_path / "package.zip", "w") as z:
        z.writestr("sub/file.txt", "content")
        z.writestr("sub/nested.zip", b"bytes")
        z.writestr("__MACOSX/empty", b"")
    with zipfile.ZipFile(tmp_path / "unsafe.zip", "w") as z:
        z.writestr("../escape.txt", "never extracted")
    for ext, main, body in [("docx", "word/document.xml", "word/document.xml"),
                            ("pptx", "ppt/presentation.xml", "ppt/slides/slide1.xml")]:
        with zipfile.ZipFile(tmp_path / ("office." + ext), "w") as z:
            z.writestr("[Content_Types].xml", "<Types/>")
            if main != body:
                z.writestr(main, "<root/>")
            z.writestr(body, '<x:root xmlns:x="urn:test"><x:t>Usable text</x:t></x:root>')
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    rows = run_probe(build_verify_deliverables_script([*before, "absent.md", "."]), tmp_path)
    report = {r["path"]: r for r in rows}
    assert len(report) == len(before) + 2
    assert report["compute.py"]["compiled"] and report["data.json"]["parsed"]
    assert report["data.yml"]["parsed"] and report["sample.ifc"]["entity_count"] == 1
    assert report["notes.md"]["placeholders"] == ["TODO"]
    assert report["description.txt"]["word_count"] == 1
    assert report["markup.xml"]["ok"] and report["web.html"]["ok"]
    csv = report["values.csv"]
    assert csv["row_count"] == 2 and csv["header"] == ["case", "a", "b"]
    assert csv["nan_cells"] == csv["empty_cells"] == 1
    archive = report["package.zip"]
    assert archive["crc_ok"] and archive["nested_zips"] == ["sub/nested.zip"]
    assert len(archive["members"]) == 3 and len(archive["warnings"]) == 2
    assert len(archive["sha256"]) == 64
    for ext in ["docx", "pptx"]:
        assert report["office." + ext]["text_sample"] == "Usable text"
    for name in ["broken.py", "malformed.py", "invalid.json", "blank.csv", "broken.zip",
                 "bad.xml", "bad.pdf", "bad.xlsx", "bad.ifc", "bad.dxf", "unsafe.zip",
                 "broken.docx", "absent.md", "."]:
        assert not report[name]["ok"] and report[name]["errors"], name
    assert not report["absent.md"]["exists"]
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


def test_probe_inventory_and_crc(tmp_path):
    path = tmp_path / "corrupt.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("name.txt", "GOOD")
    path.write_bytes(path.read_bytes().replace(b"GOOD", b"FAIL"))
    (tmp_path / "a.TXT").write_bytes(b"x")
    row, = run_probe(build_verify_deliverables_script([str(path)]), tmp_path)
    assert not row["ok"] and "CRC" in str(row["errors"])
    info = run_probe(build_inspect_workspace_script(str(tmp_path), 1), tmp_path)
    assert info["file_count"] == 1 and info["truncated"] and info["extensions"] == {".txt": 1}
    assert "packages" in info and "cli" in info and info["files"][0]["size_bytes"] == 1


def test_readonly_calculator(tmp_path):
    code = ("values = [math.sqrt(x) for x in [4, 9, 16]]\n"
            "assert sum(values) == 9\nprint(statistics.mean(values))")
    assert run_probe(calculation_script(code), tmp_path) == 3
    for unsafe in ("open('sample','w')", "import pathlib", "exit()", "math.__dict__",
                "print.__call__('a')", "exec('1')", "a.b=9", "math = 1",
                   "Path.replace('a', 'b')", "io.open('a','w')", "str.replace('x','x','y')"):
        with pytest.raises(ValueError):
            calculation_script(unsafe)
    assert not list(tmp_path.iterdir())


async def test_protocol_validation_never_emits_bad_frames():
    session = SimpleNamespace(workdir="/app")
    p = ProtocolClient(session, BudgetTracker(HarnessConfig()))
    for value in ("", " ", "\x00", "\ud800", 10):
        with pytest.raises(ValueError):
            await p.read_file(value)
        with pytest.raises(ValueError):
            await p.bash(value)
    with pytest.raises(ValueError):
        await p.write_file("notes.txt", "\udfff")
    with pytest.raises(ValueError):
        await p.edit_file("notes.txt", "", "x")
    with pytest.raises(ValueError):
        await p.read_file("notes.txt", 10, 2)
    assert p.resolve("sub/a.py") == "/app/sub/a.py"
    assert p.resolve("/filesystem/other") == "/filesystem/other"
    assert binary(b"abc\0") and binary(bytes(range(30))) and not binary("µΩ".encode())
    for seconds in (True, math.nan, -math.inf):
        with pytest.raises(ValueError):
            p._timeout(seconds)


async def test_catalog_ranking_and_caching():
    class Client:
        async def call_tool(self, name, arguments):
            return {"isError": True, "content": [{"text": "Bad selection", "type": "text"}]}

    catalog = MCPCatalog(None)
    for n in range(264):
        spec = {"name": f"files_get_{n:03}", "description": "Fetch assets " * 95,
                "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}}}
        catalog.register("drive", Client(), spec)
    catalog.register("sheet", Client(), {"name": "sheetReadCells", "description": "read range"})
    assert not catalog.direct_tools(32000, 96)
    assert len(catalog.directory()) <= 4096
    assert "files_get_" in catalog.directory()
    assert "Fetch assets" not in catalog.directory()
    response = catalog.mcp_find("read cells")
    assert json.loads(response)[0]["tool"] == "sheet/sheetReadCells"
    assert catalog.mcp_find("read cells") is response
    assert json.loads(catalog.mcp_find("files_get_005", "drive", 1))[0]["tool"] == "drive/files_get_005"
    assert json.loads(catalog.mcp_find("files", "sheet")) == []
    assert "isError=true" in await catalog.mcp_call("drive/files_get_002", {})
    assert "read-only" in await catalog.mcp_call("drive/files_get_002", {}, read_only=True)
    names = set()
    for raw in ["a/b", "a.b", "a_b", "web_search", "n"*200, "n"*200]:
        assert len(unique_name(raw, names)) <= 64
    assert len(names) == 6 and "web_search" not in names
    small = MCPCatalog(None)
    small.register("tiny", Client(), {"name": "lookup"})
    assert not small.direct_tools(1, 96)
    assert not small.direct_tools(32000, 96, 96)
    assert len(small.direct_tools(32000, 96)) == 1


def add_group(ctx, i, *, unread=False, n=2):
    calls = [{"id": f"c{i}_{j}", "type": "function",
              "function": {"name": "read_file", "arguments": '{"path":"input.txt"}'},
              "extra_content": {"google": {"thought_signature": f"sig{i}"}}} for j in range(n)]
    ctx.add({"role": "assistant", "content": "", "tool_calls": calls,
             "thinking_blocks": [{"type": "thinking", "signature": "valid", "thinking": "brief"}],
             "_output_items": [{"type": "reasoning", "encrypted_content": "opaque"}]})
    for c in calls:
        ctx.result(c["id"], "data " * 400)
    if not unread:
        ctx.mark_read()


async def test_intact_pairs_unread_provider_fields_and_ledger():
    notes = []

    async def summarize(transcript):
        notes.append(transcript)
        return "Earlier calculation: 5 m, verified with source."

    ledger = EngineeringLedger()
    ledger.apply_update({"hard_constraints": {"H": {"description": "clearance", "unit": "m"}},
                         "deliverables": [{"path": "/app/data.csv"}]})
    ctx = ContextManager(HarnessConfig(compact_at_tokens=1500), "system", "brief", ledger, summarize)
    for i in range(9):
        add_group(ctx, i, unread=i == 8)
    before = ledger.to_dict()
    assert await ctx.compact()
    assert len(notes) == 1 and "encrypted_content" not in notes[0] and "signature" not in notes[0]
    assert ctx.messages[1]["content"] == "brief"
    assert "clearance" in ctx.messages[2]["content"] and "/app/data.csv" in ctx.messages[2]["content"]
    assert ctx.messages[-1]["content"] == "data " * 400
    assert ledger.to_dict() == before
    outstanding = set()
    for msg in ctx.messages:
        if msg["role"] == "assistant":
            assert not outstanding
            outstanding = {c["id"] for c in msg["tool_calls"]}
            assert msg["thinking_blocks"][0]["signature"] == "valid"
            assert msg["tool_calls"][0]["extra_content"]["google"]["thought_signature"]
            assert response_input([msg])[0]["encrypted_content"] == "opaque"
        elif msg["role"] == "tool":
            outstanding.remove(msg["tool_call_id"])
    assert not outstanding
    assert await ctx.compact(force=True)
    assert len(ctx.messages[-1]["content"]) < 2000
    assert len([x for x in ctx.messages if x.get("_ledger")]) == 1


async def test_first_pass_and_learned_limit():
    ctx = ContextManager(HarnessConfig(compact_at_tokens=5800), "system", "brief")
    for i in range(9):
        add_group(ctx, i, n=1)
    assert await ctx.compact()
    assert len(ctx.messages[3]["content"]) < 600
    assert len(ctx.messages[-1]["content"]) == 2000
    assert not await ctx.compact()
    ctx.context_window = 2048
    assert ctx.compact_at() < 2048
    ctx.mark_read(5000)
    assert ctx.tokens() >= 5000


def test_stream_extras_and_call_deltas():
    stream = ChatAccumulator()
    for i, part in enumerate(('{"n":', '12}')):
        delta = {"thinking_blocks": [{"type": "thinking", "thinking": "step "}] if not i
                 else [{"signature": "verified"}],
                 "tool_calls": [{"index": 0, "function": {
                     "arguments": part, "name": ("write_" if not i else "file<|end|>")},
                     "extra_content": {"google": {"thought_signature": str(i)}},
                     **({"id": "call-0", "type": "function"} if not i else {})}]}
        stream.push({"choices": [{"index": 0, "delta": delta,
                                  "finish_reason": "tool_calls" if i else None}]})
    reply = stream.reply()
    assert reply.calls[0]["function"] == {"name": "write_file", "arguments": '{"n":12}'}
    assert reply.calls[0]["extra_content"]["google"]["thought_signature"] == "01"
    assert reply.message["thinking_blocks"][0]["signature"] == "verified"
    for value in ('{"x":NaN}', '{"x":Infinity}', '{"x":1e999}', '[]', '{"x":"\\ud800"}', "null"):
        with pytest.raises(InvalidReply):
            canonical_arguments(value)
    assert canonical_arguments(' { "z":1,"a":2 }') == '{"a":2,"z":1}'


def test_cache_marks_are_ephemeral():
    history = [{"role": "system", "content": "s"}, {"role": "user", "content": "brief"}]
    for n in range(10):
        history.append({"role": "user", "content": str(n)})
        messages = chat_messages(history, True)
        assert json.dumps(messages).count("cache_control") == 3
        assert "cache_control" not in json.dumps(history)
        assert "cache_control" not in json.dumps(chat_messages(history, False))


@pytest.mark.parametrize(("text", "expected"), [
    ("maximum context length is 131,072 tokens, 140000 tokens in the messages", (131072, 140000)),
    ("context window: 8192, prompt tokens: 12000", (8192, 12000)),
    ("prompt is too long: 130000 tokens > 120000 maximum", (120000, 130000)),
])
def test_context_size_parser(text, expected):
    assert parse_context_error(text) == expected


def test_spreadsheet_formulas_caches_and_errors(tmp_path):
    # A minimal, typed OOXML package. Formula cells cover a zero cache, a
    # missing cache and a stored Excel error, without a local Office install.
    office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    package = "http://schemas.openxmlformats.org/package/2006"
    spreadsheet = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    mime = "application/vnd.openxmlformats-officedocument.spreadsheetml"
    with zipfile.ZipFile(tmp_path / "calculations.xlsx", "w") as z:
        z.writestr("[Content_Types].xml", f"""<Types xmlns="{package}/content-types">
            <Default Extension="xml" ContentType="application/xml"/>
            <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
            <Override PartName="/xl/workbook.xml" ContentType="{mime}.sheet.main+xml"/>
            <Override PartName="/xl/worksheets/sheet1.xml" ContentType="{mime}.worksheet+xml"/>
            </Types>""")
        z.writestr("_rels/.rels", f"""<Relationships xmlns="{package}/relationships">
            <Relationship Id="book" Type="{office}/officeDocument" Target="xl/workbook.xml"/>
            </Relationships>""")
        z.writestr("xl/workbook.xml", f"""<workbook xmlns="{spreadsheet}" xmlns:r="{office}">
            <sheets><sheet name="Checks" sheetId="1" r:id="one"/></sheets></workbook>""")
        z.writestr("xl/_rels/workbook.xml.rels", f"""<Relationships xmlns="{package}/relationships">
            <Relationship Id="one" Type="{office}/worksheet" Target="worksheets/sheet1.xml"/>
            </Relationships>""")
        z.writestr("xl/worksheets/sheet1.xml", f"""<worksheet xmlns="{spreadsheet}">
            <sheetData><row r="1"><c r="A1"><f>1-1</f><v>0</v></c>
            <c r="B1"><f>1+2</f></c><c r="C1" t="e"><f>1/0</f><v>#DIV/0!</v></c>
            </row></sheetData></worksheet>""")
    row, = run_probe(build_verify_deliverables_script(["calculations.xlsx"]), tmp_path)
    assert row["sheets"] == ["Checks"] and row["formula_count"] == 3
    assert row["error_cells"] == ["Checks!C1"] and row["formula_error_count"] == 1
    assert row["missing_cached_values"] == 1
    assert not row["ok"] and row["warnings"]


async def test_current_role_survives_summary():
    ctx = ContextManager(HarnessConfig(compact_at_tokens=100), "system", "brief")
    ctx.begin_phase("Perform the current repair")
    for n in range(7):
        add_group(ctx, n)
    assert await ctx.compact()
    assert sum(m.get("_phase", False) for m in ctx.messages) == 1
    assert ctx.phase_instruction in ctx.messages
    assert all("_phase" not in m for m in chat_messages(ctx.messages, False))


def test_terminal_thinking_blocks_cannot_be_changed_by_unsigned_deltas():
    parts = [{"type": "thinking", "thinking": "first", "signature": "one"},
             {"type": "redacted_thinking", "data": "second"},
             {"type": "thinking", "thinking": "unsigned"}]
    stream = ChatAccumulator()
    for part in parts:
        stream.push({"choices": [{"delta": {"thinking_blocks": [part]}}]})
    stream.push({"choices": [{"delta": {"content": "result"}, "finish_reason": "stop"}]})
    assert stream.reply().message["thinking_blocks"] == parts[:2]


def test_constraint_pass_needs_new_evidence_after_failure():
    ledger = EngineeringLedger()
    ledger.apply_update({"hard_constraints": {
        "load": {"description": "load within limit", "status": "fail", "evidence": "over limit"}
    }})
    assert ledger.apply_update({"hard_constraints": {"load": {"status": "pass"}}}).startswith("ERROR")
    assert ledger.hard_constraint_stats()["fail"] == 1
    assert ledger.apply_update({"hard_constraints": {"load": {"id": "other"}}}).startswith("ERROR")


def test_auditor_recomputes_from_office_and_csv(tmp_path):
    with zipfile.ZipFile(tmp_path / "spec.docx", "w") as z:
        z.writestr("word/document.xml", '<d xmlns:w="urn:test"><w:p><w:r><w:t>Area limit 12'
                   '</w:t></w:r></w:p></d>')
    (tmp_path / "schedule.csv").write_bytes(b"width,height\n3,4\n")
    program = calculation_script(
        "row = csv_rows('schedule.csv')[0]\n"
        "limit = int(office_text('spec.docx').strip().split()[-1])\n"
        "print(int(row.get('width')) * int(row.get('height')) - limit)"
    )
    assert run_probe(program, tmp_path) == 0


def test_is_pass_and_merge_empty_id_guard():
    from harness.llm_client import _merge
    from harness.orchestrator import _is_pass

    for ok in ("PASS", "pass", "**PASS**", "PASS.\n", "  `Pass`  "):
        assert _is_pass(ok), ok
    for bad in ("", "PASS WITH GAPS", "1. [HARD] fail", "NOT PASS"):
        assert not _is_pass(bad), bad

    target = {"id": "call_123", "type": "function", "role": "assistant"}
    _merge(target, {"id": "", "type": "", "role": ""})
    assert target == {"id": "call_123", "type": "function", "role": "assistant"}
    _merge(target, {"id": "call_456"})
    assert target["id"] == "call_456"
