"""Function schemas and phase-scoped dispatch. No provider-hosted tools."""

from __future__ import annotations

import json
from typing import Any

import taskbridge

from .config import HarnessConfig
from .ledger import FIELDS, EngineeringLedger
from .mcp_client import MCPCatalog
from .protocol_client import ProtocolClient, clip

TEXT = {"type": "string"}
INT = {"type": "integer"}
BOOL = {"type": "boolean"}
STRINGS = {"type": "array", "items": TEXT}
WRITE_PHASES = {"FAST_PATH", "EXECUTE", "REPAIR", "OPTIMIZE"}


def function(name: str, description: str, properties: dict, *required: str) -> dict:
    parameters = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = list(required)
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": parameters,
    }}


def _ledger_schema() -> dict:
    props = {
        "task_summary": TEXT, "domain_tags": STRINGS, "decisions": STRINGS,
        "open_risks": STRINGS, "resolved_risks": STRINGS,
        "files_index": {"type": "object", "description": "Map file path to short summary"},
    }
    for section, fields in FIELDS.items():
        row = {}
        for name in fields:
            if name in {"verified_exists", "plateaued", "is_assumption"}:
                row[name] = BOOL
            elif name.endswith("_value"):
                row[name] = {"type": "number"}
            elif name == "size_bytes":
                row[name] = INT
            elif name == "status":
                row[name] = {"type": "string", "enum": ["pending", "pass", "fail", "unverified"]}
            elif name == "direction":
                row[name] = {"type": "string", "enum": ["min", "max"]}
            else:
                row[name] = TEXT
        props[section] = {"type": "array", "items": {
            "type": "object", "properties": row, "required": [fields[0]],
        }}
    return function(
        "update_ledger", "Merge only changed records. New checks need description. Pass needs "
        "evidence. New metrics need direction. Include units and rationale. Use absolute paths.",
        props,
    )


BUILTINS = [
    function("read_file", "Read task text. Optional inclusive line range starting at 1.",
             {"path": TEXT, "start_line": INT, "end_line": INT}, "path"),
    function("verify_deliverables", "Inspect regular files, hashes and format-specific checks. "
             "Supply individual paths, not directories.", {"paths": STRINGS}, "paths"),
    function("calculate", "Run read-only Python. Use print, loops, comprehensions, basic builtins, "
             "math, statistics, read_text(path), csv_rows(path) as dicts, json_file(path), "
             "xlsx_rows(path,sheet,start=1,end=None,formulas=False), zip_names(path), "
             "zip_text(path,member), office_text(path,slide=None) for DOCX or numbered PPTX slide, "
             "pdf_text(path,page=1), text split/strip and dictionary get/items. No imports, "
             "writes or shell.", {"code": TEXT}, "code"),
]
WRITERS = [
    function("bash", "Run Bash in the task workdir. Use Python for calculations. No network.",
             {"command": TEXT, "timeout_sec": INT}, "command"),
    function("write_file", "Write UTF-8 text in the task. Overwrites unless append is true.",
             {"path": TEXT, "content": TEXT, "append": BOOL}, "path", "content"),
    function("edit_file", "Replace an exact unique substring or all matches.",
             {"path": TEXT, "old_text": TEXT, "new_text": TEXT, "replace_all": BOOL},
             "path", "old_text", "new_text"),
]
LEDGER = [
    _ledger_schema(),
    function("read_ledger", "Page through the complete JSON record, offset in characters.",
             {"offset": INT}),
]
LAZY = [
    function("mcp_find", "Search task MCP tools by keyword or name. Get full schemas. "
             "Use a smaller limit for long schemas.", {"query": TEXT, "server": TEXT, "limit": INT},
             "query"),
    function("mcp_call", "Invoke a task MCP tool by server/name with matching JSON arguments.",
             {"tool": TEXT, "arguments": {"type": "object"}}, "tool", "arguments"),
]


class Toolset:
    def __init__(self, config: HarnessConfig, protocol: ProtocolClient,
                 catalog: MCPCatalog, ledger: EngineeringLedger | None):
        self.protocol, self.catalog, self.ledger = protocol, catalog, ledger
        reserved = len(BUILTINS) + len(WRITERS) + (len(LEDGER) if ledger else 0)
        self.direct = catalog.direct_tools(config.direct_mcp_chars, config.max_direct_tools, reserved)

    def schemas(self, phase: str) -> list[dict]:
        if phase == "WRAP_UP":
            return []
        tools = list(BUILTINS)
        if phase in WRITE_PHASES:
            tools += WRITERS
        if self.ledger and phase not in {"VERIFY", "FAST_PATH"}:
            tools += LEDGER
        if self.catalog.tools and phase != "VERIFY":
            if self.direct:
                tools.extend(t for t in self.direct if phase in WRITE_PHASES or
                             self.catalog.tools[self.catalog.aliases[t["function"]["name"]]].read_only)
            else:
                tools.extend(LAZY)
        return tools

    async def invoke(self, phase: str, name: str, args: dict[str, Any]) -> str:
        if name not in {t["function"]["name"] for t in self.schemas(phase)}:
            return "ERROR: unavailable tool for this phase. Use only listed functions."
        try:
            if name == "update_ledger":
                return self.ledger.apply_update(args)
            if name == "read_ledger":
                offset = args.get("offset", 0)
                if type(offset) is not int or offset < 0:
                    raise ValueError("offset must be a nonnegative integer")
                text = json.dumps(self.ledger.to_dict(), ensure_ascii=False)
                return f"offset {offset} of {len(text)}\n" + text[offset:offset + 12000]
            if name == "mcp_find":
                return self.catalog.mcp_find(**args)
            if name == "mcp_call":
                return await self.catalog.mcp_call(**args, read_only=phase not in WRITE_PHASES)
            if name in self.catalog.aliases:
                return await self.catalog.mcp_call(name, args, read_only=phase not in WRITE_PHASES)
            result = await getattr(self.protocol, name)(**args)
            if name == "verify_deliverables":
                report = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
                return ("" if all(r["ok"] for r in result) else "ERROR: audit gaps\n") + report
            return result
        except (ValueError, TypeError, KeyError, OverflowError, SyntaxError, taskbridge.TaskError) as exc:
            return "ERROR: " + clip(str(exc), 1200)
