"""Bounded, task-side tools. All file operations use the evaluator's container."""

from __future__ import annotations

import ast
import asyncio
import difflib
import json
import math
import posixpath
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import taskbridge

from .budget import BudgetTracker
from .engineering_tools import build_inspect_workspace_script, build_verify_deliverables_script

T = TypeVar("T")


def clean_text(value: str, name: str, *, empty: bool = False) -> str:
    if not isinstance(value, str) or (not empty and not value.strip()) or "\0" in value:
        raise ValueError(f"{name} must be clean text" + ("" if empty else " (non-empty)"))
    value.encode("utf-8")
    return value


def clip(text: str, limit: int = 24_000) -> str:
    if len(text) <= limit:
        return text
    note = f"\n[Clipped from {len(text)} chars. Narrow the request or read by line.]\n"
    end = limit // 5
    return text[:limit - end - len(note)] + note + text[-end:]


def binary(data: bytes) -> bool:
    sample = data[:8192]
    return b"\0" in sample or sum(c < 9 or 13 < c < 32 for c in sample) > len(sample) / 20


def python_command(source: str) -> str:
    # Quoted delimiter and repr-encoded dynamic inputs prevent shell interpolation.
    marker = "PLE_READ_ONLY_PY"
    while marker in source.splitlines():
        marker += "_"
    return f"python3 -I -B - <<'{marker}'\n{source}\n{marker}"


# Read-only phases can recompute checks with arithmetic, loops and selected
# readers. No free-form shell, imports, arbitrary attribute traversal or writes.
_CALC_PRELUDE = r"""
import csv, io, json, math, statistics, zipfile
from pathlib import Path

def read_text(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        data = f.read(8_000_001)
    if len(data) > 8_000_000:
        raise ValueError("input over 8M characters, use a narrower source")
    return data

def csv_rows(path):
    return list(csv.DictReader(io.StringIO(read_text(path))))

def json_file(path):
    return json.loads(read_text(path))

def zip_names(path):
    with zipfile.ZipFile(path) as z:
        return z.namelist()

def zip_text(path, member):
    with zipfile.ZipFile(path) as z:
        if z.getinfo(member).file_size > 8_000_000:
            raise ValueError("large member")
        return z.read(member).decode("utf-8-sig")

def office_text(path, slide=None):
    from xml.etree import ElementTree as ET
    member = "word/document.xml" if slide is None else f"ppt/slides/slide{int(slide)}.xml"
    root = ET.fromstring(zip_text(path, member))
    return "\n".join(" ".join(t.text or "" for t in p.findall(".//{*}t"))
                     for p in root.findall(".//{*}p"))

def pdf_text(path, page=1):
    try:
        from pypdf import PdfReader
    except ImportError:
        from PyPDF2 import PdfReader
    if page < 1:
        raise ValueError("pages start at 1")
    return PdfReader(str(path)).pages[page - 1].extract_text() or ""

def xlsx_rows(path, sheet, start=1, end=None, formulas=False):
    import openpyxl
    book = openpyxl.load_workbook(path, read_only=True, data_only=not formulas)
    try:
        rows = []
        count = 0
        for row in book[sheet].iter_rows(min_row=start, max_row=end, values_only=True):
            count += len(row)
            if count > 300000:
                raise ValueError("large worksheet: choose a narrower row range")
            rows.append(row)
        return rows
    finally:
        book.close()
"""
_CALC_NAMES = frozenset(
    "abs all any bool dict enumerate float int len list max min print range reversed round "
    "set sorted str sum tuple zip read_text csv_rows json_file xlsx_rows zip_names zip_text "
    "office_text pdf_text".split()
)
_READ_METHODS = frozenset(
    "get items keys values count index split splitlines strip rstrip lstrip lower upper "
    "startswith endswith join".split()
)
_CALC_NODES = (
    ast.Module, ast.Assign, ast.AugAssign, ast.Expr, ast.Call, ast.Name, ast.Constant,
    ast.Load, ast.Store, ast.Attribute, ast.keyword, ast.Subscript, ast.Slice,
    ast.BinOp, ast.operator, ast.UnaryOp, ast.unaryop, ast.BoolOp, ast.boolop,
    ast.Compare, ast.cmpop, ast.If, ast.IfExp, ast.For, ast.Break, ast.Continue,
    ast.Tuple, ast.List, ast.Set, ast.Dict, ast.ListComp, ast.DictComp, ast.SetComp,
    ast.GeneratorExp, ast.comprehension, ast.JoinedStr, ast.FormattedValue, ast.Assert,
)


def calculation_script(code: str) -> str:
    tree = ast.parse(clean_text(code, "code"))
    for node in ast.walk(tree):
        if not isinstance(node, _CALC_NODES):
            raise ValueError(f"{type(node).__name__} unavailable in read-only calculation")
        if isinstance(node, ast.Name):
            if (node.id.startswith("_") or node.id in {"Path", "csv", "io", "json", "zipfile"}
                    or isinstance(node.ctx, ast.Store) and node.id in {"math", "statistics"} | _CALC_NAMES):
                raise ValueError("reserved name")
        if isinstance(node, ast.Attribute):
            numeric = (isinstance(node.value, ast.Name) and node.value.id in {"math", "statistics"}
                       and not node.attr.startswith("_"))
            if not isinstance(node.ctx, ast.Load) or not (numeric or node.attr in _READ_METHODS):
                raise ValueError("use math, statistics or read-only text and mapping methods")
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id in _CALC_NAMES
                    or isinstance(node.func, ast.Attribute)):
                raise ValueError("use read-only calculation functions only")
    return _CALC_PRELUDE + "\n" + ast.unparse(tree)


class ProtocolClient:
    """One semaphore also covers MCP HTTP and bridge-managed write chunks."""

    def __init__(self, session: taskbridge.Session, budget: BudgetTracker):
        self.session = session
        self.budget = budget
        self.slots = asyncio.Semaphore(6)
        self._locks: dict[str, asyncio.Lock] = {}
        self._pending: set[asyncio.Task] = set()
        self.written: dict[str, int] = {}
        self.audited: dict[str, dict] = {}
        self.on_change: Callable[[], None] | None = None

    def resolve(self, path: str) -> str:
        return posixpath.normpath(posixpath.join(self.session.workdir, clean_text(path, "path")))

    def _timeout(self, requested: int) -> int:
        if (type(requested) not in (int, float) or
                isinstance(requested, float) and not math.isfinite(requested)):
            raise ValueError("timeout_sec must be a finite number")
        remaining = self.budget.remaining()
        limit = self.session.time_left()
        if limit is not None:
            remaining = min(remaining, limit - self.budget.finish_margin)
        if remaining < 1:
            raise TimeoutError("no time left for another container command")
        maximum = int(self.session.limits.get("exec_timeout_sec") or 600)
        return max(1, min(int(requested), 600, maximum, int(remaining)))

    async def _bounded(self, invoke: Callable[[], Awaitable[T]]) -> T:
        # Remote exec limits cannot bound a stalled socket or filesystem read.
        remaining = self.budget.remaining()
        if remaining <= 0:
            raise TimeoutError("phase deadline reached")
        async with asyncio.timeout(remaining):
            return await self._request(invoke)

    async def _request(self, invoke: Callable[[], Awaitable[T]]) -> T:
        await self.slots.acquire()

        async def request() -> T:
            try:
                if self.session.cancelled.is_set():
                    raise taskbridge.Cancelled()
                return await invoke()
            finally:
                self.slots.release()

        # A local timeout cannot retract a frame already sent. Keep its slot
        # until the evaluator actually replies, including across phase changes.
        task = asyncio.create_task(request())
        self._pending.add(task)

        def finished(t: asyncio.Task) -> None:
            self._pending.discard(t)
            if not t.cancelled():
                t.exception()

        task.add_done_callback(finished)
        return await asyncio.shield(task)

    async def http(self, url: str, method: str, headers: dict, body: bytes,
                   timeout_sec: int = 120) -> dict:
        return await self._bounded(
            lambda: self.session.http(url, method, headers, body, self._timeout(timeout_sec))
        )

    async def _exec(self, command: str, timeout_sec: int) -> dict:
        clean_text(command, "command")
        return await self._bounded(lambda: self.session.exec(command, self._timeout(timeout_sec)))

    async def bash(self, command: str, timeout_sec: int = 120) -> str:
        result = await self._exec(command, timeout_sec)
        status = f"exit_code={result.get('exit_code')}"
        if result.get("timed_out"):
            status = "ERROR: timed out. " + status
        elif result.get("exit_code") != 0:
            status = "ERROR: " + status
        if result.get("truncated"):
            status += " [output truncated by evaluator]"
        return status + "\n" + clip(result.get("output", ""))

    async def calculate(self, code: str) -> str:
        return await self.bash(python_command(calculation_script(code)), 60)

    async def _raw(self, path: str) -> bytes:
        return await self._bounded(lambda: self.session.read_file(path))

    async def read_file(self, path: str, start_line: int | None = None,
                        end_line: int | None = None) -> str:
        target = self.resolve(path)
        if start_line is None and end_line is None:
            try:
                data = await self._raw(target)
            except taskbridge.TaskError as exc:
                if "truncated" not in str(exc).lower() and "over the 10 MB" not in str(exc):
                    raise
                start_line = 1
            else:
                if binary(data):
                    return f"Binary file ({len(data)} bytes). Use a format-specific reader."
                return clip(data.decode("utf-8", "replace"))
        start = 1 if start_line is None else start_line
        if type(start) is not int or start < 1 or (end_line is not None and
                                                   (type(end_line) is not int or end_line < start)):
            raise ValueError("use 1-based inclusive start_line <= end_line")
        source = f"""
from itertools import islice
with open({target!r}, 'rb') as f:
    sample = f.read(8192)
    if b'\\0' in sample or sum(c < 9 or 13 < c < 32 for c in sample) > len(sample)/20:
        print('Binary file. Use a format-specific reader.')
    else:
        f.seek(0)
        left = 24000
        for line in islice(f, {start - 1}, {end_line!r}):
            print(line[:left].decode('utf-8', 'replace'), end='')
            left -= len(line)
            if left <= 0:
                print('\\n[Page clipped. Read a narrower line range.]')
                break
"""
        result = await self._exec(python_command(source), 60)
        if result.get("exit_code") != 0 or result.get("timed_out"):
            raise taskbridge.TaskError("line reader failed: " + result.get("output", "")[:600])
        return result["output"]

    async def _write(self, target: str, content: str, append: bool) -> str:
        data = clean_text(content, "content", empty=True).encode()
        if not isinstance(append, bool):
            raise ValueError("append must be boolean")
        size = await self._bounded(lambda: self.session.write_file(target, data, append))
        if size < len(data) or (not append and size != len(data)):
            raise taskbridge.TaskError(f"size mismatch at {target}, re-read before retrying")
        self.written[target] = size
        self.audited.pop(target, None)
        if self.on_change:
            self.on_change()
        return f"Wrote {target} ({size} bytes total)."

    async def write_file(self, path: str, content: str, append: bool = False) -> str:
        target = self.resolve(path)
        async with self._locks.setdefault(target, asyncio.Lock()):
            return await self._write(target, content, append)

    async def edit_file(self, path: str, old_text: str, new_text: str,
                        replace_all: bool = False) -> str:
        target = self.resolve(path)
        clean_text(old_text, "old_text")
        clean_text(new_text, "new_text", empty=True)
        if not isinstance(replace_all, bool):
            raise ValueError("replace_all must be boolean")
        async with self._locks.setdefault(target, asyncio.Lock()):
            data = await self._raw(target)
            if binary(data):
                raise ValueError("cannot edit binary content")
            text = data.decode("utf-8")
            count = text.count(old_text)
            if not count:
                lines = text.splitlines()[:5000]
                near = difflib.get_close_matches(old_text.splitlines()[0][:300],
                                                  [s[:300] for s in lines], n=2, cutoff=0.4)
                return f"ERROR: no exact match. Nearby lines: {near or text[:240]!r}"
            if count > 1 and not replace_all:
                return f"ERROR: {count} matches. Include unique context or set replace_all."
            return await self._write(target, text.replace(old_text, new_text), False)

    async def _probe(self, source: str) -> Any:
        result = await self._exec(python_command(source), 120)
        if result.get("truncated"):
            raise taskbridge.TaskError("audit output truncated: inspect fewer files or ZIP members")
        if result.get("exit_code") != 0 or result.get("timed_out"):
            raise taskbridge.TaskError("audit failed: " + result.get("output", "")[-800:])
        return json.loads(result["output"])

    async def inspect_workspace(self) -> dict:
        return await self._probe(build_inspect_workspace_script(self.session.workdir))

    async def verify_deliverables(self, paths: list[str]) -> list[dict]:
        if not isinstance(paths, list) or not paths:
            raise ValueError("paths must be a non-empty list")
        targets = [self.resolve(path) for path in paths]
        rows = await self._probe(build_verify_deliverables_script(targets))
        if [r["path"] for r in rows] != targets:
            raise taskbridge.TaskError("audit paths did not match the request")
        self.audited.update({r["path"]: r for r in rows})
        if self.on_change:
            self.on_change()
        return rows
