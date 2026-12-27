"""Protocol-v1 peer and loopback Streamable HTTP MCP implementation.

Exercise the original taskbridge session over a socket. A disposable task root
and a narrow command interpreter keep scripted Windows tests off the host shell.
This is a test fixture for trusted scripts, not a security boundary for live tasks.
"""

from __future__ import annotations

import ast
import asyncio
import base64
import json
import math
import os
import posixpath
import shlex
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path
from urllib.parse import urlsplit

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

import taskbridge
from serve import solve
from tests.mock_llm import LocalHTTP, Wire, sse

try:
    from kit import protocol
except ModuleNotFoundError:
    protocol = None

MAX_FRAME = taskbridge.MAX_FRAME
MAX_IN_FLIGHT = 8
GRACE = 10
MAX_MALFORMED = 20
MAX_READ = 10_000_000
MAX_OUTPUT = 100_000

if protocol:
    assert (MAX_FRAME, MAX_IN_FLIGHT, GRACE, MAX_MALFORMED, MAX_READ, MAX_OUTPUT) == (
        protocol.MAX_FRAME_BYTES, protocol.MAX_IN_FLIGHT, protocol.CANCEL_GRACE_SEC,
        protocol.MAX_MALFORMED, protocol.MAX_READ_BYTES, protocol.MAX_OUTPUT_BYTES,
    )


class MockMCP(LocalHTTP):
    def __init__(self, count: int, fail_initial: int = 0):
        super().__init__()
        self.fail_initial = fail_initial
        self.methods = []
        self.called = []
        self.specs = [{
            "name": "get_word" if i == count - 1 else f"records_fetch_{i:03}",
            "description": ("Get the requested word." if i == count - 1 else
                            f"Read record {i}. " + "schema detail " * 110),
            "inputSchema": {"type": "object", "properties": {}},
            "annotations": {"readOnlyHint": True},
        } for i in range(count)]

    async def respond(self, method, path, headers, data):
        assert method == "POST" and path == "/mcp/"
        request = json.loads(data)
        assert request["jsonrpc"] == "2.0"
        name, params = request["method"], request.get("params", {})
        self.methods.append(name)
        if name == "initialize":
            if self.fail_initial:
                self.fail_initial -= 1
                return Wire(503)
            result = {"protocolVersion": params["protocolVersion"], "capabilities": {"tools": {}},
                      "serverInfo": {"name": "local", "version": "1"}}
        else:
            assert headers.get("mcp-session-id") == "fixture"
            assert headers.get("mcp-protocol-version") == taskbridge.MCPClient.VERSION
            if name == "notifications/initialized":
                return Wire(202)
            if name == "tools/list":
                start = int(params.get("cursor", 0))
                result = {"tools": self.specs[start:start + 60]}
                if start + 60 < len(self.specs):
                    result["nextCursor"] = str(start + 60)
            else:
                assert name == "tools/call"
                self.called.append(params)
                ok = params["name"] == "get_word"
                result = {"content": [{"type": "text", "text": "ORCHID" if ok else "unknown"}],
                          "isError": not ok}
        message = {"jsonrpc": "2.0", "id": request["id"], "result": result}
        return Wire(body=sse(message, "message"), headers={
            "Content-Type": "text/event-stream", "Mcp-Session-Id": "fixture",
        })


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def validate(frame: str) -> dict:
    if protocol:
        message = protocol.parse_frame(frame)
        # Requests are checked after an in-flight slot becomes available.
        if message["type"] == "usage":
            protocol.check_usage(message)
        return message

    def invalid(_):
        raise ValueError("non-JSON number")

    if not isinstance(frame, str):
        raise ValueError("expected text")
    msg = json.loads(frame, parse_constant=invalid)
    if not isinstance(msg, dict):
        raise ValueError("expected object")
    kind = msg.get("type")
    if kind in {"exec", "http", "read_file", "write_file"}:
        rid = msg.get("id")
        if not isinstance(rid, str) or not rid or len(rid) > 128:
            raise ValueError("id")
        key = {"exec": "command", "http": "url"}.get(kind, "path")
        taskbridge._text(key, msg.get(key))
        if kind in {"exec", "http"}:
            msg["timeout_sec"] = taskbridge._seconds(msg.get("timeout_sec"))
        if kind in {"write_file", "http"}:
            field = "content" if kind == "write_file" else "body"
            msg[field] = base64.b64decode(msg.get(field + "_b64", ""), validate=True)
            if len(msg[field]) > MAX_READ:
                raise ValueError("too large")
            if kind == "write_file":
                if "content_b64" not in msg or type(msg.get("append", False)) is not bool:
                    raise ValueError("write")
            elif msg.get("method", "GET") not in taskbridge.HTTP_METHODS:
                raise ValueError("method")
    elif kind == "usage":
        for name in ("input_tokens", "cache_read_tokens", "output_tokens"):
            x = msg.get(name, 0)
            if type(x) not in (int, float) or not 0 <= x <= 2**53 - 1 or int(x) != x:
                raise ValueError("usage")
        if not isinstance(msg.get("model", ""), str):
            raise ValueError("model")
    elif kind not in {"done", "log", "error"}:
        raise ValueError("type")
    return msg


class Harbor:
    def __init__(self, tmp_path: Path, *, mcp_count=0, handler=solve, timeout=600,
                 delay=0.0, fail_initial=0, port: int | None = None):
        self.port = port
        self.root = tmp_path.resolve()
        (self.root / "app").mkdir(exist_ok=True)
        self.mcp = MockMCP(mcp_count, fail_initial) if mcp_count else None
        self.servers = []
        self.handler, self.timeout, self.delay = handler, timeout, delay
        self.logs, self.usage, self.requests, self.ends = [], [], [], []
        self.malformed = self.peak = 0
        self.stack = AsyncExitStack()
        self.inflight = set()
        self.cancelled_at = self.finished_at = None
        self.wrote = asyncio.Event()

    @property
    def summary(self):
        return next(json.loads(x) for x in reversed(self.logs) if x.startswith('{"event":"ple_summary"'))

    async def __aenter__(self):
        if self.mcp:
            await self.stack.enter_async_context(self.mcp)
            self.servers.append({"name": "apps", "url": self.mcp.url + "/mcp/",
                                 "transport": "streamable-http"})

        async def connection(ws):
            await taskbridge._session(ws, self.handler)

        if self.port is None:
            server = await self.stack.enter_async_context(serve(
                connection, "127.0.0.1", 0, ping_interval=None, max_size=MAX_FRAME,
            ))
            self.port = server.sockets[0].getsockname()[1]
        self.ws = await self.stack.enter_async_context(connect(
            f"ws://127.0.0.1:{self.port}", ping_interval=None, max_size=MAX_FRAME, proxy=None,
        ))
        return self

    async def __aexit__(self, *exc):
        for task in self.inflight:
            task.cancel()
        await asyncio.gather(*self.inflight, return_exceptions=True)
        await self.stack.aclose()

    def resolve(self, path: str) -> Path:
        if "\\" in path or ":" in path:
            raise ValueError("non-POSIX path")
        absolute = posixpath.normpath(posixpath.join("/app", path))
        result = (self.root / absolute.lstrip("/")).resolve()
        if not result.is_relative_to(self.root):
            raise ValueError("escaped mock root")
        return result

    def _map_source(self, source: str) -> str:
        root = self

        class VirtualPaths(ast.NodeTransformer):
            def visit_Constant(self, node):
                if isinstance(node.value, str) and node.value.startswith(("/app", "/filesystem")):
                    return ast.Constant(value=str(root.resolve(node.value)))
                return node

        return ast.unparse(VirtualPaths().visit(ast.parse(source)))

    async def execute(self, command: str, timeout: int) -> dict:
        # Generated task probes and read-only calculation snippets run in a real
        # isolated interpreter. Never forward a model string to the host shell.
        if command.startswith("python3 -I -B - <<'PLE_READ_ONLY_PY"):
            source = self._map_source(command.split("\n", 1)[1].rsplit("\n", 1)[0])
        else:
            parts = shlex.split(command)
            match parts:
                case ["pwd"]:
                    source = "print('/app')"
                case ["echo", *args]:
                    source = f"print({' '.join(args)!r})"
                case ["sleep", seconds]:
                    source = f"import time; time.sleep({float(seconds)!r})"
                case ["cat", path]:
                    source = f"print(open({str(self.resolve(path))!r}).read(), end='')"
                case ["ls"] | ["ls", "-la"]:
                    source = "import os; print(*sorted(os.listdir()))"
                case ["true"] | ["false"]:
                    source = f"raise SystemExit({int(command == 'false')})"
                case _:
                    raise ValueError("unsupported test command")
        env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "PATH") if k in os.environ}
        env.update(TMP=str(self.root), TEMP=str(self.root), HOME=str(self.root))
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-I", "-B", "-X", "utf8", "-", cwd=self.root / "app", env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(source.encode()), timeout)
        except asyncio.TimeoutError:
            return {"exit_code": 124, "output": "", "truncated": False, "timed_out": True}
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        value = out[:MAX_OUTPUT].decode("utf-8", "replace")
        if value.startswith(("[", "{")) and len(out) <= MAX_OUTPUT:
            def restore(obj):
                if isinstance(obj, list):
                    return [restore(x) for x in obj]
                if isinstance(obj, dict):
                    return {k: restore(v) for k, v in obj.items()}
                if isinstance(obj, str) and obj.startswith(str(self.root)):
                    return obj[len(str(self.root)):].replace("\\", "/")
                return obj
            try:
                value = json.dumps(restore(json.loads(value)))
            except ValueError:
                pass
        return {"exit_code": proc.returncode, "output": value, "truncated": len(out) > MAX_OUTPUT,
                "timed_out": False}

    async def http(self, msg):
        if not self.mcp or not taskbridge.mcp_allows(msg["url"], self.servers):
            raise ValueError("MCP URL denied")
        url = urlsplit(msg["url"])
        reader, writer = await asyncio.open_connection("127.0.0.1", self.mcp.port)
        try:
            body = msg["body"]
            head = f"{msg['method']} {url.path} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            head += "".join(f"{k}: {v}\r\n" for k, v in msg["headers"].items())
            writer.write((head + f"Content-Length: {len(body)}\r\n\r\n").encode() + body)
            await writer.drain()
            status = int((await reader.readline()).split()[1])
            headers = {}
            while line := (await reader.readline()).strip():
                k, v = line.decode().split(":", 1)
                headers[k] = v.strip()
            data = await reader.read()
            return {"status": status, "headers": headers, "body_b64": b64(data[:MAX_READ]),
                    "truncated": len(data) > MAX_READ}
        finally:
            writer.close()
            await writer.wait_closed()

    async def handle(self, msg):
        name = msg["type"]
        if self.delay:
            await asyncio.sleep(self.delay)
        result = {"type": "result", "id": msg["id"], "ok": True}
        try:
            if name == "exec":
                result.update(await self.execute(msg["command"], msg["timeout_sec"]))
            elif name == "http":
                result.update(await asyncio.wait_for(self.http(msg), msg["timeout_sec"]))
            else:
                path = self.resolve(msg["path"])
                if name == "read_file":
                    with path.open("rb") as f:
                        data = f.read(MAX_READ)
                    size = path.stat().st_size
                    result.update(content_b64=b64(data), size=size, truncated=size > MAX_READ)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("ab" if msg.get("append") else "wb") as f:
                        f.write(msg["content"])
                    result["size"] = path.stat().st_size
                    self.wrote.set()
        except (OSError, ValueError, asyncio.TimeoutError) as exc:
            result.update(ok=False, error=str(exc))
        await self.ws.send(json.dumps(result))

    async def cancel(self):
        self.cancelled_at = time.monotonic()
        await self.ws.send(json.dumps({"type": "cancel"}))

    async def run(self, instruction: str) -> str:
        initial = {
            "type": "task", "protocol": 1, "workdir": "/app", "session": "loopback",
            "instruction": instruction, "mcp_servers": self.servers,
            "limits": {"agent_timeout_sec": math.ceil(self.timeout), "exec_timeout_sec": 600,
                       "max_output_bytes": MAX_OUTPUT, "max_write_bytes": MAX_READ},
        }
        await self.ws.send(json.dumps(initial))
        deadline = time.monotonic() + self.timeout
        while True:
            if self.cancelled_at is None and time.monotonic() >= deadline:
                await self.cancel()
            if self.cancelled_at and time.monotonic() > self.cancelled_at + GRACE:
                await self.ws.close()
                raise TimeoutError("cancel grace exceeded")
            try:
                raw = await asyncio.wait_for(self.ws.recv(), 0.20)
            except asyncio.TimeoutError:
                continue
            try:
                message = validate(raw)
                kind = message["type"]
                if kind == "log":
                    self.logs.append(str(message.get("text") or "")[:20000])
                elif kind == "usage":
                    self.usage.append(message)
                elif kind in {"done", "error"}:
                    self.finished_at = time.monotonic()
                    self.ends.append(message)
                    if kind == "done":
                        return str(message.get("final_message") or "")
                    return str(message.get("message") or "")[:2000]
                else:
                    # A ninth request stalls the frame reader. Notes and done
                    # are still readable while exactly eight requests are active.
                    while len(self.inflight) >= MAX_IN_FLIGHT:
                        if not self.cancelled_at and time.monotonic() >= deadline:
                            await self.cancel()
                        if self.cancelled_at and time.monotonic() > self.cancelled_at + GRACE:
                            raise TimeoutError("cancel grace exceeded")
                        await asyncio.wait(self.inflight, return_when=asyncio.FIRST_COMPLETED,
                                           timeout=0.1)
                    if protocol:
                        message = protocol.check_request(message)
                    if kind == "http" and not taskbridge.mcp_allows(message["url"], self.servers):
                        raise ValueError("unknown MCP server")
                    self.requests.append(message)
                    task = asyncio.create_task(self.handle(message))
                    self.inflight.add(task)
                    self.peak = max(self.peak, len(self.inflight))
                    task.add_done_callback(self.inflight.discard)
            except (ValueError, KeyError, taskbridge.TaskError) as exc:
                self.malformed += 1
                if rid := getattr(exc, "rid", None):
                    await self.ws.send(json.dumps({"type": "result", "id": rid,
                                                   "ok": False, "error": "malformed"}))
                if self.malformed > MAX_MALFORMED:
                    raise AssertionError("malformed frame limit reached")
