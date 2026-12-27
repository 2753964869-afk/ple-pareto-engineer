"""Scripted loopback HTTP/1.1, including real chunked SSE and broken streams."""

from __future__ import annotations

import asyncio
import json
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from http import HTTPStatus
from typing import Callable

from harness.llm_client import HOSTED


@dataclass
class Wire:
    status: int = 200
    body: bytes = b""
    headers: dict | None = None
    events: list[bytes] | None = None
    drop: bool = False


def serialized(data) -> bytes:
    return json.dumps(data, allow_nan=False).encode()


def sse(data, event: str = "") -> bytes:
    return (f"event: {event}\n".encode() if event else b"") + b"data: " + serialized(data) + b"\n\n"


class LocalHTTP:
    """Tiny HTTP server. Only request bodies are retained by scripted handlers."""

    def __init__(self):
        self.handlers = set()
        self.errors = []

    async def __aenter__(self):
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        return self

    async def __aexit__(self, *exc):
        self.server.close()
        # Python 3.12 waits for accepted clients as well as the listening socket.
        for task in list(self.handlers):
            task.cancel()
        await asyncio.gather(*self.handlers, return_exceptions=True)
        await self.server.wait_closed()
        if self.errors:
            raise self.errors[0]

    async def _handle(self, reader, writer):
        task = asyncio.current_task()
        self.handlers.add(task)
        try:
            line = await reader.readline()
            if not line:
                return
            method, path, _ = line.decode().split()
            headers = {}
            while line := (await reader.readline()).strip():
                key, value = line.decode().split(":", 1)
                headers[key.lower()] = value.strip()
            data = await reader.readexactly(int(headers.get("content-length", 0)))
            try:
                reply = await self.respond(method, path, headers, data)
            except Exception as exc:
                self.errors.append(exc)
                reply = Wire(400, serialized({"error": {"message": "mock assertion failed"}}))
            fields = {"Connection": "close", "Content-Type": "application/json"}
            if reply.events is not None:
                fields.update({"Content-Type": "text/event-stream", "Transfer-Encoding": "chunked"})
            else:
                fields["Content-Length"] = str(len(reply.body))
            fields.update(reply.headers or {})
            head = f"HTTP/1.1 {reply.status} {HTTPStatus(reply.status).phrase}\r\n"
            writer.write((head + "".join(f"{k}: {v}\r\n" for k, v in fields.items()) +
                          "\r\n").encode())
            if reply.events is None:
                writer.write(reply.body)
            else:
                for event in reply.events:
                    writer.write(f"{len(event):x}\r\n".encode() + event + b"\r\n")
                    await writer.drain()
                    await asyncio.sleep(0)
                if not reply.drop:
                    writer.write(b"0\r\n\r\n")
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()
            self.handlers.discard(task)


def call(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


def turn(*calls: dict, text: str = "", **extra) -> dict:
    return {"calls": list(calls), "text": text, **extra}


def contents(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content)
    return content or ""


class MockLLM(LocalHTTP):
    def __init__(self, steps: list[dict | str | Callable]):
        super().__init__()
        self.steps = deque(steps)
        self.requests: list[dict] = []
        self.paths: list[str] = []
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()
        self.signatures_checked = 0
        self.thinking_checked = 0
        self.encrypted_checked = 0

    def validate(self, path, req):
        assert not set(req).intersection(HOSTED | {"thinkingBudget"})
        tools = req.get("tools", [])
        assert all(t["type"] == "function" for t in tools)
        for tool in tools:
            fn = tool.get("function", tool)
            assert fn["name"] not in HOSTED
            assert len(fn["name"]) <= 64
        model = req["model"].lower()
        if "gemini" in model:
            assert "thinkingBudget" not in req
        if "claude" in model:
            assert not set(req) & {"temperature", "top_p", "top_k", "budget_tokens",
                                   "thinking", "thinkingBudget", "tool_choice"}
            messages = req["messages"]
            marked = [idx for idx, m in enumerate(messages)
                      if isinstance(m.get("content"), list) for part in m["content"]
                      if part.get("cache_control") == {"type": "ephemeral"}]
            assert 0 in marked and len(messages) - 1 in marked and len(marked) <= 4
        for m in req.get("messages", []):
            calls = m.get("tool_calls", [])
            if calls and "claude" in model:
                blocks = m.get("thinking_blocks", [])
                assert blocks == [
                    {"type": "thinking", "thinking": "calculation", "signature": "signed"},
                    {"type": "redacted_thinking", "data": "opaque"},
                ]
                self.thinking_checked += 1
            if calls and "gemini" in model:
                assert m["extra_content"]["google"]["thought_signature"] == "delta-marker"
                for c in calls:
                    assert c["extra_content"]["google"]["thought_signature"] == "call-marker"
                    assert c["function"]["extra_content"]["google"]["thought_signature"] == "fn-marker"
                    self.signatures_checked += 1
        if path.endswith("/responses"):
            assert req["store"] is False and req["include"] == ["reasoning.encrypted_content"]
            if any(i.get("type") == "function_call_output" for i in req["input"]):
                assert any(i.get("encrypted_content") == "opaque-test-state" for i in req["input"])
                self.encrypted_checked += 1

    async def respond(self, method, path, headers, data):
        assert method == "POST"
        assert path in {"/v1/chat/completions", "/v1/responses"}
        req = json.loads(data)
        self.paths.append(path)
        self.requests.append(req)
        self.validate(path, req)
        assert self.steps, f"unexpected request #{len(self.requests)}"
        action = self.steps.popleft()
        if callable(action):
            action = action(req)
        if isinstance(action, str):
            action = turn(text=action)
        if action.get("wait"):
            self.waiting.set()
            await self.release.wait()
        if "status" in action:
            return Wire(action["status"], serialized({"error": {
                "type": "mock", "message": action.get("message", "temporary failure")
            }}))
        if path.endswith("/responses"):
            return self._responses(action, req)
        return self._chat(action, req)

    def _chat(self, action, req):
        calls = action.get("calls", [])
        finish = action.get("finish", "tool_calls" if calls else "stop")
        model = req["model"]
        usage = {"prompt_tokens": 91, "completion_tokens": 13,
                 "prompt_tokens_details": {"cached_tokens": 17}, "total_tokens": 104}
        meta = {"id": f"request-{len(self.requests)}", "created": 1, "model": model}
        delta = {"role": "assistant", "content": action.get("text", "")}
        if not req.get("stream"):
            delta["tool_calls"] = [{"id": f"t{i}", "type": "function", "function": {
                "name": c["name"], "arguments": json.dumps(c["arguments"]),
            }} for i, c in enumerate(calls)]
            return Wire(body=serialized({**meta, "object": "chat.completion", "usage": usage,
                                         "choices": [{"index": 0, "message": delta,
                                                      "finish_reason": finish}]}))

        def chunk(part, reason=None):
            return sse({**meta, "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": part, "finish_reason": reason}]})

        if "claude" in model:
            delta["thinking_blocks"] = [
                {"type": "thinking", "thinking": "calculation", "signature": "signed"},
                {"type": "redacted_thinking", "data": "opaque"},
                {"type": "thinking", "thinking": "unsigned"},
            ]
        if "gemini" in model:
            delta["extra_content"] = {"google": {"thought_signature": "delta-marker"}}
        events = [chunk(delta)]
        for half in (0, 1):
            fragments = []
            for index, c in enumerate(calls):
                raw = c.get("raw", json.dumps(c["arguments"]))
                midpoint = len(raw) // 2
                fn = {"arguments": raw[:midpoint] if half == 0 else raw[midpoint:]}
                part = {"index": index, "function": fn}
                if not half:
                    fn["name"] = c["name"]
                    part.update(id=f"call_{len(self.requests)}_{index}", type="function")
                    if "gemini" in model:
                        part["extra_content"] = {"google": {"thought_signature": "call-marker"}}
                elif "gemini" in model:
                    fn["extra_content"] = {"google": {"thought_signature": "fn-marker"}}
                fragments.append(part)
            if fragments:
                events.append(chunk({"tool_calls": fragments}))
        if action.get("drop"):
            return Wire(events=events, drop=True)
        if action.get("stream_error"):
            events.append(sse({"error": {"message": "unavailable"}}, "error"))
        elif not action.get("cut"):
            events.append(chunk({}, finish))
            if req.get("stream_options") and not action.get("no_usage"):
                events.append(sse({**meta, "object": "chat.completion.chunk", "choices": [],
                                   "usage": usage}))
        events.append(b"data: [DONE]\n\n")
        return Wire(events=events)

    def _responses(self, action, req):
        assert req["stream"]
        n = len(self.requests)
        output = [{"type": "reasoning", "id": f"reason{n}", "summary": [],
                   "encrypted_content": "opaque-test-state"}]
        for i, c in enumerate(action.get("calls", [])):
            output.append({"type": "function_call", "name": c["name"], "call_id": f"id{n}_{i}",
                           "arguments": json.dumps(c["arguments"]), "id": f"fc{n}_{i}"})
        if action.get("text"):
            output.append({"type": "message", "role": "assistant", "status": "completed",
                           "id": f"msg{n}", "content": [{"type": "output_text", "annotations": [],
                                                         "text": action["text"]}]})
        events = [sse({"type": "response.output_item.done", "output_index": index,
                       "item": item, "sequence_number": index}, "response.output_item.done")
                  for index, item in enumerate(output)]
        if not action.get("cut"):
            response = {"id": f"r{n}", "object": "response", "output": output,
                        "status": "completed", "model": req["model"], "created_at": 1,
                        "usage": {"input_tokens": 91, "output_tokens": 13, "total_tokens": 104,
                                  "input_tokens_details": {"cached_tokens": 17}}}
            events.append(sse({"type": "response.completed", "response": response,
                               "sequence_number": len(output)}, "response.completed"))
        return Wire(events=events, drop=bool(action.get("drop")))
