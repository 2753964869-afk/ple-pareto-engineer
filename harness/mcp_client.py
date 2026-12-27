"""Task-only MCP discovery, indexed lookup and calls through the shared bridge."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import posixpath
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import taskbridge

from .protocol_client import ProtocolClient, clean_text, clip


def unique_name(name: str, used: set[str]) -> str:
    """Allocate a stable function identifier, including for colliding long names."""
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", name) or "tool"
    candidate = slug[:64]
    n = 0
    while candidate in used or (len(slug) > 64 and n == 0) or candidate == "web_search":
        n += 1
        suffix = hashlib.sha256(f"{name}/{n}".encode()).hexdigest()[:10]
        candidate = slug[:53] + "_" + suffix
    used.add(candidate)
    return candidate


def _terms(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", re.sub("([a-z])([A-Z])", r"\1 \2", value).lower())


@dataclass
class Tool:
    server: str
    name: str
    description: str
    schema: dict
    client: taskbridge.MCPClient
    read_only: bool
    terms: Counter[str]

    @property
    def qualified(self) -> str:
        return f"{self.server}/{self.name}"


class MCPCatalog:
    def __init__(self, protocol: ProtocolClient):
        self.protocol = protocol
        self.tools: dict[str, Tool] = {}
        self.aliases: dict[str, str] = {}
        self.errors: list[str] = []
        self._frequency: Counter[str] = Counter()
        self._length = 0
        self._cache: dict[tuple, str] = {}
        self._direct: list[dict] = []

    async def _discover(self, descriptor: dict) -> tuple[taskbridge.MCPClient, list] | None:
        for attempt in range(3):
            try:
                client = taskbridge.MCPClient(self.protocol, descriptor["url"], timeout_sec=90)
                await client.initialize()
                # The supplied client follows nextCursor and normalizes missing schemas.
                return client, await client.list_tools(max_pages=100)
            except (taskbridge.TaskError, taskbridge.MCPError, KeyError, ValueError, OSError) as exc:
                if attempt == 2 or self.protocol.budget.remaining() < 4:
                    self.errors.append(f"{descriptor.get('name', 'server')}: {type(exc).__name__}")
                    break
                await asyncio.sleep(0.25 * (2 ** attempt))
        return None

    async def connect(self) -> None:
        servers = self.protocol.session.mcp_servers
        responses = await asyncio.gather(*(self._discover(s) for s in servers))
        names: set[str] = set()
        for descriptor, response in zip(servers, responses):
            if response is None:
                continue
            client, tools = response
            name = unique_name(str(descriptor.get("name") or "server"), names)
            for tool in tools:
                self.register(name, client, tool)

    def register(self, server: str, client: taskbridge.MCPClient, spec: dict) -> None:
        name = clean_text(spec["name"], "tool name")
        desc = str(spec.get("description") or "")
        schema = spec.get("inputSchema") or {"type": "object", "properties": {}}
        hints = spec.get("annotations") or {}
        readonly = (isinstance(hints, dict) and hints.get("readOnlyHint") is True
                    and not hints.get("destructiveHint"))
        terms = Counter(_terms(f"{server} {name} {name} {name} {desc[:1600]}"))
        terms.update(_terms(" ".join((schema.get("properties") or {}).keys())))
        tool = Tool(server, name, desc, schema, client, readonly, terms)
        if tool.qualified in self.tools:
            return
        self.tools[tool.qualified] = tool
        self._frequency.update(terms.keys())
        self._length += terms.total()
        self._cache.clear()

    def direct_tools(self, max_chars: int, max_tools: int, reserved: int = 0) -> list[dict]:
        """Expose the entire catalog directly or use lazy lookup for all of it."""
        self.aliases.clear()
        self._direct.clear()
        if not self.tools or len(self.tools) + reserved > min(96, max_tools):
            return []
        used: set[str] = set()
        for key, tool in self.tools.items():
            alias = unique_name(f"mcp__{tool.server}__{tool.name}", used)
            self.aliases[alias] = key
            self._direct.append({"type": "function", "function": {
                "name": alias, "description": tool.description or tool.qualified,
                "parameters": tool.schema,
            }})
        if len(json.dumps(self._direct, ensure_ascii=False)) > max_chars:
            self._direct.clear()
            self.aliases.clear()
        return list(self._direct)

    def directory(self, max_chars: int = 4096) -> str:
        groups: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
        for tool in self.tools.values():
            parts = re.split(r"(?<=[_.:/-])", tool.name, maxsplit=1)
            prefix, tail = parts if len(parts) == 2 else ("", tool.name)
            groups[tool.server][prefix].append(tail)
        lines = [f"{len(self.tools)} MCP tools. Use mcp_find for exact names and schemas."]
        for server, prefixes in groups.items():
            lines.append(f"[{server}]")
            for prefix, tails in sorted(prefixes.items()):
                if len(tails) > 1:
                    shared = posixpath.commonprefix(tails)
                    cut = max(shared.rfind(sep) for sep in "_.:/-") + 1
                    prefix += shared[:cut]
                    tails = [tail[cut:] for tail in tails]
                line = prefix + ("{" + ",".join(sorted(tails)) + "}" if len(tails) > 1 else tails[0])
                lines.append(line)
        value = "\n".join(lines)
        if len(value) <= max_chars:
            return value
        # Keep all server names visible even if long, unrelated tool names dominate.
        sizes = ", ".join(f"{s} ({sum(map(len, p.values()))})" for s, p in groups.items())
        note = "\n[Directory shortened. Search all tools with mcp_find.]"
        return (sizes + "\n" + value)[:max(0, max_chars - len(note))] + note[:max_chars]

    def mcp_find(self, query: str, server: str | None = None, limit: int = 8) -> str:
        query = clean_text(query, "query").strip().lower()
        if type(limit) is not int:
            raise ValueError("limit must be an integer")
        limit = min(12, max(1, limit))
        key = (query, server, limit)
        if key in self._cache:
            return self._cache[key]
        terms = set(_terms(query))
        count = len(self.tools)
        mean = self._length / max(1, count) or 1
        ranked = []
        for tool in self.tools.values():
            if server and tool.server != server:
                continue
            score = 0.0
            for term in terms:
                freq = tool.terms[term]
                idf = math.log1p((count - self._frequency[term] + 0.5) /
                                 (self._frequency[term] + 0.5))
                score += idf * freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * tool.terms.total() / mean))
            name = tool.name.lower()
            if query in (name, tool.qualified.lower()):
                score += 100
            elif query in name:
                score += 5
            if score or query == "*":
                ranked.append((-score, tool.qualified))
        matches = []
        for _, qualified in sorted(ranked)[:limit]:
            tool = self.tools[qualified]
            matches.append({"tool": qualified, "description": tool.description,
                            "inputSchema": tool.schema, "readOnlyHint": tool.read_only})
        result = json.dumps(matches, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(self._cache) >= 64:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = result
        return result

    async def mcp_call(self, tool: str, arguments: dict, *, read_only: bool = False) -> str:
        name = self.aliases.get(tool, tool)
        entry = self.tools.get(name)
        if not entry:
            found = [t for t in self.tools.values() if t.name == name]
            if len(found) != 1:
                return "ERROR: unknown or ambiguous MCP tool. Use server/name from mcp_find."
            entry = found[0]
        if read_only and not entry.read_only:
            return "ERROR: server did not mark this tool read-only. Defer to execution."
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be an object")
        json.dumps(arguments, allow_nan=False)
        # Never replay an action automatically. It may already have taken effect.
        try:
            response = await entry.client.call_tool(entry.name, arguments)
        except (taskbridge.MCPError, taskbridge.TaskError) as exc:
            return "ERROR: MCP call failed. Check state before retrying. " + clip(str(exc), 1500)
        parts = []
        for part in response.get("content") or []:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
            elif isinstance(part, dict):
                parts.append(f"[{part.get('type', 'non-text')} content omitted]")
        if response.get("structuredContent") is not None:
            parts.append(json.dumps(response["structuredContent"], ensure_ascii=False))
        if not parts:
            parts.append("[no text returned]")
        prefix = "ERROR: MCP isError=true\n" if response.get("isError") else "MCP isError=false\n"
        return prefix + clip("\n".join(parts))
