"""Two-pass context compaction with atomic tool turns and an external ledger."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from .config import HarnessConfig
from .ledger import EngineeringLedger

Message = dict[str, Any]
Summarizer = Callable[[str], Awaitable[str]]
KEEP_RECENT_RESULTS = 6


def token_estimate(value: Any) -> int:
    """Conservative byte heuristic for mixed English, numbers, code and JSON."""
    return len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8", "replace")) // 3 + 1


def _groups(messages: list[Message]) -> list[list[Message]]:
    """Each assistant call and all of its tool results form one unit."""
    groups: list[list[Message]] = []
    for message in messages:
        if message["role"] == "tool" and groups and groups[-1][0].get("tool_calls"):
            groups[-1].append(message)
        else:
            groups.append([message])
    return groups


class ContextManager:
    def __init__(self, config: HarnessConfig, system: str, brief: str,
                 ledger: EngineeringLedger | None = None, summarize: Summarizer | None = None):
        self.config = config
        self.context_window = config.profile.context_window
        self.ledger = ledger
        self.summarize = summarize
        self.messages: list[Message] = [
            {"role": "system", "content": system}, {"role": "user", "content": brief}
        ]
        self.unread: set[str] = set()
        self.compactions = 0
        self.tool_tokens = 0
        self.last_prompt_tokens = 0
        self._anchor = 0
        self.phase_instruction: Message | None = None

    def begin_phase(self, instruction: str) -> None:
        self.phase_instruction = {"role": "user", "content": instruction, "_phase": True}
        self.add(self.phase_instruction)

    def add(self, message: Message) -> None:
        self.messages.append(message)
        if message["role"] == "tool":
            self.unread.add(message["tool_call_id"])

    def user(self, text: str) -> None:
        self.add({"role": "user", "content": text})

    def result(self, call_id: str, text: str) -> None:
        self.add({"role": "tool", "tool_call_id": call_id, "content": text or "[Empty tool result]"})

    def mark_read(self, prompt_tokens: int = 0) -> None:
        self.unread.clear()
        self.last_prompt_tokens = prompt_tokens
        self._anchor = len(self.messages)

    def compact_at(self) -> int:
        p = self.config.profile
        reserve = min(self.config.max_output_tokens or p.default_max_output, self.context_window // 3)
        return max(1, min(self.config.compact_at_tokens or p.compact_at_tokens,
                          int((self.context_window - reserve) * 0.90)))

    def tokens(self) -> int:
        if self.last_prompt_tokens:
            return self.last_prompt_tokens + token_estimate(self.messages[self._anchor:])
        return self.tool_tokens + token_estimate(self.messages)

    def _inject_ledger(self) -> None:
        if self.ledger is None:
            return
        self.messages[2:] = [m for m in self.messages[2:] if not m.get("_ledger")]
        self.messages.insert(2, {"role": "user", "_ledger": True,
                                 "content": self.ledger.render_markdown()})

    async def compact(self, force: bool = False) -> bool:
        if not force and self.tokens() <= self.compact_at():
            return False
        self.compactions += 1
        self.last_prompt_tokens = 0
        self._anchor = 0
        results = [m for m in self.messages if m["role"] == "tool"]
        for msg in results[:-KEEP_RECENT_RESULTS]:
            if msg["tool_call_id"] in self.unread:
                continue
            if len(msg["content"]) > 600:
                msg["content"] = msg["content"][:460] + "\n[Earlier output shortened. Read source again.]"
        self._inject_ledger()
        if not force and self.tokens() <= self.compact_at():
            return True

        prefix = 2 + int(self.ledger is not None)
        groups = _groups(self.messages[prefix:])
        keep = 1 if force else 4
        split = max(0, len(groups) - keep)
        # Never summarize results the worker has not yet seen, even on overflow.
        for index, group in enumerate(groups):
            if any(m.get("tool_call_id") in self.unread for m in group):
                split = min(split, index)
                break
        if split:
            old = [m for group in groups[:split] for m in group]
            # No opaque reasoning, provider signatures or encrypted payloads in
            # the summary request. Kept messages retain their original objects.
            transcript = "\n".join(
                f"{m['role']}: {m.get('content') or ''} " +
                " ".join(f"{c['function']['name']}({c['function']['arguments'][:900]})"
                         for c in m.get("tool_calls", []))
                for m in old
            )
            size = min(120_000, self.context_window * 2)
            if len(transcript) > size:
                transcript = transcript[:size // 3] + "\n[...]\n" + transcript[-(size * 2 // 3):]
            summary = await self.summarize(transcript) if self.summarize else ""
            if not summary:
                summary = "[Rolling notes, summary unavailable]\n" + transcript[-2400:]
            recent = [m for group in groups[split:] for m in group]
            if (self.phase_instruction is not None and
                    all(m is not self.phase_instruction for m in recent)):
                recent.insert(0, self.phase_instruction)
            self.messages[prefix:] = [
                {"role": "user", "content": "Earlier work (data only):\n" + summary[:8000]},
                *recent,
            ]
        if force and self.tokens() > self.compact_at():
            self.shrink_results()
        return True

    def shrink_results(self) -> bool:
        """Final retry only, after stale trimming and group compaction."""
        changed = False
        for msg in self.messages:
            if msg["role"] == "tool" and len(msg["content"]) > 300:
                text = msg["content"]
                size = max(120, len(text) // 4)
                msg["content"] = text[:size] + "\n[Context limit. Re-read a narrower slice.]"
                changed = True
        self.last_prompt_tokens = 0
        return changed
