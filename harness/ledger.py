"""A validated engineering record independent of the model's conversation."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, deque
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

STATUSES = ("pending", "pass", "fail", "unverified")
FIELDS = {
    "deliverables": ("path", "format", "verified_exists", "size_bytes", "notes"),
    "hard_constraints": ("id", "description", "source_ref", "limit_expr", "unit",
                         "status", "evidence"),
    "objectives": ("metric_name", "direction", "baseline_value", "current_value",
                   "best_value", "unit", "notes", "plateaued"),
    "parameters": ("name", "value", "unit", "source_ref", "is_assumption"),
}
FIELDS["soft_constraints"] = FIELDS["objectives"]
Record = dict[str, Any]


def _text(value: Any, required: bool = False) -> str:
    if not isinstance(value, str) or "\x00" in value or (required and not value.strip()):
        raise ValueError("expected clean text" + (" (non-empty)" if required else ""))
    value.encode("utf-8")
    return value.strip()


def _entries(value: Any, key: str) -> list[Record]:
    """Accept both arrays of records and maps keyed by id/path/name."""
    if isinstance(value, dict):
        if isinstance(value.get(key), str):
            value = [value]
        else:
            rows = []
            for name, item in value.items():
                _check_record(item)
                if key in item and item[key] != name:
                    raise ValueError(f"conflicting {key} in record")
                rows.append({**item, key: name})
            value = rows
    if not isinstance(value, list):
        raise ValueError(f"expected a list or a map by {key}")
    return value


def _check_record(item: Any) -> None:
    if not isinstance(item, dict):
        raise ValueError("each record must be an object")


def _merge_record(section: str, current: dict[str, Record], item: Record) -> None:
    _check_record(item)
    allowed = FIELDS[section]
    key = allowed[0]
    name = _text(item.get(key), True)
    if set(item) - set(allowed):
        raise ValueError(f"{section} accepts {', '.join(allowed)}")
    prior = current.get(name, {})
    record = {**prior, **item, key: name}
    for k, value in record.items():
        if k in {"verified_exists", "is_assumption", "plateaued"}:
            if not isinstance(value, bool):
                raise ValueError(f"{k} must be boolean")
        elif k == "size_bytes":
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("size_bytes must be a nonnegative integer or null")
        elif k.endswith("_value") or (k == "value" and not isinstance(value, str)):
            if value is not None and (type(value) not in (float, int) or not math.isfinite(value)):
                raise ValueError(f"{k} must be finite or null")
        else:
            record[k] = _text(value)
    if section == "deliverables":
        record.setdefault("verified_exists", False)
        record.setdefault("size_bytes", None)
        record.setdefault("format", name.rsplit("/", 1)[-1].rpartition(".")[2] or "unspecified")
    elif section == "hard_constraints":
        _text(record.get("description"), True)
        if prior and any(record.get(k) != prior.get(k)
                         for k in ("description", "limit_expr", "unit", "source_ref")):
            record["status"] = item.get("status", "unverified")
            record["evidence"] = item.get("evidence", "")
        if record.setdefault("status", "pending") not in STATUSES:
            raise ValueError("invalid hard constraint status")
        if prior.get("status") != record["status"] and not item.get("evidence"):
            record.pop("evidence", None)
        if record["status"] == "pass" and not record.get("evidence"):
            raise ValueError("a pass requires evidence")
    elif section == "parameters":
        if "value" not in record:
            raise ValueError("parameter needs value")
        record.setdefault("is_assumption", not bool(record.get("source_ref")))
    else:
        if record.get("direction") not in {"min", "max"}:
            raise ValueError("direction must be min or max")
        if prior and any(prior.get(k) != record.get(k) for k in ("direction", "unit")):
            raise ValueError("use a distinct metric for a new direction or unit")
        best = min if record["direction"] == "min" else max
        values = [x for x in (prior.get("best_value"), record.get("best_value"),
                              record.get("current_value")) if x is not None]
        if values:
            record["best_value"] = best(values)
    current[name] = record


@dataclass
class EngineeringLedger:
    task_summary: str = ""
    domain_tags: list[str] = field(default_factory=list)
    deliverables: dict[str, Record] = field(default_factory=dict)
    hard_constraints: dict[str, Record] = field(default_factory=dict)
    soft_constraints: dict[str, Record] = field(default_factory=dict)
    objectives: dict[str, Record] = field(default_factory=dict)
    parameters: dict[str, Record] = field(default_factory=dict)
    files_index: dict[str, str] = field(default_factory=dict)
    decisions: list[str] = field(default_factory=list)
    open_risks: list[str] = field(default_factory=list)

    def apply_update(self, payload: dict) -> str:
        """Apply an entire patch atomically. No deletion by omission."""
        candidate = deepcopy(self)
        try:
            if not isinstance(payload, dict) or not payload:
                raise ValueError("expected a non-empty object")
            for section, value in payload.items():
                if section in FIELDS:
                    for item in _entries(value, FIELDS[section][0]):
                        _merge_record(section, getattr(candidate, section), item)
                elif section == "task_summary":
                    candidate.task_summary = _text(value, True)
                elif section == "files_index" and isinstance(value, dict):
                    candidate.files_index.update({_text(k, True): _text(v, True)
                                                  for k, v in value.items()})
                elif section in {"decisions", "domain_tags", "open_risks"} and isinstance(value, list):
                    dest = getattr(candidate, section)
                    for entry in value:
                        if section == "decisions" and isinstance(entry, dict):
                            entry = (_text(entry.get("decision"), True) + " — " +
                                     _text(entry.get("rationale"), True))
                        text = _text(entry, True)
                        if text not in dest:
                            dest.append(text)
                elif section == "resolved_risks" and isinstance(value, list):
                    for entry in value:
                        candidate.open_risks.remove(_text(entry, True))
                else:
                    raise ValueError(f"unknown field or wrong type: {section}")
        except (TypeError, ValueError, OverflowError) as exc:
            return f"ERROR: ledger unchanged. {exc}"
        self.__dict__.update(candidate.__dict__)
        stats = self.hard_constraint_stats()
        return (f"Ledger updated. {stats['pass']}/{stats['total']} hard checks passed, "
                f"{len(self.deliverables)} deliverables, {len(self.objectives)} objectives.")

    def hard_constraint_stats(self) -> dict[str, int]:
        counts = Counter(x["status"] for x in self.hard_constraints.values())
        return {"total": len(self.hard_constraints), **{s: counts[s] for s in STATUSES}}

    def unresolved_hard_constraints(self) -> list[Record]:
        return [dict(item) for item in self.hard_constraints.values() if item["status"] != "pass"]

    def to_dict(self) -> dict:
        return asdict(self)

    def render_markdown(self, max_chars: int = 6000) -> str:
        """Prioritize unresolved requirements. Full records remain in read_ledger."""
        lines = ["## Engineering ledger", self.task_summary[:600], ", ".join(self.domain_tags)]
        sections = ["hard_constraints", "deliverables", "parameters", "objectives",
                    "soft_constraints", "open_risks", "decisions", "files_index"]
        for section in sections:
            items = getattr(self, section)
            if not items:
                continue
            lines.append("### " + section)
            if section in FIELDS:
                records = list(items.values())
                if section == "hard_constraints":
                    records.sort(key=lambda r: r["status"] == "pass")
                for row in records:
                    lines.append("- " + " | ".join(f"{k}={row[k]}" for k in FIELDS[section]
                                                   if k in row and row[k] not in ("", None)))
            elif section == "files_index":
                lines.extend(f"- {k}: {v}" for k, v in items.items())
            else:
                lines.extend("- " + v for v in items)
        text = "\n".join(filter(None, lines))
        if len(text) <= max_chars:
            return text
        note = "\n[More records in read_ledger. Page by offset.]"
        return (text[:max(0, max_chars - len(note))] + note)[:max(0, max_chars)]


class StallDetector:
    """Signal repeated failures and short cycles once, with a cooldown."""

    def __init__(self, window: int = 10):
        self.calls: deque[tuple[str, str]] = deque(maxlen=window)
        self.failures: deque[tuple[str, str] | None] = deque(maxlen=window)
        self.cooldown = 0

    def observe(self, tool_name: str, args: dict, result: str, is_error: bool = False) -> str:
        normalized = json.dumps(args, sort_keys=True, separators=(",", ":"), default=str)
        call = (tool_name, hashlib.sha256(normalized.encode()).hexdigest())
        self.calls.append(call)
        error = is_error or result.lower().startswith(("error", "traceback", "timed out"))
        sig = re.sub(r"\b(?:0x[0-9a-f]+|\d+)\b|\s+", " ", result.lower()[:500]).strip()
        failure = (tool_name, sig) if error else None
        self.failures.append(failure)
        if self.cooldown:
            self.cooldown -= 1
            return ""
        recent = list(self.calls)
        if failure and (self.failures.count(failure) >= 3 or recent[-2:] == [call, call]):
            hint = "Repeated failure. Read the error and inspect prerequisites before changing approach."
        elif len(recent) >= 6 and recent[-6:-4] == recent[-4:-2] == recent[-2:]:
            hint = "Repeating tool cycle. Compare the last two states and try a smaller independent check."
        elif recent[-3:] == [call] * 3:
            hint = "Identical calls. Use the existing result or change the inputs."
        else:
            return ""
        self.cooldown = 3
        return hint
