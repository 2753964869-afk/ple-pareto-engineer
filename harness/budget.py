"""Monotonic phase deadlines, cache-aware usage accounting and effort routing."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager

from .config import HarnessConfig, ModelProfile

MAX_COUNT = 2**53 - 1
RANK = {"minimal": 0, "low": 1, "medium": 2, "high": 3, "xhigh": 4, "max": 4}


def clamp_effort(level: str | None, profile: ModelProfile) -> str | None:
    """Choose the nearest supported level, breaking ties toward lower spend."""
    if not profile.supported_efforts:
        return None
    desired = RANK.get(level, RANK.get(profile.default_effort, 2))
    return min(profile.supported_efforts, key=lambda x: (abs(RANK[x] - desired), RANK[x]))


def select_effort(phase: str, turn_kind: str, complexity: str, retry_streak: int,
                  profile: ModelProfile) -> str | None:
    """Base policy before operator overrides or deadline and cost pressure."""
    phase = phase.upper()
    if phase in {"FAST_PATH", "COMPACT", "WRAP_UP"} or complexity == "trivial":
        target = "low" if retry_streak == 0 else "medium"
    elif turn_kind in {"io", "lookup", "summary"} and not retry_streak:
        target = "low"
    elif phase == "RECON":
        target = "medium"
    elif complexity == "complex" and (phase in {"PLAN", "VERIFY"} or retry_streak >= 2):
        target = "xhigh"
    elif phase in {"PLAN", "REPAIR", "VERIFY", "OPTIMIZE"} or complexity == "complex" or retry_streak:
        target = "high"
    else:
        target = "medium"
    return clamp_effort(target, profile)


class BudgetTracker:
    def __init__(self, config: HarnessConfig, timeout_sec: float = 21_600):
        self.config = config
        self.start = time.monotonic()
        self.total = max(0.0, timeout_sec)
        self.deadline = self.start + self.total
        self.finish_margin = min(15.0, self.total * 0.03)
        self.phase_deadline = self.deadline
        self.phase_seconds: Counter[str] = Counter()
        self.phase_caps: Counter[str] = Counter()
        self.efforts: Counter[str] = Counter()
        self.input_tokens = self.cache_read_tokens = self.output_tokens = 0
        self.estimated_cost_usd = config.profile.estimate(0, 0, 0)
        self.calls = self.retries = self.compactions = self.verifier_rounds = 0
        self.stall_interventions = self.missing_usage = 0

    def time_left(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def remaining(self) -> float:
        return max(0.0, min(self.time_left() - self.finish_margin,
                            self.phase_deadline - time.monotonic()))

    @contextmanager
    def phase(self, name: str, cap: float) -> Iterator[None]:
        start, old = time.monotonic(), self.phase_deadline
        cap = min(max(0.0, cap), self.remaining())
        self.phase_deadline = start + cap
        self.phase_caps[name] += cap
        try:
            yield
        finally:
            self.phase_seconds[name] += time.monotonic() - start
            self.phase_deadline = old

    @property
    def cost_fraction(self) -> float:
        target = self.config.cost_budget_usd
        return (self.estimated_cost_usd or 0) / target if target > 0 else 0.0

    @property
    def tight(self) -> bool:
        return self.cost_fraction >= 0.85 or self.time_left() < self.total * 0.10

    def select_effort(self, phase: str, turn_kind: str, complexity: str,
                      retry_streak: int = 0, profile: ModelProfile | None = None) -> str | None:
        p = profile or self.config.profile
        if not p.supported_efforts:
            return None
        target = self.config.reasoning_effort
        if target == "dynamic":
            target = (select_effort(phase, turn_kind, complexity, retry_streak, p)
                      if self.config.enable_effort_routing else p.default_effort)
        # A fixed override controls normal turns. Deadline safety always applies.
        if self.cost_fraction >= 1 or self.time_left() <= self.total * 0.05:
            return clamp_effort("low", p)
        if self.tight and RANK.get(target, 3) > 2:
            target = "medium"
        return clamp_effort(target, p)

    def record_usage(self, input_tokens: int, output_tokens: int, cache_read_tokens: int,
                     effort: str | None = None) -> None:
        self.calls += 1
        self.efforts[effort or "default"] += 1
        self.input_tokens += input_tokens
        self.cache_read_tokens += cache_read_tokens
        self.output_tokens += output_tokens
        self.estimated_cost_usd = self.config.profile.estimate(
            self.input_tokens, self.cache_read_tokens, self.output_tokens
        )

    def summary(self) -> dict:
        return {
            "model": self.config.model_name,
            "seconds": round(time.monotonic() - self.start, 3),
            "phase_seconds": {k: round(v, 3) for k, v in self.phase_seconds.items()},
            "phase_caps": {k: round(v, 3) for k, v in self.phase_caps.items()},
            "efforts": dict(self.efforts),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "estimated_cost_usd": self.estimated_cost_usd,
            "calls": self.calls, "missing_usage": self.missing_usage,
            "retries": self.retries, "compactions": self.compactions,
            "verifier_rounds": self.verifier_rounds,
            "stall_interventions": self.stall_interventions,
        }
