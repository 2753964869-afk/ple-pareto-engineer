"""Model capabilities and per-session configuration. No global SDK state."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

DEFAULT_MODEL = "gemini-4-neon"
STANDARD = ("low", "medium", "high")
EXTENDED = STANDARD + ("xhigh",)
MAXIMUM = STANDARD + ("max",)


@dataclass(frozen=True, slots=True)
class ModelProfile:
    # Windows other than the documented limits are conservative working bounds.
    context_window: int = 131_072
    default_max_output: int = 16_384
    compact_at_tokens: int = 90_000
    supported_efforts: tuple[str, ...] = ()
    default_effort: str | None = None
    needs_cache_control: bool = False
    uses_responses_api: bool = False
    input_price_per_m: float | None = None
    cached_input_price_per_m: float | None = None
    output_price_per_m: float | None = None

    def estimate(self, inputs: int, cached: int, outputs: int) -> float | None:
        """Approximate USD. Input already includes the cache reads."""
        if self.input_price_per_m is None or self.output_price_per_m is None:
            return None
        cached = min(inputs, max(0, cached))
        cache_rate = self.cached_input_price_per_m
        return (
            (inputs - cached) * self.input_price_per_m
            + cached * (self.input_price_per_m if cache_rate is None else cache_rate)
            + outputs * self.output_price_per_m
        ) / 1_000_000


def _gemini(efforts: tuple[str, ...], rates: tuple[float, float, float]) -> ModelProfile:
    return ModelProfile(
        1_048_576, 65_536, 220_000, efforts, "high",
        input_price_per_m=rates[0], cached_input_price_per_m=rates[1],
        output_price_per_m=rates[2],
    )


# Approximate global list prices in USD per million tokens, excluding tiering,
# promotions and cache writes. See https://cloud.google.com/model-garden/pricing
# Leave missing prices unknown. Never plot an unpriced run as free.
PROFILES: dict[str, ModelProfile] = {
    "gemini-4-neon": _gemini(EXTENDED, (3, 0.15, 15)),
    "gemini-4-hydrogen": _gemini(EXTENDED, (1.5, 0.075, 7.5)),
    "gemini-helium": _gemini(("minimal",) + EXTENDED, (1.5, 0.075, 7.5)),
    "gemini-4-argon": _gemini(STANDARD, (4, 0.20, 20)),
    "gemini-4-carbon": _gemini(STANDARD, (4, 0.20, 20)),
    "gemini-3.8-flash": _gemini(STANDARD, (1.5, 0.15, 7.5)),
    "gemini-3.1-pro-preview": _gemini(("low", "high"), (2, 0.20, 12)),
    "claude-opus-5-5": ModelProfile(
        200_000, 32_000, 140_000, MAXIMUM, "high", needs_cache_control=True,
        input_price_per_m=4, cached_input_price_per_m=0.20, output_price_per_m=20,
    ),
    # Illustrative open-model hosting rates (sources in README). No cache
    # discount assumed for GPT OSS. Actual sponsored accounting may differ.
    "gpt-oss-120b": ModelProfile(
        supported_efforts=STANDARD, default_effort="medium",
        input_price_per_m=0.33, cached_input_price_per_m=0.33, output_price_per_m=0.71,
    ),
    "glm-5.2": ModelProfile(
        supported_efforts=MAXIMUM, default_effort="high",
        input_price_per_m=1.4, cached_input_price_per_m=0.26, output_price_per_m=4.4,
    ),
    "gemma-4-26b": ModelProfile(
        input_price_per_m=0.10, cached_input_price_per_m=0.05, output_price_per_m=0.30,
    ),
    "llama-4-maverick": ModelProfile(
        input_price_per_m=0.35, cached_input_price_per_m=0.17, output_price_per_m=1.0,
    ),
}


def get_profile(model: str) -> ModelProfile:
    """Accept both the provider-qualified API and the served MODEL_NAME."""
    name = model.lower().rsplit("/", 1)[-1]
    if name in PROFILES:
        return PROFILES[name]
    if name.startswith("gpt-6"):
        return ModelProfile(uses_responses_api=True, supported_efforts=EXTENDED,
                            default_effort="medium")
    if name.startswith("claude") or model.lower().startswith("anthropic/"):
        return ModelProfile(needs_cache_control=True)
    return ModelProfile()


@dataclass(frozen=True, slots=True)
class HarnessConfig:
    model_name: str = DEFAULT_MODEL
    base_url: str = field(default="", repr=False)
    api_key: str = field(default="", repr=False)
    reasoning_effort: str = "dynamic"
    max_output_tokens: int = 0
    compact_at_tokens: int = 0
    max_fix_rounds: int = 2
    direct_mcp_chars: int = 32_000
    max_direct_tools: int = 96
    cost_budget_usd: float = 0
    enable_fast_path: bool = True
    enable_ledger: bool = True
    enable_verifier: bool = True
    enable_domain_skills: bool = True
    enable_effort_routing: bool = True
    enable_stall_guard: bool = True
    enable_optimizer_pass: bool = True
    trace_path: str | None = None

    @property
    def profile(self) -> ModelProfile:
        return get_profile(self.model_name)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> HarnessConfig:
        env = os.environ if environ is None else environ

        def read(key: str, default: str = "") -> str:
            return env.get(key, "").strip() or default

        def integer(key: str, default: int, low: int, high: int) -> int:
            try:
                return min(high, max(low, int(read(key, str(default)))))
            except ValueError:
                return default

        model = read("MODEL_NAME", DEFAULT_MODEL)
        p = get_profile(model)
        try:
            cost = float(read("COST_BUDGET_USD", "0"))
        except ValueError:
            cost = 0.0
        config = cls(
            model_name=model,
            base_url=read("MODEL_BASE_URL", read("OPENAI_BASE_URL")),
            api_key=read("MODEL_API_KEY", read("OPENAI_API_KEY")),
            reasoning_effort=read("REASONING_EFFORT", "dynamic").lower(),
            max_output_tokens=integer("MAX_OUTPUT_TOKENS", p.default_max_output,
                                      1, p.default_max_output),
            compact_at_tokens=integer("COMPACT_AT_TOKENS", p.compact_at_tokens,
                                      1, p.context_window),
            max_fix_rounds=integer("MAX_FIX_ROUNDS", 2, 0, 20),
            direct_mcp_chars=integer("DIRECT_MCP_CHARS", 32_000, 0, 16_000_000),
            max_direct_tools=integer("MAX_DIRECT_TOOLS", 96, 0, 96),
            cost_budget_usd=cost if math.isfinite(cost) and cost > 0 else 0.0,
            trace_path=read("TRACE_PATH") or None,
        )
        return replace(config, **{
            name: read(name.upper(), "true").lower() not in {"0", "false", "off", "no"}
            for name in cls.__slots__ if name.startswith("enable_")
        })
