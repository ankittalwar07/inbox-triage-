"""LiteLLM wrapper.

All completions in this codebase go through `complete_structured`. It:
- resolves a tier (`tier-small` | `tier-quality`) to a model from config/models.yaml
- walks fallbacks on rate-limit / provider errors
- uses Instructor for retry-on-JSON-parse-failure
- accounts for tokens + cost, persisting one row per call to triage.db
- opts the drafting system prompt into Anthropic prompt caching
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import instructor
import litellm
import yaml
from pydantic import BaseModel

from .schemas import LLMCallLog
from .storage import log_llm_call

logger = logging.getLogger(__name__)

litellm.drop_params = True  # silently drop unsupported params per provider

T = TypeVar("T", bound=BaseModel)

Tier = Literal["tier-small", "tier-quality"]
Stage = Literal["classification", "drafting", "digest", "voice_distill"]


@dataclass(frozen=True)
class ModelSpec:
    model: str
    input_cost_per_mtok: float
    output_cost_per_mtok: float
    supports_prompt_caching: bool = False


@dataclass(frozen=True)
class TierSpec:
    primary: ModelSpec
    fallbacks: tuple[ModelSpec, ...]

    def chain(self) -> tuple[ModelSpec, ...]:
        return (self.primary, *self.fallbacks)


@dataclass(frozen=True)
class ModelsConfig:
    tiers: dict[str, TierSpec]
    retries_max_attempts: int
    escalate_to_quality_after: int
    daily_total_usd: float
    classification_body_tokens: int
    drafting_body_tokens: int
    reply_chain_max_turns: int

    def tier(self, name: Tier) -> TierSpec:
        if name not in self.tiers:
            raise KeyError(f"Unknown tier: {name}")
        return self.tiers[name]


_CONFIG_CACHE: ModelsConfig | None = None


def load_config(path: str | Path = "config/models.yaml") -> ModelsConfig:
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None:
        return _CONFIG_CACHE
    with open(path) as f:
        raw = yaml.safe_load(f)
    tiers: dict[str, TierSpec] = {}
    for name, body in raw["tiers"].items():
        primary = ModelSpec(**body["primary"])
        fallbacks = tuple(ModelSpec(**fb) for fb in body.get("fallbacks", []))
        tiers[name] = TierSpec(primary=primary, fallbacks=fallbacks)
    budgets = raw.get("budgets", {})
    retries = raw.get("retries", {})
    _CONFIG_CACHE = ModelsConfig(
        tiers=tiers,
        retries_max_attempts=int(retries.get("max_attempts", 3)),
        escalate_to_quality_after=int(retries.get("escalate_to_quality_after", 3)),
        daily_total_usd=float(budgets.get("daily_total_usd", 0.15)),
        classification_body_tokens=int(budgets.get("classification_body_tokens", 1500)),
        drafting_body_tokens=int(budgets.get("drafting_body_tokens", 4000)),
        reply_chain_max_turns=int(budgets.get("reply_chain_max_turns", 3)),
    )
    return _CONFIG_CACHE


def _is_anthropic(model: str) -> bool:
    return model.startswith("anthropic/")


def _enable_caching_on_system(messages: list[dict], spec: ModelSpec) -> list[dict]:
    """For Anthropic models with caching, mark the system message as ephemeral cache.

    Same cache key is reused across all drafts in a daily batch because the
    drafting system prompt + voice_spec are byte-identical per run.
    """
    if not (spec.supports_prompt_caching and _is_anthropic(spec.model)):
        return messages
    patched: list[dict] = []
    for m in messages:
        if m.get("role") == "system" and isinstance(m.get("content"), str):
            patched.append(
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": m["content"],
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                }
            )
        else:
            patched.append(m)
    return patched


def _cost_usd(
    spec: ModelSpec, input_tokens: int, output_tokens: int, cached_input_tokens: int
) -> float:
    # Cached input tokens billed at provider's reduced rate; Anthropic ~10% of base.
    # We don't have a per-provider cached rate in YAML, so approximate uniformly.
    billed_input = max(input_tokens - cached_input_tokens, 0)
    cached_rate_factor = 0.1
    return (
        billed_input * spec.input_cost_per_mtok / 1_000_000
        + cached_input_tokens * spec.input_cost_per_mtok * cached_rate_factor / 1_000_000
        + output_tokens * spec.output_cost_per_mtok / 1_000_000
    )


def _extract_usage(response: Any) -> tuple[int, int, int]:
    """Returns (input_tokens, output_tokens, cached_input_tokens)."""
    usage = getattr(response, "usage", None) or {}
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    elif not isinstance(usage, dict):
        usage = dict(usage) if usage else {}
    in_tok = int(usage.get("prompt_tokens", 0) or 0)
    out_tok = int(usage.get("completion_tokens", 0) or 0)
    cached = 0
    details = usage.get("prompt_tokens_details") or {}
    if isinstance(details, dict):
        cached = int(details.get("cached_tokens", 0) or 0)
    # LiteLLM also surfaces Anthropic's cache_read_input_tokens on the raw response.
    cached = cached or int(usage.get("cache_read_input_tokens", 0) or 0)
    return in_tok, out_tok, cached


def complete_structured(
    *,
    tier: Tier,
    stage: Stage,
    response_model: type[T],
    messages: list[dict],
    max_tokens: int = 1024,
    temperature: float = 0.2,
) -> T:
    """Run a structured completion against the given tier with fallbacks.

    Walks tier.chain() on RateLimitError / APIError. Instructor handles
    JSON-parse retries up to retries.max_attempts inside each attempt.

    For drafting, the caller is responsible for putting the cacheable content
    (system prompt + voice_spec) in the `system` role — this function turns
    that into Anthropic ephemeral cache when the resolved model supports it.
    """
    cfg = load_config()
    tier_spec = cfg.tier(tier)
    last_error: Exception | None = None

    for spec in tier_spec.chain():
        patched_messages = _enable_caching_on_system(messages, spec)
        client = instructor.from_litellm(litellm.completion)
        start = time.perf_counter()
        try:
            result, raw = client.chat.completions.create_with_completion(
                model=spec.model,
                messages=patched_messages,
                response_model=response_model,
                max_tokens=max_tokens,
                temperature=temperature,
                max_retries=cfg.retries_max_attempts,
            )
        except (litellm.RateLimitError, litellm.APIError, litellm.APIConnectionError) as e:
            latency_ms = int((time.perf_counter() - start) * 1000)
            logger.warning("LLM call failed on %s (%s), falling back: %s", spec.model, tier, e)
            log_llm_call(
                LLMCallLog(
                    tier=tier,
                    model=spec.model,
                    stage=stage,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    latency_ms=latency_ms,
                    success=False,
                    error=f"{type(e).__name__}: {e}",
                )
            )
            last_error = e
            continue
        except Exception as e:
            latency_ms = int((time.perf_counter() - start) * 1000)
            log_llm_call(
                LLMCallLog(
                    tier=tier,
                    model=spec.model,
                    stage=stage,
                    input_tokens=0,
                    output_tokens=0,
                    cost_usd=0.0,
                    latency_ms=latency_ms,
                    success=False,
                    error=f"{type(e).__name__}: {e}",
                )
            )
            last_error = e
            # JSON parse / validation failures bubble out as unhandled inside Instructor's
            # retry loop. We let them escalate to the next fallback model in the chain.
            continue

        latency_ms = int((time.perf_counter() - start) * 1000)
        in_tok, out_tok, cached = _extract_usage(raw)
        cost = _cost_usd(spec, in_tok, out_tok, cached)
        log_llm_call(
            LLMCallLog(
                tier=tier,
                model=spec.model,
                stage=stage,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_input_tokens=cached,
                cost_usd=cost,
                latency_ms=latency_ms,
                success=True,
            )
        )
        return result

    raise RuntimeError(
        f"All models in {tier} failed. Last error: {last_error!r}"
    )


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Cheap-and-correct truncation using tiktoken's cl100k_base.

    Used to cap email body length per tier budget — we never want a single
    massive newsletter to blow the per-call budget.
    """
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        toks = enc.encode(text)
        if len(toks) <= max_tokens:
            return text
        return enc.decode(toks[:max_tokens]) + "\n[...truncated]"
    except Exception:
        # Approximate fallback: ~4 chars/token
        cap = max_tokens * 4
        return text[:cap] + ("\n[...truncated]" if len(text) > cap else "")


def assert_under_daily_budget() -> None:
    """Called by agent.py before each new call. Raises if the soft cap is hit."""
    from datetime import datetime, timedelta

    cfg = load_config()
    since = (datetime.utcnow() - timedelta(hours=24)).isoformat()
    from .storage import daily_cost_usd

    spent = daily_cost_usd(since)
    if spent >= cfg.daily_total_usd:
        raise RuntimeError(
            f"Daily LLM budget exceeded: ${spent:.4f} >= ${cfg.daily_total_usd:.4f}"
        )
