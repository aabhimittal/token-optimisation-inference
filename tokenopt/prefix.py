"""Prefix-cache-aware prompt layout.

Every major provider now caches the KV state of a prompt *prefix* and charges
a fraction of the normal rate to replay it. The discount is large -- up to 90%
of input cost -- but it is all-or-nothing and it is positional: the cache hits
only on a byte-identical prefix, and it stops at the first character that
differs.

That makes prompt *ordering* an economic decision, and it is the one people
get wrong. A system prompt that opens with "Current date: 2026-08-19" or a
per-request trace id can never be cached: one volatile token at position 12
invalidates the 8,000 stable tokens behind it, silently, with no error and no
warning. The bill just stays high.

This module treats the prompt as an ordered list of segments tagged by how
often they change, hoists the stable ones to the front, flags the
cache-busting patterns that would poison a prefix, and quantifies what the
resulting layout is worth over a realistic number of calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional, Sequence

from tokenopt.pricing import ModelPrice, get_model
from tokenopt.tokenizer import count_tokens


class Volatility(IntEnum):
    """How often a prompt segment changes. Lower sorts earlier."""

    STATIC = 0       # system prompt, tool schemas, few-shot examples
    SEMI_STATIC = 1  # retrieved documents, user profile, session context
    VOLATILE = 2     # the current question, timestamps, request ids


# Patterns that make a "static" segment silently uncacheable.
_CACHE_BUSTERS = [
    (r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", "an embedded timestamp"),
    (r"\bcurrent (?:date|time)\b\s*[:=]", "a current-date header"),
    (r"\b[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}\b", "a UUID"),
    (r"\b(?:request|trace|correlation|session)[_ -]?id\b\s*[:=]", "a request id"),
    (r"\b1[6-9]\d{8}\b", "a Unix epoch timestamp"),
    (r"\brandom\b|\bnonce\b", "a nonce"),
]

_COMPILED_BUSTERS = [(re.compile(p, re.IGNORECASE), why) for p, why in _CACHE_BUSTERS]


@dataclass
class Segment:
    """One addressable piece of a prompt."""

    text: str
    volatility: Volatility = Volatility.VOLATILE
    label: str = ""
    tokens: int = field(init=False)

    def __post_init__(self) -> None:
        self.tokens = count_tokens(self.text)


@dataclass
class CacheEconomics:
    """What a cacheable prefix is worth over a run of calls."""

    calls: int
    cost_without_cache: float
    cost_with_cache: float
    break_even_calls: Optional[int]

    @property
    def savings(self) -> float:
        return self.cost_without_cache - self.cost_with_cache

    @property
    def savings_pct(self) -> float:
        if self.cost_without_cache == 0:
            return 0.0
        return 100 * self.savings / self.cost_without_cache


@dataclass
class PrefixPlan:
    """A cache-optimised segment ordering."""

    segments: List[Segment]
    cache_breakpoint: int          # segments[:cache_breakpoint] are cacheable
    cacheable_tokens: int
    volatile_tokens: int
    warnings: List[str] = field(default_factory=list)
    model: Optional[ModelPrice] = None

    @property
    def cacheable(self) -> bool:
        """Whether the prefix is actually long enough for the provider to cache."""
        return self.cache_breakpoint > 0

    def render(self, separator: str = "\n\n") -> str:
        """The full prompt in cache-optimal order."""
        return separator.join(s.text for s in self.segments)

    def render_prefix(self, separator: str = "\n\n") -> str:
        """Just the cacheable prefix -- what you mark with ``cache_control``."""
        return separator.join(
            s.text for s in self.segments[: self.cache_breakpoint]
        )

    def render_suffix(self, separator: str = "\n\n") -> str:
        """The uncacheable remainder, which must stay last."""
        return separator.join(
            s.text for s in self.segments[self.cache_breakpoint :]
        )

    def describe(self) -> str:
        lines = []
        if self.cacheable:
            lines.append(
                f"cacheable prefix: {self.cacheable_tokens} tokens "
                f"({self.cache_breakpoint}/{len(self.segments)} segments); "
                f"{self.volatile_tokens} tokens stay volatile"
            )
        else:
            lines.append(
                f"no cacheable prefix: only {self.cacheable_tokens} stable "
                f"tokens, below the "
                f"{self.model.min_cacheable_tokens if self.model else 0}-token "
                f"provider minimum"
            )
        lines.extend(f"warning: {w}" for w in self.warnings)
        return "\n".join(lines)


def find_cache_busters(segment: Segment) -> List[str]:
    """Report volatile patterns that would poison a cacheable segment."""
    found = []
    for pattern, why in _COMPILED_BUSTERS:
        if pattern.search(segment.text):
            found.append(why)
    return found


def plan_prefix(
    segments: Sequence[Segment],
    model: str = "claude-sonnet-4-5",
) -> PrefixPlan:
    """Reorder *segments* so the cacheable prefix is as long as possible.

    Segments are stably sorted by volatility, so ordering within a tier -- and
    therefore document coherence -- is preserved. The cache breakpoint is
    placed after the last non-volatile segment, provided the accumulated
    prefix clears the provider's minimum cacheable length.

    Segments tagged STATIC or SEMI_STATIC that contain cache-busting content
    are demoted to VOLATILE: a prefix that cannot hit is worse than no prefix,
    because on Anthropic-style pricing you pay the 1.25x write surcharge on
    every single call and never collect the discount.
    """
    price = get_model(model)
    warnings: List[str] = []

    adjusted: List[Segment] = []
    for seg in segments:
        busters = find_cache_busters(seg) if seg.volatility < Volatility.VOLATILE else []
        if busters:
            warnings.append(
                f"segment {seg.label or '<unlabelled>'!s} contains "
                f"{', '.join(busters)}; demoted to VOLATILE so it cannot "
                f"poison the cacheable prefix"
            )
            demoted = Segment(seg.text, Volatility.VOLATILE, seg.label)
            adjusted.append(demoted)
        else:
            adjusted.append(seg)

    ordered = sorted(adjusted, key=lambda s: s.volatility)  # stable

    stable = [s for s in ordered if s.volatility < Volatility.VOLATILE]
    stable_tokens = sum(s.tokens for s in stable)
    volatile_tokens = sum(s.tokens for s in ordered) - stable_tokens

    breakpoint_idx = len(stable)
    if not price.supports_caching:
        warnings.append(
            f"{price.name} exposes no prefix cache; ordering still helps if "
            f"you later switch providers, but there is no discount today"
        )
        breakpoint_idx = 0
    elif stable_tokens < price.min_cacheable_tokens:
        warnings.append(
            f"stable prefix is {stable_tokens} tokens, below {price.name}'s "
            f"{price.min_cacheable_tokens}-token minimum; caching will not "
            f"engage. Consider inlining more static context (tool schemas, "
            f"few-shot examples) to clear the floor"
        )
        breakpoint_idx = 0

    return PrefixPlan(
        segments=ordered,
        cache_breakpoint=breakpoint_idx,
        cacheable_tokens=stable_tokens if breakpoint_idx else stable_tokens,
        volatile_tokens=volatile_tokens,
        warnings=warnings,
        model=price,
    )


def cache_economics(
    plan: PrefixPlan,
    calls: int,
    output_tokens: int = 500,
    model: Optional[str] = None,
) -> CacheEconomics:
    """Cost of running *plan* for *calls* requests, with and without caching.

    Assumes one cache write on the first call and hits thereafter -- the
    steady state for a hot prompt. ``break_even_calls`` is the first call
    count at which caching is cheaper overall; it is ``None`` when caching
    never pays (no provider support, or a prefix below the minimum).
    """
    price = get_model(model) if model else (plan.model or get_model("claude-sonnet-4-5"))
    total_input = plan.cacheable_tokens + plan.volatile_tokens

    without = calls * price.cost(total_input, output_tokens)

    if not plan.cacheable or not price.supports_caching:
        return CacheEconomics(
            calls=calls,
            cost_without_cache=without,
            cost_with_cache=without,
            break_even_calls=None,
        )

    def with_cache(n: int) -> float:
        if n <= 0:
            return 0.0
        first = price.cached_cost(
            plan.cacheable_tokens, plan.volatile_tokens, output_tokens, write=True
        )
        rest = price.cached_cost(
            plan.cacheable_tokens, plan.volatile_tokens, output_tokens, write=False
        )
        return first + (n - 1) * rest

    break_even = None
    for n in range(1, 1001):
        if with_cache(n) <= n * price.cost(total_input, output_tokens):
            break_even = n
            break

    return CacheEconomics(
        calls=calls,
        cost_without_cache=without,
        cost_with_cache=with_cache(calls),
        break_even_calls=break_even,
    )


def longest_common_prefix(texts: Sequence[str]) -> str:
    """The longest literal prefix shared by every string in *texts*.

    Useful for auditing prompts you already send in production: run a sample
    of real requests through this to see how much of a cacheable prefix you
    have today, before restructuring anything.
    """
    if not texts:
        return ""
    shortest = min(texts, key=len)
    for i, ch in enumerate(shortest):
        if any(t[i] != ch for t in texts):
            return shortest[:i]
    return shortest


def audit_prompts(
    prompts: Sequence[str],
    model: str = "claude-sonnet-4-5",
) -> dict:
    """Measure the cacheable-prefix potential of prompts you already send."""
    price = get_model(model)
    shared = longest_common_prefix(prompts)
    shared_tokens = count_tokens(shared)
    avg_tokens = (
        sum(count_tokens(p) for p in prompts) / len(prompts) if prompts else 0
    )
    return {
        "prompts": len(prompts),
        "shared_prefix_tokens": shared_tokens,
        "average_prompt_tokens": round(avg_tokens, 1),
        "shared_fraction": (shared_tokens / avg_tokens) if avg_tokens else 0.0,
        "meets_minimum": shared_tokens >= price.min_cacheable_tokens,
        "model_minimum": price.min_cacheable_tokens,
    }
