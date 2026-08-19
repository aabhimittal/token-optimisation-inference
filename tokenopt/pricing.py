"""Per-model pricing registry and cost estimation.

Prices are USD per **million** tokens, split by input and output, as published
by providers. The registry is data, not policy: update or extend it freely via
:func:`register_model`.

Models also carry prompt-caching economics, which
:mod:`tokenopt.prefix` uses to decide whether a cacheable prefix is worth
building:

- ``cache_write_multiplier`` -- surcharge on the first (cache-populating) call.
- ``cache_read_multiplier`` -- discount on subsequent cache hits.
- ``min_cacheable_tokens`` -- providers refuse to cache prefixes shorter than
  this, so a "cacheable" prefix below the floor is worth exactly nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class ModelPrice:
    """Pricing and capability metadata for one model."""

    name: str
    input_per_mtok: float
    output_per_mtok: float
    context_window: int
    # Capability tier used by the router: 1 = light, 2 = general, 3 = frontier.
    tier: int
    # Prompt-caching economics. Defaults follow Anthropic's published model:
    # writes cost 1.25x, reads cost 0.1x, minimum cacheable prefix 1024 tokens.
    cache_write_multiplier: float = 1.25
    cache_read_multiplier: float = 0.10
    min_cacheable_tokens: int = 1024
    supports_caching: bool = True

    def cost(self, input_tokens: int, output_tokens: int = 0) -> float:
        """Cost in USD for a call with the given token counts."""
        return (
            input_tokens * self.input_per_mtok
            + output_tokens * self.output_per_mtok
        ) / 1_000_000

    def cached_cost(
        self,
        cached_input_tokens: int,
        fresh_input_tokens: int,
        output_tokens: int = 0,
        write: bool = False,
    ) -> float:
        """Cost when *cached_input_tokens* are served from the prefix cache.

        Set ``write=True`` for the call that populates the cache; it pays the
        write surcharge instead of the read discount.
        """
        if not self.supports_caching:
            return self.cost(cached_input_tokens + fresh_input_tokens, output_tokens)
        multiplier = (
            self.cache_write_multiplier if write else self.cache_read_multiplier
        )
        return (
            cached_input_tokens * self.input_per_mtok * multiplier
            + fresh_input_tokens * self.input_per_mtok
            + output_tokens * self.output_per_mtok
        ) / 1_000_000


MODEL_PRICING: Dict[str, ModelPrice] = {}


def register_model(price: ModelPrice) -> None:
    """Add or replace a model in the pricing registry."""
    MODEL_PRICING[price.name] = price


for _p in [
    # Anthropic
    ModelPrice("claude-haiku-4-5", 1.00, 5.00, 200_000, tier=1,
               min_cacheable_tokens=2048),
    ModelPrice("claude-sonnet-4-5", 3.00, 15.00, 200_000, tier=2),
    ModelPrice("claude-opus-4-5", 5.00, 25.00, 200_000, tier=3),
    # OpenAI -- automatic prefix caching, no write surcharge, 50% read discount.
    ModelPrice("gpt-4o-mini", 0.15, 0.60, 128_000, tier=1,
               cache_write_multiplier=1.0, cache_read_multiplier=0.50),
    ModelPrice("gpt-4o", 2.50, 10.00, 128_000, tier=2,
               cache_write_multiplier=1.0, cache_read_multiplier=0.50),
    ModelPrice("gpt-4.1", 2.00, 8.00, 1_000_000, tier=2,
               cache_write_multiplier=1.0, cache_read_multiplier=0.25),
    ModelPrice("o3", 2.00, 8.00, 200_000, tier=3,
               cache_write_multiplier=1.0, cache_read_multiplier=0.25),
    # Google
    ModelPrice("gemini-2.0-flash", 0.10, 0.40, 1_000_000, tier=1,
               cache_write_multiplier=1.0, cache_read_multiplier=0.25),
    ModelPrice("gemini-2.5-pro", 1.25, 10.00, 1_000_000, tier=3,
               cache_write_multiplier=1.0, cache_read_multiplier=0.25),
    # Open-weight (typical hosted rates; most hosts expose no prefix cache).
    ModelPrice("llama-3.3-70b", 0.60, 0.60, 128_000, tier=2,
               supports_caching=False),
    ModelPrice("mixtral-8x7b", 0.24, 0.24, 32_000, tier=1,
               supports_caching=False),
]:
    register_model(_p)


def get_model(name: str) -> ModelPrice:
    try:
        return MODEL_PRICING[name]
    except KeyError:
        raise KeyError(
            f"Unknown model {name!r}. Known models: {sorted(MODEL_PRICING)}"
        ) from None


def estimate_cost(
    input_tokens: int,
    output_tokens: int = 0,
    model: str = "claude-sonnet-4-5",
) -> float:
    """Estimated USD cost of one call to *model*."""
    return get_model(model).cost(input_tokens, output_tokens)


def cheapest_for_tier(tier: int, min_context: int = 0) -> Optional[ModelPrice]:
    """Cheapest model at or above *tier* whose context fits *min_context* tokens.

    Cost is compared on a blended 3:1 input:output token mix, which reflects
    typical chat/completion workloads.
    """
    candidates = [
        p
        for p in MODEL_PRICING.values()
        if p.tier >= tier and p.context_window >= min_context
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda p: (3 * p.input_per_mtok + p.output_per_mtok, p.tier),
    )
