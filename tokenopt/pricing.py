"""Per-model pricing registry and cost estimation.

Prices are USD per **million** tokens, split by input and output, as published
by providers. The registry is data, not policy: update or extend it freely via
:func:`register_model`.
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

    def cost(self, input_tokens: int, output_tokens: int = 0) -> float:
        """Cost in USD for a call with the given token counts."""
        return (
            input_tokens * self.input_per_mtok
            + output_tokens * self.output_per_mtok
        ) / 1_000_000


MODEL_PRICING: Dict[str, ModelPrice] = {}


def register_model(price: ModelPrice) -> None:
    """Add or replace a model in the pricing registry."""
    MODEL_PRICING[price.name] = price


for _p in [
    # Anthropic
    ModelPrice("claude-haiku-4-5", 1.00, 5.00, 200_000, tier=1),
    ModelPrice("claude-sonnet-4-5", 3.00, 15.00, 200_000, tier=2),
    ModelPrice("claude-opus-4-5", 5.00, 25.00, 200_000, tier=3),
    # OpenAI
    ModelPrice("gpt-4o-mini", 0.15, 0.60, 128_000, tier=1),
    ModelPrice("gpt-4o", 2.50, 10.00, 128_000, tier=2),
    ModelPrice("gpt-4.1", 2.00, 8.00, 1_000_000, tier=2),
    ModelPrice("o3", 2.00, 8.00, 200_000, tier=3),
    # Google
    ModelPrice("gemini-2.0-flash", 0.10, 0.40, 1_000_000, tier=1),
    ModelPrice("gemini-2.5-pro", 1.25, 10.00, 1_000_000, tier=3),
    # Open-weight (typical hosted rates)
    ModelPrice("llama-3.3-70b", 0.60, 0.60, 128_000, tier=2),
    ModelPrice("mixtral-8x7b", 0.24, 0.24, 32_000, tier=1),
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
