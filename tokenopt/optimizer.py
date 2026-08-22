"""End-to-end optimisation pipeline.

One call that composes the toolkit: compress the instruction prompt, pack
context chunks into a token budget, route to the cheapest capable model, and
report exactly what was saved. This is the module most callers should start
with; the pieces remain importable individually for custom pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from tokenopt.budget import Chunk, PackResult, pack_context
from tokenopt.compress import CompressionLevel, CompressionResult, compress
from tokenopt.dedup import DedupeResult, dedupe_chunks
from tokenopt.pricing import get_model
from tokenopt.router import RouteDecision, route
from tokenopt.safety import SafetyReport, safe_compress
from tokenopt.tokenizer import count_tokens


@dataclass
class OptimizationReport:
    final_prompt: str
    compression: CompressionResult
    pack: Optional[PackResult]
    routing: Optional[RouteDecision]
    original_tokens: int
    final_tokens: int
    baseline_cost_usd: float
    optimized_cost_usd: float
    dedupe: Optional[DedupeResult] = None
    safety: Optional[SafetyReport] = None
    compression_downgraded: bool = False

    @property
    def tokens_saved(self) -> int:
        return self.original_tokens - self.final_tokens

    @property
    def cost_saved_usd(self) -> float:
        return self.baseline_cost_usd - self.optimized_cost_usd

    def summary(self) -> str:
        lines = [
            f"tokens: {self.original_tokens} -> {self.final_tokens} "
            f"({self.tokens_saved} saved, "
            f"{100 * self.tokens_saved / max(self.original_tokens, 1):.1f}%)",
            f"cost:   ${self.baseline_cost_usd:.6f} -> "
            f"${self.optimized_cost_usd:.6f} "
            f"(${self.cost_saved_usd:.6f} saved)",
        ]
        if self.compression.applied:
            lines.append(
                "compression passes: " + ", ".join(self.compression.applied)
            )
        if self.compression_downgraded:
            lines.append(
                "compression downgraded to preserve semantic anchors"
            )
        if self.safety is not None and not self.safety.safe:
            lines.append("safety: " + self.safety.describe())
        if self.dedupe is not None and self.dedupe.dropped:
            lines.append("dedupe: " + self.dedupe.describe())
        if self.pack is not None:
            lines.append(
                f"context: kept {len(self.pack.included)}/"
                f"{len(self.pack.included) + len(self.pack.excluded)} chunks "
                f"({self.pack.used_tokens}/{self.pack.budget} budget tokens)"
            )
        if self.routing is not None:
            lines.append(
                f"routed to: {self.routing.model.name} "
                f"(tier {self.routing.tier}; "
                + "; ".join(self.routing.reasons)
                + ")"
            )
        return "\n".join(lines)


def optimize(
    prompt: str,
    context_chunks: Optional[Sequence[Chunk]] = None,
    context_budget: int = 2000,
    level: CompressionLevel = CompressionLevel.MEDIUM,
    expected_output_tokens: int = 500,
    baseline_model: str = "claude-sonnet-4-5",
    do_route: bool = True,
    min_tier: Optional[int] = None,
    dedupe: bool = True,
    safety_check: bool = True,
) -> OptimizationReport:
    """Optimise a prompt (and optional context) for token cost.

    The baseline compared against is: the uncompressed prompt, plus *all*
    context chunks, sent to *baseline_model*.

    With ``safety_check`` on (the default), compression is verified to
    preserve every semantic anchor and automatically downgraded if it would
    not. With ``dedupe`` on, near-duplicate context chunks are removed before
    packing, so the budget is not spent re-sending the same passage.
    """
    all_context = list(context_chunks) if context_chunks else []
    original_tokens = count_tokens(prompt) + sum(c.tokens for c in all_context)

    safety: Optional[SafetyReport] = None
    downgraded = False
    if safety_check:
        safe = safe_compress(prompt, level=level)
        compression = safe.result
        safety = safe.report
        downgraded = safe.downgraded
    else:
        compression = compress(prompt, level=level)

    dedupe_result: Optional[DedupeResult] = None
    candidates = all_context
    if all_context and dedupe:
        dedupe_result = dedupe_chunks(all_context)
        candidates = dedupe_result.kept

    pack: Optional[PackResult] = None
    context_text = ""
    if candidates:
        pack = pack_context(candidates, query=prompt, budget=context_budget)
        context_text = "\n\n".join(c.text for c in pack.included)

    final_prompt = (
        context_text + "\n\n" + compression.compressed
        if context_text
        else compression.compressed
    )
    final_tokens = count_tokens(final_prompt)

    routing: Optional[RouteDecision] = None
    if do_route:
        routing = route(
            final_prompt,
            expected_output_tokens=expected_output_tokens,
            min_tier=min_tier,
        )

    baseline_price = get_model(baseline_model)
    baseline_cost = baseline_price.cost(original_tokens, expected_output_tokens)
    optimized_price = routing.model if routing else baseline_price
    optimized_cost = optimized_price.cost(final_tokens, expected_output_tokens)

    return OptimizationReport(
        final_prompt=final_prompt,
        compression=compression,
        pack=pack,
        routing=routing,
        original_tokens=original_tokens,
        final_tokens=final_tokens,
        baseline_cost_usd=baseline_cost,
        optimized_cost_usd=optimized_cost,
        dedupe=dedupe_result,
        safety=safety,
        compression_downgraded=downgraded,
    )
