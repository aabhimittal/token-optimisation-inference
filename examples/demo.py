"""End-to-end demo of the tokenopt pipeline.

Run with:  python examples/demo.py
"""

from tokenopt import (
    Chunk,
    CompressionLevel,
    ResponseCache,
    compress,
    optimize,
    pack_context,
    route,
)

PROMPT = (
    "Could you please kindly summarize the following support ticket in order "
    "to help me understand what the customer needs? Please note that I would "
    "like you to keep it brief. Let me know if you have any questions."
)

KNOWLEDGE_BASE = [
    Chunk(
        "Ticket #4812: Customer reports the export-to-CSV button times out "
        "for datasets over 50k rows. Started after the v2.3 release.",
        source="ticket",
    ),
    Chunk(
        "Release notes v2.3: switched CSV export to synchronous rendering.",
        source="release-notes",
    ),
    Chunk(
        "Company holiday calendar: offices closed Dec 25 and Jan 1.",
        source="hr-wiki",
    ),
    Chunk(
        "Cafeteria menu this week features taco Tuesday and ramen Thursday.",
        source="hr-wiki",
    ),
]


def main() -> None:
    print("=" * 70)
    print("1) Prompt compression")
    print("=" * 70)
    result = compress(PROMPT, level=CompressionLevel.AGGRESSIVE)
    print(f"before ({result.original_tokens} tokens): {PROMPT!r}")
    print(f"after  ({result.compressed_tokens} tokens): {result.compressed!r}")
    print(f"passes: {', '.join(result.applied)}")

    print()
    print("=" * 70)
    print("2) Context packing (budget = 60 tokens)")
    print("=" * 70)
    packed = pack_context(
        KNOWLEDGE_BASE, query="summarize the CSV export ticket", budget=60
    )
    for chunk in packed.included:
        print(f"  kept   [{chunk.source}] ({chunk.tokens} tokens)")
    for chunk in packed.excluded:
        print(f"  dropped [{chunk.source}] ({chunk.tokens} tokens)")
    print(f"tokens saved vs. sending everything: {packed.tokens_saved}")

    print()
    print("=" * 70)
    print("3) Model routing")
    print("=" * 70)
    decision = route(PROMPT)
    print(f"model: {decision.model.name} (tier {decision.tier})")
    for reason in decision.reasons:
        print(f"  - {reason}")

    print()
    print("=" * 70)
    print("4) Response cache")
    print("=" * 70)
    cache = ResponseCache()
    cache.put("What is our refund policy?", "30 days, no questions asked.")
    # A rephrased repeat still hits:
    hit = cache.get("  what is our REFUND policy  ")
    print(f"cache hit: {hit!r}")
    print(f"tokens saved: {cache.stats.tokens_saved}, "
          f"cost saved: ${cache.stats.cost_saved_usd:.6f}")

    print()
    print("=" * 70)
    print("5) Full pipeline")
    print("=" * 70)
    report = optimize(
        PROMPT,
        context_chunks=KNOWLEDGE_BASE,
        context_budget=60,
        level=CompressionLevel.AGGRESSIVE,
    )
    print(report.final_prompt)
    print("-" * 70)
    print(report.summary())


if __name__ == "__main__":
    main()
