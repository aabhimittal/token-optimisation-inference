"""Demo of the advanced tokenopt features.

Run with:  python examples/advanced_demo.py

Covers the parts that need more than one call to show their value: prefix
cache economics, compression safety, near-duplicate removal, conversation
compaction, and spend governance.
"""

from tokenopt import (
    BudgetExceeded,
    Chunk,
    CompressionLevel,
    Message,
    Segment,
    SpendGovernor,
    TenantGovernor,
    Volatility,
    audit_prompts,
    cache_economics,
    compact_history,
    dedupe_chunks,
    plan_prefix,
    safe_compress,
    validate_pairing,
)

RULE = "=" * 72


def section(title: str) -> None:
    print()
    print(RULE)
    print(title)
    print(RULE)


SYSTEM_PROMPT = (
    "You are a meticulous customer support agent. Follow the refund policy "
    "exactly and never promise a timeline you cannot meet. "
) * 200


def demo_prefix_cache() -> None:
    section("1) Prefix cache: one timestamp destroys the whole discount")

    poisoned = [
        Segment("Current date: 2026-08-19T09:30:00", Volatility.STATIC, "header"),
        Segment(SYSTEM_PROMPT, Volatility.STATIC, "system"),
        Segment("Where is my refund for order 5512?", Volatility.VOLATILE, "q"),
    ]
    plan = plan_prefix(poisoned, model="claude-sonnet-4-5")
    print(plan.describe())

    econ = cache_economics(plan, calls=500, output_tokens=300)
    print(
        f"\nover {econ.calls} calls: ${econ.cost_without_cache:.4f} -> "
        f"${econ.cost_with_cache:.4f} ({econ.savings_pct:.1f}% saved)"
    )
    print(f"break-even after {econ.break_even_calls} calls")

    print("\nAuditing prompts you already send in production:")
    sampled = [SYSTEM_PROMPT + f"Question {i}?" for i in range(20)]
    for key, value in audit_prompts(sampled).items():
        print(f"  {key}: {value}")


def demo_safety() -> None:
    section("2) Compression safety: compress hard, prove nothing was lost")

    prompt = (
        "Please note that you must not exceed 15% CPU. Retry at most 3 times, "
        "then page ops@example.com. Budget is $40.50 per run. "
        "Let me know if you have any questions."
    )
    result = safe_compress(prompt, CompressionLevel.AGGRESSIVE)
    print(f"before ({result.result.original_tokens} tokens): {prompt}")
    print(f"after  ({result.result.compressed_tokens} tokens): {result.compressed}")
    print(f"level used: {result.level_used.name} (downgraded={result.downgraded})")
    print(result.report.describe())


def demo_dedupe() -> None:
    section("3) Near-duplicate removal: stop paying for the same passage")

    passage = (
        "The API key is rotated every ninety days through the security "
        "console by an administrator holding the owner role."
    )
    chunks = [
        Chunk(passage, source="doc-a"),
        Chunk(passage, source="doc-a-reindexed"),
        Chunk("rotated every ninety days through the security console",
              source="snippet"),
        Chunk("Quarterly revenue grew twelve percent year over year.",
              source="finance"),
    ]
    result = dedupe_chunks(chunks)
    print(result.describe())
    for chunk in result.kept:
        print(f"  kept    [{chunk.source}]")
    for chunk in result.dropped:
        print(f"  dropped [{chunk.source}]")

    print("\nBut contradictions are never collapsed, at any threshold:")
    contradictory = [
        Chunk("You must not rotate the key manually.", source="policy-v1"),
        Chunk("You must rotate the key manually.", source="policy-v2"),
    ]
    guarded = dedupe_chunks(contradictory, threshold=0.1, containment_threshold=0.1)
    print(f"  kept {len(guarded.kept)}/2 -- anchor guard blocked the merge")


def demo_conversation() -> None:
    section("4) History compaction without breaking tool-call pairing")

    history = [
        Message("system", "You are terse."),
        Message("user", "Could you please check the weather in Paris for me?"),
        Message("assistant", "Looking that up now.", tool_calls=["call_1"]),
        Message("tool", "Paris: sunny, 22C, wind 8kph", tool_call_id="call_1"),
        Message("assistant", "It is sunny and 22C in Paris right now."),
        Message("user", "And what about Rome tomorrow afternoon?"),
    ]
    result = compact_history(history, budget=45, keep_recent=2)
    print(result.describe())
    print("\nkept:")
    for msg in result.messages:
        marker = f" (answers {msg.tool_call_id})" if msg.tool_call_id else ""
        marker += f" (calls {msg.tool_calls})" if msg.tool_calls else ""
        print(f"  {msg.role}{marker}: {msg.content[:50]}")
    problems = validate_pairing(result.messages)
    print(f"\npairing problems: {problems or 'none'}")


def demo_governor() -> None:
    section("5) Spend governance: reserve, settle, and refuse")

    governor = SpendGovernor(hard_limit_usd=1.00)
    with governor.reserve(0.40) as reservation:
        print(f"reserved $0.40; remaining now ${governor.remaining():.2f}")
        reservation.settle(0.12)  # the call was cheaper than estimated
    print(f"settled at $0.12; remaining ${governor.remaining():.2f}")

    governor.record(0.80)
    try:
        governor.reserve(0.50)
    except BudgetExceeded as exc:
        print(f"refused: {exc}")

    print("\nPer-tenant limits under a shared ceiling:")
    tenants = TenantGovernor(global_limit_usd=10.0, per_tenant_limit_usd=1.0)
    tenants.reserve("noisy", 1.0).settle(1.0)
    try:
        tenants.reserve("noisy", 0.5)
    except BudgetExceeded:
        print("  noisy tenant capped at its own limit")
    tenants.reserve("quiet", 0.5).settle(0.5)
    print(f"  quiet tenant unaffected: {tenants.tenants()}")


def main() -> None:
    demo_prefix_cache()
    demo_safety()
    demo_dedupe()
    demo_conversation()
    demo_governor()
    print()


if __name__ == "__main__":
    main()
