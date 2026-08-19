"""Prefix-cache-aware prompt layout."""

import pytest

from tokenopt.prefix import (
    Segment,
    Volatility,
    audit_prompts,
    cache_economics,
    find_cache_busters,
    longest_common_prefix,
    plan_prefix,
)

BIG_SYSTEM = "You are a meticulous assistant. Follow the rules exactly. " * 200
TOOLS = "Tool: search(query: str) -> list[str]. " * 100


def test_static_segments_hoisted_ahead_of_volatile():
    segs = [
        Segment("What is the refund policy?", Volatility.VOLATILE, "q"),
        Segment(BIG_SYSTEM, Volatility.STATIC, "sys"),
    ]
    plan = plan_prefix(segs)
    assert plan.segments[0].label == "sys"
    assert plan.segments[-1].label == "q"


def test_order_within_a_tier_is_preserved():
    segs = [
        Segment(BIG_SYSTEM, Volatility.STATIC, "a"),
        Segment(TOOLS, Volatility.STATIC, "b"),
        Segment("q", Volatility.VOLATILE, "q"),
    ]
    plan = plan_prefix(segs)
    assert [s.label for s in plan.segments[:2]] == ["a", "b"]


def test_breakpoint_splits_prefix_from_suffix():
    segs = [
        Segment(BIG_SYSTEM, Volatility.STATIC, "sys"),
        Segment("Today's question", Volatility.VOLATILE, "q"),
    ]
    plan = plan_prefix(segs)
    assert plan.cacheable
    assert BIG_SYSTEM.strip()[:20] in plan.render_prefix()
    assert plan.render_suffix() == "Today's question"
    assert plan.render().startswith(plan.render_prefix())


def test_timestamp_in_static_segment_is_demoted_and_warned():
    segs = [
        Segment("Current date: 2026-08-19T09:30", Volatility.STATIC, "hdr"),
        Segment(BIG_SYSTEM, Volatility.STATIC, "sys"),
        Segment("q", Volatility.VOLATILE, "q"),
    ]
    plan = plan_prefix(segs)
    assert any("timestamp" in w or "current-date" in w for w in plan.warnings)
    # The poisoned segment must end up behind the cache breakpoint.
    prefix_labels = [s.label for s in plan.segments[: plan.cache_breakpoint]]
    assert "hdr" not in prefix_labels


def test_uuid_and_request_id_detected_as_busters():
    seg = Segment(
        "request_id: abc\ntrace 123e4567-e89b-12d3-a456-426614174000",
        Volatility.STATIC,
    )
    busters = find_cache_busters(seg)
    assert len(busters) >= 2


def test_clean_static_segment_has_no_busters():
    assert find_cache_busters(Segment(BIG_SYSTEM, Volatility.STATIC)) == []


def test_short_prefix_below_provider_minimum_is_not_cacheable():
    segs = [
        Segment("You are helpful.", Volatility.STATIC, "sys"),
        Segment("Hello", Volatility.VOLATILE, "q"),
    ]
    plan = plan_prefix(segs, model="claude-sonnet-4-5")
    assert not plan.cacheable
    assert any("minimum" in w for w in plan.warnings)
    assert "no cacheable prefix" in plan.describe()


def test_haiku_has_a_higher_minimum_than_sonnet():
    """A prefix can clear one model's floor and miss another's."""
    segs = [
        Segment("word " * 1500, Volatility.STATIC, "sys"),
        Segment("q", Volatility.VOLATILE, "q"),
    ]
    assert plan_prefix(segs, model="claude-sonnet-4-5").cacheable
    assert not plan_prefix(segs, model="claude-haiku-4-5").cacheable


def test_model_without_caching_warns_and_disables():
    segs = [
        Segment(BIG_SYSTEM, Volatility.STATIC, "sys"),
        Segment("q", Volatility.VOLATILE, "q"),
    ]
    plan = plan_prefix(segs, model="llama-3.3-70b")
    assert not plan.cacheable
    assert any("no prefix cache" in w for w in plan.warnings)


def test_economics_break_even_is_two_calls_for_anthropic_pricing():
    segs = [
        Segment(BIG_SYSTEM, Volatility.STATIC, "sys"),
        Segment("q", Volatility.VOLATILE, "q"),
    ]
    plan = plan_prefix(segs, model="claude-sonnet-4-5")
    econ = cache_economics(plan, calls=100, output_tokens=200)
    assert econ.break_even_calls == 2
    assert econ.savings > 0
    assert 0 < econ.savings_pct < 100


def test_single_call_costs_more_with_cache_write_surcharge():
    segs = [
        Segment(BIG_SYSTEM, Volatility.STATIC, "sys"),
        Segment("q", Volatility.VOLATILE, "q"),
    ]
    plan = plan_prefix(segs, model="claude-sonnet-4-5")
    econ = cache_economics(plan, calls=1, output_tokens=200)
    assert econ.cost_with_cache > econ.cost_without_cache
    assert econ.savings < 0


def test_economics_neutral_when_no_cacheable_prefix():
    segs = [Segment("short", Volatility.STATIC), Segment("q", Volatility.VOLATILE)]
    plan = plan_prefix(segs)
    econ = cache_economics(plan, calls=50)
    assert econ.cost_with_cache == econ.cost_without_cache
    assert econ.break_even_calls is None


def test_openai_style_pricing_breaks_even_on_first_call():
    """No write surcharge means caching pays immediately."""
    segs = [
        Segment(BIG_SYSTEM, Volatility.STATIC, "sys"),
        Segment("q", Volatility.VOLATILE, "q"),
    ]
    plan = plan_prefix(segs, model="gpt-4.1")
    econ = cache_economics(plan, calls=10)
    assert econ.break_even_calls == 1


def test_longest_common_prefix():
    assert longest_common_prefix(["abcdef", "abcxyz"]) == "abc"
    assert longest_common_prefix(["same", "same"]) == "same"
    assert longest_common_prefix(["abc", "xyz"]) == ""
    assert longest_common_prefix([]) == ""
    assert longest_common_prefix(["only"]) == "only"


def test_longest_common_prefix_handles_prefix_of_other():
    assert longest_common_prefix(["ab", "abcd"]) == "ab"


def test_audit_reports_shared_prefix_potential():
    shared = "You are a support agent. " * 300
    prompts = [shared + f"Question {i}?" for i in range(5)]
    report = audit_prompts(prompts, model="claude-sonnet-4-5")
    assert report["prompts"] == 5
    assert report["shared_prefix_tokens"] > 0
    assert report["meets_minimum"] is True
    assert 0 < report["shared_fraction"] <= 1.0


def test_audit_flags_prompts_with_no_shared_prefix():
    report = audit_prompts(["alpha", "beta", "gamma"])
    assert report["shared_prefix_tokens"] == 0
    assert report["meets_minimum"] is False


def test_audit_of_empty_list_does_not_divide_by_zero():
    report = audit_prompts([])
    assert report["prompts"] == 0
    assert report["shared_fraction"] == 0.0


def test_plan_with_no_segments():
    plan = plan_prefix([])
    assert plan.render() == ""
    assert not plan.cacheable
