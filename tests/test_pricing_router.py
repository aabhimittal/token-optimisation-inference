import pytest

from tokenopt.pricing import (
    MODEL_PRICING,
    ModelPrice,
    cheapest_for_tier,
    estimate_cost,
    get_model,
)
from tokenopt.router import estimate_tier, route


def test_cost_maths():
    price = ModelPrice("m", 1.0, 2.0, 100_000, tier=1)
    # 1M input + 1M output = $1 + $2
    assert price.cost(1_000_000, 1_000_000) == pytest.approx(3.0)
    assert price.cost(0, 0) == 0.0


def test_estimate_cost_known_model():
    cost = estimate_cost(1000, 500, model="claude-sonnet-4-5")
    assert cost == pytest.approx((1000 * 3 + 500 * 15) / 1e6)


def test_unknown_model_raises():
    with pytest.raises(KeyError):
        get_model("gpt-nonexistent")


def test_cheapest_for_tier_respects_tier_and_context():
    m = cheapest_for_tier(3)
    assert m is not None and m.tier >= 3
    big = cheapest_for_tier(1, min_context=500_000)
    assert big is not None and big.context_window >= 500_000


def test_cheapest_for_tier_impossible():
    assert cheapest_for_tier(1, min_context=10_000_000) is None


def test_tier_estimation():
    t1, _ = estimate_tier("Extract the email addresses from this text.")
    t2, _ = estimate_tier("Refactor this function to be more readable.")
    t3, _ = estimate_tier("Prove that this algorithm terminates.")
    assert t1 == 1
    assert t2 == 2
    assert t3 == 3


def test_tier_default_is_general():
    tier, reasons = estimate_tier("Tell me about penguins.")
    assert tier == 2
    assert any("defaulting" in r for r in reasons)


def test_long_prompt_bumps_tier():
    prompt = "Extract the names. " + "filler word " * 4000
    tier, reasons = estimate_tier(prompt)
    assert tier >= 2
    assert any("long prompt" in r for r in reasons)


def test_route_picks_cheapest_capable():
    decision = route("Classify this sentence as positive or negative.")
    assert decision.tier == 1
    tier1_costs = [
        3 * p.input_per_mtok + p.output_per_mtok
        for p in MODEL_PRICING.values()
        if p.tier >= 1
    ]
    chosen = decision.model
    assert 3 * chosen.input_per_mtok + chosen.output_per_mtok == min(tier1_costs)


def test_route_min_tier_override():
    decision = route("Classify this.", min_tier=3)
    assert decision.model.tier >= 3


def test_route_cost_positive():
    decision = route("Summarize the plot of Hamlet.")
    assert decision.estimated_cost_usd > 0
