from tokenopt.budget import Chunk
from tokenopt.compress import CompressionLevel
from tokenopt.optimizer import optimize


PROMPT = (
    "Could you please kindly summarize the following report in order to "
    "help me understand it? Please note that brevity matters."
)

CONTEXT = [
    Chunk("The report covers Q3 revenue, up 12% year over year.",
          source="report"),
    Chunk("Lunch options near the office include tacos and ramen.",
          source="noise"),
    Chunk("The report attributes revenue growth to the new pricing tiers.",
          source="report"),
]


def test_optimize_prompt_only_saves_tokens():
    report = optimize(PROMPT, level=CompressionLevel.MEDIUM, do_route=False)
    assert report.final_tokens < report.original_tokens
    assert report.cost_saved_usd >= 0
    assert "summarize" in report.final_prompt.lower()


def test_optimize_with_context_packs_relevant():
    report = optimize(
        "Summarize the report on revenue.",
        context_chunks=CONTEXT,
        context_budget=30,
        do_route=False,
    )
    assert report.pack is not None
    included_sources = {c.source for c in report.pack.included}
    assert "report" in included_sources
    assert report.pack.used_tokens <= 30


def test_optimize_routes_by_default():
    report = optimize("Extract all dates from this sentence: born 1990.")
    assert report.routing is not None
    assert report.routing.tier == 1


def test_baseline_vs_optimized_cost():
    report = optimize(PROMPT, context_chunks=CONTEXT, context_budget=25)
    assert report.optimized_cost_usd <= report.baseline_cost_usd
    assert report.tokens_saved > 0


def test_summary_renders():
    report = optimize(PROMPT, context_chunks=CONTEXT)
    text = report.summary()
    assert "tokens:" in text
    assert "cost:" in text
