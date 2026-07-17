"""Cost-aware model routing.

Not every prompt needs a frontier model. The router estimates task complexity
from the prompt itself and picks the cheapest registered model whose
capability tier and context window fit. Complexity estimation is heuristic
and conservative: when signals conflict, it rounds *up* a tier, because a
wrong answer costs more than the token premium.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

from tokenopt.pricing import ModelPrice, cheapest_for_tier
from tokenopt.tokenizer import count_tokens

# Signals of genuinely hard tasks (tier 3).
_TIER3_PATTERNS = [
    r"\bprove\b", r"\btheorem\b", r"\bformal(?:ly)? verif",
    r"\bstep[- ]by[- ]step reasoning\b", r"\bchain of thought\b",
    r"\barchitect(?:ure)?\b", r"\bdesign a system\b", r"\btrade-?offs?\b",
    r"\bdebug\b.*\brace condition\b", r"\bsecurity audit\b",
    r"\boptimi[sz]e\b.*\balgorithm\b", r"\bnovel\b",
]

# Signals of moderate tasks (tier 2).
_TIER2_PATTERNS = [
    r"\brefactor\b", r"\bimplement\b", r"\bwrite (?:a |an )?(?:function|class|script|test)\b",
    r"\bsummari[sz]e\b.*\bdocument\b", r"\banaly[sz]e\b", r"\bcompare\b",
    r"\bexplain why\b", r"\btranslate\b.*\bcode\b", r"\bfix\b.*\bbug\b",
]

# Signals of light tasks (tier 1) -- extraction, classification, reformatting.
_TIER1_PATTERNS = [
    r"\bextract\b", r"\bclassify\b", r"\blist\b", r"\breformat\b",
    r"\bconvert\b.*\b(?:json|csv|yaml|xml)\b", r"\byes or no\b",
    r"\bone (?:word|sentence|line)\b", r"\btl;?dr\b",
]


@dataclass
class RouteDecision:
    model: ModelPrice
    tier: int
    reasons: List[str]
    estimated_cost_usd: float


def estimate_tier(prompt: str) -> tuple:
    """Return (tier, reasons) estimated from the prompt text."""
    lowered = prompt.lower()
    reasons: List[str] = []

    for pat in _TIER3_PATTERNS:
        if re.search(pat, lowered):
            reasons.append(f"hard-task signal: /{pat}/")
            return 3, reasons

    tier = 1
    for pat in _TIER2_PATTERNS:
        if re.search(pat, lowered):
            reasons.append(f"moderate-task signal: /{pat}/")
            tier = 2
            break

    if tier == 1:
        matched = False
        for pat in _TIER1_PATTERNS:
            if re.search(pat, lowered):
                reasons.append(f"light-task signal: /{pat}/")
                matched = True
                break
        if not matched:
            # No signal either way: assume general-purpose work.
            reasons.append("no strong signal; defaulting to tier 2")
            tier = 2

    # Very long prompts imply synthesis over lots of material -- bump a tier.
    tokens = count_tokens(prompt)
    if tokens > 4000 and tier < 3:
        reasons.append(f"long prompt ({tokens} tokens); bumping tier")
        tier += 1
    return tier, reasons


def route(
    prompt: str,
    expected_output_tokens: int = 500,
    min_tier: Optional[int] = None,
) -> RouteDecision:
    """Pick the cheapest capable model for *prompt*.

    ``min_tier`` overrides the heuristic floor (e.g. force tier 3 for
    anything customer-facing). Raises ``LookupError`` if no registered model
    fits the tier and context requirements.
    """
    tier, reasons = estimate_tier(prompt)
    if min_tier is not None and min_tier > tier:
        tier = min_tier
        reasons.append(f"tier raised to {min_tier} by caller")

    prompt_tokens = count_tokens(prompt)
    needed_context = prompt_tokens + expected_output_tokens
    model = cheapest_for_tier(tier, min_context=needed_context)
    if model is None:
        raise LookupError(
            f"No registered model with tier >= {tier} and context >= "
            f"{needed_context} tokens."
        )
    return RouteDecision(
        model=model,
        tier=tier,
        reasons=reasons,
        estimated_cost_usd=model.cost(prompt_tokens, expected_output_tokens),
    )
