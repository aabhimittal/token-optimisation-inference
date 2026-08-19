"""tokenopt: token optimisation toolkit for LLM inference.

Reduce the token cost of LLM calls without degrading output quality:

- :mod:`tokenopt.tokenizer`    -- count/estimate tokens (tiktoken optional).
- :mod:`tokenopt.pricing`      -- per-model pricing and cache economics.
- :mod:`tokenopt.compress`     -- lossless-first prompt compression pipeline.
- :mod:`tokenopt.safety`       -- prove compression preserved what matters.
- :mod:`tokenopt.budget`       -- relevance-ranked context packing to a budget.
- :mod:`tokenopt.dedup`        -- MinHash/LSH near-duplicate context removal.
- :mod:`tokenopt.prefix`       -- prefix-cache-aware prompt layout.
- :mod:`tokenopt.conversation` -- multi-turn history compaction.
- :mod:`tokenopt.cache`        -- response cache with savings accounting.
- :mod:`tokenopt.governor`     -- spend limits and circuit breaking.
- :mod:`tokenopt.router`       -- pick the cheapest capable model.
- :mod:`tokenopt.optimizer`    -- one-call pipeline combining the above.
"""

from tokenopt.budget import Chunk, PackResult, pack_context, split_text
from tokenopt.cache import ResponseCache
from tokenopt.compress import CompressionLevel, CompressionResult, compress
from tokenopt.conversation import (
    CompactionResult,
    Message,
    compact_history,
    validate_pairing,
)
from tokenopt.dedup import DedupeResult, dedupe_chunks
from tokenopt.governor import (
    BudgetExceeded,
    SpendGovernor,
    TenantGovernor,
)
from tokenopt.optimizer import OptimizationReport, optimize
from tokenopt.prefix import (
    PrefixPlan,
    Segment,
    Volatility,
    audit_prompts,
    cache_economics,
    plan_prefix,
)
from tokenopt.pricing import MODEL_PRICING, ModelPrice, estimate_cost, register_model
from tokenopt.router import RouteDecision, route
from tokenopt.safety import SafetyReport, extract_anchors, safe_compress, verify
from tokenopt.tokenizer import count_tokens

__version__ = "0.2.0"

__all__ = [
    "BudgetExceeded",
    "Chunk",
    "CompactionResult",
    "CompressionLevel",
    "CompressionResult",
    "DedupeResult",
    "MODEL_PRICING",
    "Message",
    "ModelPrice",
    "OptimizationReport",
    "PackResult",
    "PrefixPlan",
    "ResponseCache",
    "RouteDecision",
    "SafetyReport",
    "Segment",
    "SpendGovernor",
    "TenantGovernor",
    "Volatility",
    "audit_prompts",
    "cache_economics",
    "compact_history",
    "compress",
    "count_tokens",
    "dedupe_chunks",
    "estimate_cost",
    "extract_anchors",
    "optimize",
    "pack_context",
    "plan_prefix",
    "register_model",
    "route",
    "safe_compress",
    "split_text",
    "validate_pairing",
    "verify",
]
