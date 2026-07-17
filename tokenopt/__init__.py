"""tokenopt: token optimisation toolkit for LLM inference.

Reduce the token cost of LLM calls without degrading output quality:

- :mod:`tokenopt.tokenizer` -- count/estimate tokens (tiktoken optional).
- :mod:`tokenopt.pricing`   -- per-model pricing registry and cost maths.
- :mod:`tokenopt.compress`  -- lossless-first prompt compression pipeline.
- :mod:`tokenopt.budget`    -- relevance-ranked context packing to a token budget.
- :mod:`tokenopt.cache`     -- normalised response cache with savings accounting.
- :mod:`tokenopt.router`    -- pick the cheapest model capable of the task.
- :mod:`tokenopt.optimizer` -- one-call pipeline combining all of the above.
"""

from tokenopt.budget import Chunk, PackResult, pack_context
from tokenopt.cache import ResponseCache
from tokenopt.compress import CompressionLevel, CompressionResult, compress
from tokenopt.optimizer import OptimizationReport, optimize
from tokenopt.pricing import MODEL_PRICING, ModelPrice, estimate_cost
from tokenopt.router import RouteDecision, route
from tokenopt.tokenizer import count_tokens

__version__ = "0.1.0"

__all__ = [
    "Chunk",
    "CompressionLevel",
    "CompressionResult",
    "MODEL_PRICING",
    "ModelPrice",
    "OptimizationReport",
    "PackResult",
    "ResponseCache",
    "RouteDecision",
    "compress",
    "count_tokens",
    "estimate_cost",
    "optimize",
    "pack_context",
    "route",
]
