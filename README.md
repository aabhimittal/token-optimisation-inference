# tokenopt — token optimisation for LLM inference

A zero-dependency Python toolkit that reduces the token cost of LLM inference
while keeping the tokens that matter for the output. It attacks cost from five
angles that compose into one pipeline:

| Angle | Module | Idea |
|---|---|---|
| Prompt compression | `tokenopt.compress` | Strip tokens the model doesn't need — whitespace, duplicates, filler, boilerplate — lossless first, lossy only by opt-in |
| Context budgeting | `tokenopt.budget` | Rank context chunks by relevance to the query and pack only the best into a fixed token budget |
| Cost estimation | `tokenopt.pricing` | Per-model pricing registry; know the dollar cost before you send |
| Response caching | `tokenopt.cache` | Normalised prompt keys so rephrased repeats hit; tracks exact tokens/dollars saved |
| Model routing | `tokenopt.router` | Estimate task difficulty and send it to the cheapest model that can do the job |

Everything runs offline with the standard library only. Install `tiktoken`
for exact token counts; without it a calibrated heuristic (typically within
~10%) is used.

## Install

```bash
pip install -e .            # from a clone
pip install -e ".[tiktoken]"  # with exact token counting
```

## Quick start (Python)

```python
from tokenopt import optimize, Chunk

report = optimize(
    "Could you please kindly summarize the following report in order to "
    "help me understand it?",
    context_chunks=[
        Chunk("Q3 revenue grew 12% YoY.", source="report"),
        Chunk("The cafeteria serves pizza on Fridays.", source="noise"),
        Chunk("Growth is attributed to new pricing tiers.", source="report"),
    ],
    context_budget=50,
)

print(report.final_prompt)     # send this to your provider
print(report.summary())
# tokens: 63 -> 31 (32 saved, 50.8%)
# cost:   $0.007689 -> $0.000317 ($0.007372 saved)
# compression passes: strip_filler, normalize_whitespace
# context: kept 2/3 chunks (24/50 budget tokens)
# routed to: llama-3.3-70b (tier 2; moderate-task signal: ...)
```

Each piece is independently usable:

```python
from tokenopt import compress, CompressionLevel, pack_context, route, ResponseCache

result = compress(prompt, level=CompressionLevel.AGGRESSIVE)
packed = pack_context(chunks, query="how do I rotate keys?", budget=1500)
decision = route(prompt)                     # -> cheapest capable model
cache = ResponseCache(path="~/.tokenopt-cache.json")
```

## Quick start (CLI)

```bash
tokenopt count prompt.txt                       # token count
tokenopt compress prompt.txt --level aggressive # compressed prompt on stdout
tokenopt estimate prompt.txt                    # cost across all known models
tokenopt pack docs.txt --query "rotate API key" --budget 1500
tokenopt route prompt.txt                       # cheapest capable model + why
echo "Please kindly extract the names." | tokenopt optimize -
```

Stats go to stderr, payload to stdout, so the commands pipe cleanly into
provider CLIs and scripts.

## Design principles

- **Lossless before lossy.** `LIGHT` compression is purely mechanical
  (whitespace, duplicate lines, JSON minification) and always safe. `MEDIUM`
  removes politeness filler and rewrites verbose constructions
  ("in order to" → "to") — meaning-preserving for instructions. `AGGRESSIVE`
  additionally drops boilerplate sentences and full-line code comments, and is
  opt-in.
- **Fenced code is protected.** Prose transforms never touch the inside of
  ``` fences; only the explicit `strip_code_comments` pass does, and it keeps
  inline comments and shebangs.
- **Optimisation must cost zero tokens.** Relevance scoring for context
  packing is TF-IDF-style keyword overlap — no embedding calls, no network.
- **Savings are measured, not claimed.** Every stage reports before/after
  tokens and dollars; the cache accounts for every hit.
- **Route up, not down, on doubt.** The router's complexity heuristic rounds
  toward the stronger tier when signals conflict, because a wrong answer costs
  more than the token premium.

## Pricing data

`tokenopt.pricing.MODEL_PRICING` ships with published rates (USD per million
tokens) for common Anthropic, OpenAI, Google, and open-weight models. Rates
drift; override or extend them:

```python
from tokenopt.pricing import ModelPrice, register_model
register_model(ModelPrice("my-fine-tune", 0.5, 1.5, 32_000, tier=2))
```

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT
