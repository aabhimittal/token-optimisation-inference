# tokenopt — token optimisation for LLM inference

A zero-dependency Python toolkit that reduces the token cost of LLM inference
while keeping the tokens that matter for the output. It attacks cost from
several angles that compose into one pipeline:

| Angle | Module | Idea |
|---|---|---|
| Prompt compression | `tokenopt.compress` | Strip tokens the model doesn't need — whitespace, invisibles, duplicates, filler, boilerplate — lossless first, lossy only by opt-in |
| Compression safety | `tokenopt.safety` | Prove no *semantic anchor* was lost; auto-downgrade rather than risk it |
| Context budgeting | `tokenopt.budget` | Rank context chunks by relevance and pack only the best into a fixed budget |
| Near-duplicate removal | `tokenopt.dedup` | MinHash + LSH + containment to stop paying for the same passage twice |
| Prefix cache layout | `tokenopt.prefix` | Order the prompt so the provider's prefix cache actually hits — worth up to 90% of input cost |
| History compaction | `tokenopt.conversation` | Fit multi-turn history into a budget without breaking tool-call pairing |
| Cost estimation | `tokenopt.pricing` | Per-model pricing and cache economics; know the cost before you send |
| Response caching | `tokenopt.cache` | Bounded, thread-safe cache with exact tokens/dollars-saved accounting |
| Spend governance | `tokenopt.governor` | Reserve/settle limits and circuit breaking so a retry loop can't burn the budget |
| Model routing | `tokenopt.router` | Estimate task difficulty and send it to the cheapest model that can do the job |

Everything runs offline with the standard library only. Install `tiktoken`
for exact token counts; without it a script-aware heuristic is used.

## Install

```bash
pip install -e .              # from a clone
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
```

`optimize()` compresses the prompt (verifying nothing important was lost),
removes near-duplicate context, packs what remains into the budget, and routes
to the cheapest capable model — reporting tokens and dollars saved at each
stage.

## The headline feature: make your prefix cache actually hit

Every major provider caches the KV state of a prompt *prefix* and replays it
at a fraction of the input rate. The discount is large but positional: the
cache matches a byte-identical prefix and stops at the first difference. So a
system prompt that opens with `Current date: 2026-08-19` can **never** be
cached — one volatile token at position 12 invalidates the 8,000 stable
tokens behind it, silently, with no error. The bill just stays high.

```python
from tokenopt import Segment, Volatility, plan_prefix, cache_economics

plan = plan_prefix([
    Segment("Current date: 2026-08-19T09:30", Volatility.STATIC, "header"),
    Segment(SYSTEM_PROMPT, Volatility.STATIC, "system"),
    Segment(user_question, Volatility.VOLATILE, "question"),
], model="claude-sonnet-4-5")

print(plan.describe())
# cacheable prefix: 3930 tokens (1/3 segments); 24 tokens stay volatile
# warning: segment header contains an embedded timestamp, a current-date
#          header; demoted to VOLATILE so it cannot poison the cacheable prefix

econ = cache_economics(plan, calls=500)
# over 500 calls: $9.66 -> $4.37 (54.8% saved; break-even at 2 calls)

send(prefix=plan.render_prefix(), suffix=plan.render_suffix())
```

Already in production? Audit what you send today before restructuring
anything:

```python
from tokenopt import audit_prompts
audit_prompts(sampled_real_prompts, model="claude-sonnet-4-5")
# {'shared_prefix_tokens': 3930, 'meets_minimum': True, ...}
```

## Compress hard, prove it was safe

Rule-based compression is cheap but occasionally destructive: a rewrite can
swallow a negation, a filler pattern can eat a digit. `safe_compress` extracts
the *semantic anchors* whose loss would change the correct answer — numbers,
money, dates, URLs, identifiers, negations — and guarantees every one survives,
downgrading the level (ultimately to the untouched original) rather than
risking it.

```python
from tokenopt import safe_compress, CompressionLevel

result = safe_compress(prompt, CompressionLevel.AGGRESSIVE)
print(result.report.describe())   # "safe: all 12 anchors preserved"
print(result.level_used, result.downgraded)
```

## Don't pay for the same passage twice

Retrievers return overlapping windows, re-indexed documents, and repeated
boilerplate headers. `dedupe_chunks` finds near-duplicates by word-shingle
Jaccard (MinHash + LSH) *and* containment, so a short passage quoted inside a
long one is caught even though its Jaccard is low.

Defaults are deliberately conservative, because dropping a chunk is
irreversible. Lexical similarity cannot tell "same meaning, different words"
from "opposite meaning, same words" — measured on real text, a negation flip
(`must not rotate` → `must rotate`) scores **higher** similarity than a
harmless synonym swap. An anchor guard therefore refuses to collapse chunks
that disagree on a negation or a quantity, whatever the score says.

## Compact conversations without breaking them

Chat and agent loops re-send the whole history every turn, so cost grows
quadratically. Trimming it correctly is the hard part: evicting an assistant
tool call while keeping its result is a hard 400 from every major provider.

```python
from tokenopt import Message, compact_history, validate_pairing

result = compact_history(messages, budget=4000, keep_recent=6)
assert validate_pairing(result.messages) == []   # groups evicted atomically
if result.summary_needed:
    summarise(result.dropped_transcript())
```

## Don't let a retry loop spend the quarter's budget

Output cost isn't knowable before the call returns, so the governor uses
reserve-then-settle. Without it, concurrent callers all read the same stale
headroom and collectively blow through the cap.

```python
from tokenopt import SpendGovernor, BudgetExceeded

governor = SpendGovernor(hard_limit_usd=50.0, window_seconds=3600)
try:
    with governor.reserve(estimated_cost) as reservation:
        response = call_model(prompt)
        reservation.settle(actual_cost(response))
except BudgetExceeded as exc:
    fall_back_to_cheaper_model(exc.remaining)
```

`TenantGovernor` adds per-tenant limits under a shared global ceiling.

## Quick start (CLI)

```bash
tokenopt count prompt.txt                       # token count
tokenopt compress prompt.txt --level aggressive # compressed prompt on stdout
tokenopt verify prompt.txt                      # compress + safety proof
tokenopt estimate prompt.txt                    # cost across all known models
tokenopt pack docs.txt --query "rotate API key" --budget 1500
tokenopt dedupe retrieved.txt                   # drop repeated passages
tokenopt prefix query.txt --static system.txt --calls 500
tokenopt route prompt.txt                       # cheapest capable model + why
echo "Please kindly extract the names." | tokenopt optimize -
```

Stats go to stderr and payload to stdout, so the commands pipe cleanly into
provider CLIs. `tokenopt verify` exits non-zero if compression would be
unsafe, making it usable as a CI gate on prompt changes.

## Design principles

- **Lossless before lossy.** `LIGHT` is purely mechanical and always safe.
  `MEDIUM` removes politeness filler and verbose constructions. `AGGRESSIVE`
  drops boilerplate and full-line code comments, and is opt-in.
- **Fenced code is protected.** Prose transforms never reach inside ``` fences,
  fence boundaries are never glued to surrounding prose, and shebangs and
  inline comments survive.
- **Optimisation must cost zero tokens.** Relevance scoring and dedup are
  lexical — no embedding calls, no network.
- **Savings are measured, not claimed.** Every stage reports before/after
  tokens and dollars.
- **Route up, not down, on doubt.** A wrong answer costs more than the token
  premium.
- **Fail loudly rather than silently.** An over-budget pinned chunk or an
  impossible history budget raises, instead of quietly returning something
  that violates the contract.

## Pricing data

`tokenopt.pricing.MODEL_PRICING` ships with published rates (USD per million
tokens) plus caching economics for common Anthropic, OpenAI, Google, and
open-weight models. Rates drift; override or extend them:

```python
from tokenopt.pricing import ModelPrice, register_model
register_model(ModelPrice("my-fine-tune", 0.5, 1.5, 32_000, tier=2))
```

## Development

```bash
pip install -e ".[dev]"
pytest
```

The suite covers the happy paths plus the inputs that break things in
production: CRLF, zero-width and bidi-control characters, CJK and ZWJ emoji,
truncated and nested markdown fences, JSON deep enough to overflow the parser
stack, blobs with no whitespace to split on, megabyte prompts, corrupt cache
files, and concurrent access from many threads.

## License

MIT
