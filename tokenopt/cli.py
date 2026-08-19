"""Command-line interface.

Examples
--------
    tokenopt count prompt.txt
    tokenopt compress prompt.txt --level aggressive
    tokenopt estimate prompt.txt --model gpt-4o --output-tokens 800
    tokenopt pack docs.txt --query "how do I rotate the API key" --budget 1500
    tokenopt route prompt.txt
    tokenopt verify prompt.txt --level aggressive
    tokenopt dedupe retrieved.txt
    tokenopt prefix query.txt --static system.txt --calls 500
    echo "some prompt" | tokenopt optimize -

Payload goes to stdout and statistics to stderr, so every command pipes
cleanly into a provider CLI.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from tokenopt.budget import Chunk, pack_context, split_text
from tokenopt.compress import CompressionLevel, compress
from tokenopt.dedup import dedupe_chunks
from tokenopt.optimizer import optimize
from tokenopt.prefix import Segment, Volatility, cache_economics, plan_prefix
from tokenopt.pricing import MODEL_PRICING, estimate_cost
from tokenopt.router import route
from tokenopt.safety import safe_compress
from tokenopt.tokenizer import count_tokens

_LEVELS = {
    "light": CompressionLevel.LIGHT,
    "medium": CompressionLevel.MEDIUM,
    "aggressive": CompressionLevel.AGGRESSIVE,
}


def _read(source: str) -> str:
    if source == "-":
        return sys.stdin.read()
    return Path(source).read_text()


def _cmd_count(args: argparse.Namespace) -> int:
    text = _read(args.file)
    print(count_tokens(text))
    return 0


def _cmd_compress(args: argparse.Namespace) -> int:
    text = _read(args.file)
    result = compress(text, level=_LEVELS[args.level])
    print(result.compressed)
    print(
        f"\n--- {result.original_tokens} -> {result.compressed_tokens} tokens "
        f"({result.tokens_saved} saved, ratio {result.ratio:.2f}); "
        f"passes: {', '.join(result.applied) or 'none'}",
        file=sys.stderr,
    )
    return 0


def _cmd_estimate(args: argparse.Namespace) -> int:
    text = _read(args.file)
    tokens = count_tokens(text)
    if args.model:
        cost = estimate_cost(tokens, args.output_tokens, model=args.model)
        print(f"{args.model}: {tokens} input tokens -> ${cost:.6f}")
    else:
        print(f"input tokens: {tokens} (+{args.output_tokens} output)")
        for name in sorted(MODEL_PRICING):
            cost = estimate_cost(tokens, args.output_tokens, model=name)
            print(f"  {name:<20} ${cost:.6f}")
    return 0


def _cmd_pack(args: argparse.Namespace) -> int:
    text = _read(args.file)
    chunks = split_text(text, max_chunk_tokens=args.chunk_tokens)
    result = pack_context(chunks, query=args.query, budget=args.budget)
    for chunk in result.included:
        print(chunk.text)
        print()
    print(
        f"--- kept {len(result.included)}/{len(chunks)} chunks, "
        f"{result.used_tokens}/{args.budget} tokens used, "
        f"{result.tokens_saved} tokens saved",
        file=sys.stderr,
    )
    return 0


def _cmd_route(args: argparse.Namespace) -> int:
    text = _read(args.file)
    decision = route(text, expected_output_tokens=args.output_tokens)
    print(f"model: {decision.model.name} (tier {decision.tier})")
    print(f"estimated cost: ${decision.estimated_cost_usd:.6f}")
    for reason in decision.reasons:
        print(f"  - {reason}")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    """Compress with a proof that no semantic anchor was lost."""
    text = _read(args.file)
    result = safe_compress(text, level=_LEVELS[args.level])
    print(result.compressed)
    print(
        f"\n--- level requested {result.level_requested.name}, "
        f"used {result.level_used.name}"
        + (" (downgraded to stay safe)" if result.downgraded else ""),
        file=sys.stderr,
    )
    print(f"--- {result.report.describe()}", file=sys.stderr)
    print(f"--- tokens saved: {result.tokens_saved}", file=sys.stderr)
    return 0 if result.report.safe else 1


def _cmd_dedupe(args: argparse.Namespace) -> int:
    text = _read(args.file)
    # Split on paragraphs, not size-capped windows: a short document would
    # otherwise collapse into a single chunk with nothing to compare against.
    chunks = []
    for para in re.split(r"\n\s*\n", text):
        if not para.strip():
            continue
        if count_tokens(para) > args.chunk_tokens:
            chunks.extend(split_text(para, max_chunk_tokens=args.chunk_tokens))
        else:
            chunks.append(Chunk(para.strip()))
    result = dedupe_chunks(chunks, threshold=args.threshold)
    for chunk in result.kept:
        print(chunk.text)
        print()
    print(f"--- {result.describe()}", file=sys.stderr)
    return 0


def _cmd_prefix(args: argparse.Namespace) -> int:
    """Plan a cache-optimal prompt layout from static/volatile parts."""
    static_text = Path(args.static).read_text() if args.static else ""
    volatile_text = _read(args.file)
    segments = []
    if static_text:
        segments.append(Segment(static_text, Volatility.STATIC, "static"))
    segments.append(Segment(volatile_text, Volatility.VOLATILE, "volatile"))

    plan = plan_prefix(segments, model=args.model)
    print(plan.render())
    print("", file=sys.stderr)
    for line in plan.describe().split("\n"):
        print(f"--- {line}", file=sys.stderr)
    econ = cache_economics(plan, calls=args.calls, output_tokens=args.output_tokens)
    print(
        f"--- over {args.calls} calls: ${econ.cost_without_cache:.4f} -> "
        f"${econ.cost_with_cache:.4f} "
        f"({econ.savings_pct:.1f}% saved; break-even at "
        f"{econ.break_even_calls or 'never'} calls)",
        file=sys.stderr,
    )
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    text = _read(args.file)
    context_chunks = None
    if args.context:
        context_chunks = split_text(Path(args.context).read_text())
    report = optimize(
        text,
        context_chunks=context_chunks,
        context_budget=args.budget,
        level=_LEVELS[args.level],
        expected_output_tokens=args.output_tokens,
    )
    print(report.final_prompt)
    print("\n--- " + report.summary().replace("\n", "\n--- "), file=sys.stderr)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="tokenopt",
        description="Token optimisation for LLM inference.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("count", help="count tokens in a file (- for stdin)")
    p.add_argument("file")
    p.set_defaults(func=_cmd_count)

    p = sub.add_parser("compress", help="compress a prompt")
    p.add_argument("file")
    p.add_argument("--level", choices=_LEVELS, default="medium")
    p.set_defaults(func=_cmd_compress)

    p = sub.add_parser("estimate", help="estimate call cost across models")
    p.add_argument("file")
    p.add_argument("--model", help="single model (default: all)")
    p.add_argument("--output-tokens", type=int, default=500)
    p.set_defaults(func=_cmd_estimate)

    p = sub.add_parser("pack", help="pack context into a token budget")
    p.add_argument("file")
    p.add_argument("--query", required=True)
    p.add_argument("--budget", type=int, default=2000)
    p.add_argument("--chunk-tokens", type=int, default=300)
    p.set_defaults(func=_cmd_pack)

    p = sub.add_parser("route", help="pick the cheapest capable model")
    p.add_argument("file")
    p.add_argument("--output-tokens", type=int, default=500)
    p.set_defaults(func=_cmd_route)

    p = sub.add_parser(
        "verify", help="compress with a semantic-anchor safety proof"
    )
    p.add_argument("file")
    p.add_argument("--level", choices=_LEVELS, default="aggressive")
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser("dedupe", help="remove near-duplicate passages")
    p.add_argument("file")
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--chunk-tokens", type=int, default=300)
    p.set_defaults(func=_cmd_dedupe)

    p = sub.add_parser(
        "prefix", help="plan a prefix-cache-optimal prompt layout"
    )
    p.add_argument("file", help="volatile part (the per-request text)")
    p.add_argument("--static", help="file holding the stable system prompt")
    p.add_argument("--model", default="claude-sonnet-4-5")
    p.add_argument("--calls", type=int, default=100)
    p.add_argument("--output-tokens", type=int, default=500)
    p.set_defaults(func=_cmd_prefix)

    p = sub.add_parser("optimize", help="full pipeline: compress+pack+route")
    p.add_argument("file")
    p.add_argument("--context", help="context file to pack")
    p.add_argument("--budget", type=int, default=2000)
    p.add_argument("--level", choices=_LEVELS, default="medium")
    p.add_argument("--output-tokens", type=int, default=500)
    p.set_defaults(func=_cmd_optimize)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
