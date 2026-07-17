"""Command-line interface.

Examples
--------
    tokenopt count prompt.txt
    tokenopt compress prompt.txt --level aggressive
    tokenopt estimate prompt.txt --model gpt-4o --output-tokens 800
    tokenopt pack docs.txt --query "how do I rotate the API key" --budget 1500
    tokenopt route prompt.txt
    echo "some prompt" | tokenopt optimize -
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tokenopt.budget import pack_context, split_text
from tokenopt.compress import CompressionLevel, compress
from tokenopt.optimizer import optimize
from tokenopt.pricing import MODEL_PRICING, estimate_cost
from tokenopt.router import route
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
