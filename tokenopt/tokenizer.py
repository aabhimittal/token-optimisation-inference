"""Token counting.

Uses ``tiktoken`` when installed for exact BPE counts; otherwise falls back to
a calibrated heuristic that tracks GPT/Claude-style tokenisers closely enough
for budgeting and cost estimation (typically within ~10%).
"""

from __future__ import annotations

import re
from functools import lru_cache

_WORD_RE = re.compile(r"[A-Za-z]+|\d|[^\sA-Za-z\d]")

# Average characters per token for English prose under modern BPE vocabularies.
_CHARS_PER_TOKEN = 4.0


@lru_cache(maxsize=8)
def _tiktoken_encoding(name: str):
    try:
        import tiktoken
    except ImportError:
        return None
    try:
        return tiktoken.get_encoding(name)
    except Exception:
        return None


def heuristic_count(text: str) -> int:
    """Estimate the token count of *text* without a tokenizer library.

    Blends two signals: a character-length estimate (good for prose) and a
    word/symbol-piece count (good for code and punctuation-heavy text). Long
    words cost extra sub-word pieces; digits and symbols tokenise one-by-one,
    which the regex already captures.
    """
    if not text:
        return 0
    pieces = _WORD_RE.findall(text)
    piece_count = 0
    for p in pieces:
        if p.isalpha():
            # Words beyond ~7 chars usually split into multiple BPE pieces.
            piece_count += 1 + max(0, (len(p) - 1) // 7)
        else:
            piece_count += 1
    char_estimate = len(text) / _CHARS_PER_TOKEN
    # Weighted blend, biased toward the structural piece count.
    return max(1, round(0.6 * piece_count + 0.4 * char_estimate))


def count_tokens(text: str, encoding: str = "cl100k_base") -> int:
    """Count tokens in *text*.

    Exact when ``tiktoken`` is available, estimated otherwise. ``encoding``
    names a tiktoken encoding and is ignored by the heuristic fallback.
    """
    enc = _tiktoken_encoding(encoding)
    if enc is not None:
        return len(enc.encode(text))
    return heuristic_count(text)
