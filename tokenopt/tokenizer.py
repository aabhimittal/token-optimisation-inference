"""Token counting.

Uses ``tiktoken`` when installed for exact BPE counts; otherwise falls back to
a calibrated heuristic that tracks GPT/Claude-style tokenisers closely enough
for budgeting and cost estimation.

The heuristic is script-aware. Modern BPE vocabularies are trained
Latin-heavy, so a naive "characters / 4" estimate under-counts CJK text by
3-5x and emoji by an order of magnitude -- a dangerous failure mode when the
estimate is what keeps you inside a context window. Wide scripts and
pictographs are therefore counted separately from Latin prose.
"""

from __future__ import annotations

import re
from functools import lru_cache

_WORD_RE = re.compile(r"[A-Za-z]+|\d|[^\sA-Za-z\d]")

# Average characters per token for English prose under modern BPE vocabularies.
_CHARS_PER_TOKEN = 4.0

# Han, Hiragana/Katakana, Hangul, and CJK compatibility blocks. cl100k splits
# these into roughly 1-2 tokens per character; o200k does better. 1.3 is a
# deliberate middle estimate.
_CJK_RE = re.compile(
    r"[぀-ヿ㐀-䶿一-鿿豈-﫿가-힯]"
)
_CJK_TOKENS_PER_CHAR = 1.3

# Pictographs, dingbats, regional indicators, and the variation selector /
# ZWJ glue that binds composite emoji. Each codepoint in a ZWJ sequence costs
# its own token (or more) under every mainstream tokenizer.
_EMOJI_RE = re.compile(
    "[\U0001f000-\U0001faff☀-➿\U0001f1e6-\U0001f1ff️‍]"
)
_EMOJI_TOKENS_PER_CHAR = 1.6

# Other non-Latin scripts (Cyrillic, Greek, Arabic, Hebrew, Devanagari, ...)
# tokenise worse than Latin but far better than CJK.
_OTHER_WIDE_RE = re.compile(r"[^\x00-\x7f]")
_OTHER_WIDE_TOKENS_PER_CHAR = 0.6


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

    Wide scripts are priced per character, then removed; what remains is
    Latin-ish text scored by blending a character-length estimate (good for
    prose) with a word/symbol-piece count (good for code and punctuation).
    """
    if not text:
        return 0

    wide_tokens = 0.0

    emoji_chars = _EMOJI_RE.findall(text)
    if emoji_chars:
        wide_tokens += len(emoji_chars) * _EMOJI_TOKENS_PER_CHAR
        text = _EMOJI_RE.sub("", text)

    cjk_chars = _CJK_RE.findall(text)
    if cjk_chars:
        wide_tokens += len(cjk_chars) * _CJK_TOKENS_PER_CHAR
        text = _CJK_RE.sub("", text)

    other_wide = _OTHER_WIDE_RE.findall(text)
    if other_wide:
        wide_tokens += len(other_wide) * _OTHER_WIDE_TOKENS_PER_CHAR
        text = _OTHER_WIDE_RE.sub("", text)

    piece_count = 0
    for p in _WORD_RE.findall(text):
        if p.isalpha():
            # Words beyond ~7 chars usually split into multiple BPE pieces.
            piece_count += 1 + max(0, (len(p) - 1) // 7)
        else:
            piece_count += 1
    char_estimate = len(text) / _CHARS_PER_TOKEN
    # Weighted blend, biased toward the structural piece count.
    latin_tokens = 0.6 * piece_count + 0.4 * char_estimate

    return max(1, round(latin_tokens + wide_tokens))


def count_tokens(text: str, encoding: str = "cl100k_base") -> int:
    """Count tokens in *text*.

    Exact when ``tiktoken`` is available, estimated otherwise. ``encoding``
    names a tiktoken encoding and is ignored by the heuristic fallback.
    """
    enc = _tiktoken_encoding(encoding)
    if enc is not None:
        return len(enc.encode(text))
    return heuristic_count(text)
