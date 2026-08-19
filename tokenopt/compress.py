"""Prompt compression.

A pipeline of rule-based transforms ordered from lossless to mildly lossy.
The guiding principle: remove tokens the model does not need to produce the
same output, never tokens that carry task-relevant information.

Levels
------
- ``LIGHT``: lossless only -- line-ending and whitespace normalisation,
  invisible/control character removal, duplicate-line removal, JSON
  minification inside fenced blocks.
- ``MEDIUM``: adds politeness/filler-phrase removal and verbose-construction
  rewrites ("in order to" -> "to"). Meaning-preserving for instructions.
- ``AGGRESSIVE``: additionally strips code comments inside fenced code blocks
  and drops standalone boilerplate sentences ("Let me know if you have any
  questions."). Safe for most prompts, but review when comments are the point.

Use :func:`tokenopt.safety.safe_compress` when compressing untrusted or
high-stakes prompts -- it verifies that no semantic anchors were lost and
automatically falls back to a gentler level if any were.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Callable, List, Tuple

from tokenopt.tokenizer import count_tokens


class CompressionLevel(IntEnum):
    LIGHT = 1
    MEDIUM = 2
    AGGRESSIVE = 3


@dataclass
class CompressionResult:
    original: str
    compressed: str
    original_tokens: int
    compressed_tokens: int
    applied: List[str] = field(default_factory=list)

    @property
    def tokens_saved(self) -> int:
        return self.original_tokens - self.compressed_tokens

    @property
    def ratio(self) -> float:
        """Compressed size as a fraction of the original (1.0 = no change)."""
        if self.original_tokens == 0:
            return 1.0
        return self.compressed_tokens / self.original_tokens


# Matches fences of three-or-more backticks, closing only on a run of the same
# length, so a 4-backtick block may legally contain 3-backtick blocks. An
# unterminated fence extends to end-of-input rather than silently exposing the
# code to prose transforms.
_FENCE_RE = re.compile(
    r"(?P<fence>`{3,})[^\n]*\n.*?(?:(?P=fence)|\Z)", re.DOTALL
)

# Zero-width and bidi-control characters. These are pure token waste and a
# known prompt-injection vector. U+200D (ZWJ) is deliberately excluded: it is
# load-bearing inside composite emoji.
_INVISIBLE_RE = re.compile("[​‌⁠﻿‎‏‪-‮]")

# C0/C1 control characters except tab and newline.
_CONTROL_RE = re.compile("[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f-\x9f]")

# A line that is mostly digits and delimiters is probably a data row, where
# duplicates are meaningful rather than redundant.
_DATA_ROW_RE = re.compile(r"^[\d\s.,;:|+\-eE/\\%$()]*$")


def _split_fences(text: str) -> List[Tuple[str, bool]]:
    """Split *text* into (segment, is_fenced_code) pairs, preserving order."""
    parts: List[Tuple[str, bool]] = []
    pos = 0
    for m in _FENCE_RE.finditer(text):
        if m.start() > pos:
            parts.append((text[pos : m.start()], False))
        parts.append((m.group(0), True))
        pos = m.end()
    if pos < len(text):
        parts.append((text[pos:], False))
    return parts


def _on_prose(fn: Callable[[str], str]) -> Callable[[str], str]:
    """Lift a prose transform so it skips fenced code blocks."""

    def wrapper(text: str) -> str:
        return "".join(
            seg if fenced else fn(seg) for seg, fenced in _split_fences(text)
        )

    return wrapper


# --------------------------------------------------------------------------
# LIGHT (lossless)
# --------------------------------------------------------------------------

def normalize_line_endings(text: str) -> str:
    """Fold CRLF/CR to LF.

    Applied to code blocks too: a stray carriage return costs a token per
    line and never changes what the model understands.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n")


def strip_invisible(text: str) -> str:
    """Remove zero-width, bidi-control, and C0/C1 control characters."""
    text = _INVISIBLE_RE.sub("", text)
    return _CONTROL_RE.sub("", text)


@_on_prose
def normalize_whitespace(text: str) -> str:
    """Collapse redundant whitespace within prose.

    Deliberately does *not* strip segment edges. This transform runs per
    prose segment, and the segments either side of a fenced code block are
    separated from it by exactly one newline. Stripping that newline glues
    the prose onto the fence marker (``here is code:```python``), which stops
    it being a code block at all -- the model then reads the source as prose.
    Leading/trailing whitespace for the document as a whole is trimmed once,
    at the end of the pipeline.
    """
    text = re.sub(r"[ \t]+", " ", text)          # runs of spaces/tabs
    text = re.sub(r" ?\n ?", "\n", text)          # spaces hugging newlines
    text = re.sub(r"\n{3,}", "\n\n", text)        # >1 blank line
    return text


@_on_prose
def dedupe_lines(text: str) -> str:
    """Drop exact duplicate non-blank lines, keeping first occurrences.

    Numeric/delimiter-only lines are exempt: in tabular data an identical row
    is a distinct record, not redundancy.
    """
    seen = set()
    out = []
    for line in text.split("\n"):
        key = line.strip()
        if not key:
            out.append(line)
            continue
        if _DATA_ROW_RE.match(key):
            out.append(line)
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(line)
    return "\n".join(out)


def minify_json_blocks(text: str) -> str:
    """Minify JSON inside ```json fences; leave anything unparseable alone.

    Deeply nested payloads can exhaust the interpreter stack inside the JSON
    parser; that is caught and treated as "not minifiable" rather than being
    allowed to kill the whole compression run.
    """

    def _minify(m: re.Match) -> str:
        body = m.group(1)
        try:
            return "```json\n" + json.dumps(
                json.loads(body), separators=(",", ":")
            ) + "\n```"
        except (json.JSONDecodeError, ValueError, RecursionError):
            return m.group(0)

    return re.sub(r"```json\s*\n(.*?)```", _minify, text, flags=re.DOTALL)


# --------------------------------------------------------------------------
# MEDIUM (meaning-preserving rewrites)
# --------------------------------------------------------------------------

_FILLER_PHRASES = [
    r"please note that\s*",
    r"it (?:is|'s) (?:important|worth noting) (?:to note )?that\s*",
    r"i would like you to\s+",
    r"i want you to\s+",
    r"i need you to\s+",
    r"could you please\s+",
    r"can you please\s+",
    r"please kindly\s+",
    r"kindly\s+",
    r"basically,?\s+",
    r"essentially,?\s+",
    r"as you can see,?\s+",
    r"needless to say,?\s+",
]

_REWRITES = [
    (r"\bin order to\b", "to"),
    (r"\bdue to the fact that\b", "because"),
    (r"\bat this point in time\b", "now"),
    (r"\bin the event that\b", "if"),
    (r"\bwith regard to\b", "about"),
    (r"\bfor the purpose of\b", "for"),
    (r"\bin spite of the fact that\b", "although"),
    (r"\ba large number of\b", "many"),
    (r"\bthe majority of\b", "most"),
    (r"\bmake sure to\b", ""),
    (r"\bgo ahead and\b", ""),
]


@_on_prose
def strip_filler(text: str) -> str:
    for pat in _FILLER_PHRASES:
        text = re.sub(pat, "", text, flags=re.IGNORECASE)
    for pat, repl in _REWRITES:
        text = re.sub(pat, repl, text, flags=re.IGNORECASE)
    # Rewrites can leave doubled spaces or orphaned capitalisation issues.
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"^ ", "", text, flags=re.MULTILINE)
    return text


# --------------------------------------------------------------------------
# AGGRESSIVE (mildly lossy)
# --------------------------------------------------------------------------

_BOILERPLATE_SENTENCES = [
    r"let me know if you have any questions\.?",
    r"thanks? (?:so much |a lot )?in advance[.!]?",
    r"i hope this makes sense\.?",
    r"hope that helps\.?",
    r"feel free to ask (?:me )?(?:any questions|anything)\.?",
]


@_on_prose
def strip_boilerplate(text: str) -> str:
    for pat in _BOILERPLATE_SENTENCES:
        text = re.sub(pat, "", text, flags=re.IGNORECASE)
    return text


def strip_code_comments(text: str) -> str:
    """Remove full-line ``#`` and ``//`` comments inside fenced code blocks.

    Inline (trailing) comments are kept -- removing them risks breaking
    strings that merely contain the comment marker. Shebangs are kept because
    removing one changes how the script executes.
    """

    def _strip(m: re.Match) -> str:
        block = m.group(0)
        lines = block.split("\n")
        kept = [
            line
            for line in lines
            if not re.match(r"^\s*(#(?!!)|//)", line)
        ]
        return "\n".join(kept)

    return _FENCE_RE.sub(_strip, text)


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------

_PIPELINE: List[Tuple[str, CompressionLevel, Callable[[str], str]]] = [
    ("normalize_line_endings", CompressionLevel.LIGHT, normalize_line_endings),
    ("strip_invisible", CompressionLevel.LIGHT, strip_invisible),
    ("minify_json_blocks", CompressionLevel.LIGHT, minify_json_blocks),
    ("dedupe_lines", CompressionLevel.LIGHT, dedupe_lines),
    ("strip_filler", CompressionLevel.MEDIUM, strip_filler),
    ("strip_boilerplate", CompressionLevel.AGGRESSIVE, strip_boilerplate),
    ("strip_code_comments", CompressionLevel.AGGRESSIVE, strip_code_comments),
    # Whitespace last: earlier passes may leave gaps it cleans up.
    ("normalize_whitespace", CompressionLevel.LIGHT, normalize_whitespace),
]


def compress(
    text: str,
    level: CompressionLevel = CompressionLevel.MEDIUM,
) -> CompressionResult:
    """Compress *text*, applying every transform at or below *level*.

    Transforms that don't change the text are not listed in ``applied``.
    """
    original_tokens = count_tokens(text)
    current = text
    applied: List[str] = []
    for name, min_level, fn in _PIPELINE:
        if level >= min_level:
            new = fn(current)
            if new != current:
                applied.append(name)
                current = new
    # Trim the document edges once, where no fence boundary can be harmed.
    trimmed = current.strip()
    if trimmed != current:
        current = trimmed
        if "normalize_whitespace" not in applied:
            applied.append("normalize_whitespace")
    return CompressionResult(
        original=text,
        compressed=current,
        original_tokens=original_tokens,
        compressed_tokens=count_tokens(current),
        applied=applied,
    )
