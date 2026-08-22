"""Compression safety verification.

Compression is only worth doing if the output is unchanged. Rule-based
compressors are fast and cheap but occasionally destructive -- a rewrite rule
can swallow a negation, a filler pattern can eat a digit, a boilerplate
pattern can consume a sentence that mattered.

This module makes the risk measurable. It extracts *semantic anchors* from a
prompt -- the substrings whose loss would change the correct answer -- and
verifies that every one of them survives compression:

- numbers, currency amounts, percentages, and units
- dates and times
- URLs, emails, file paths, and IP addresses
- identifiers (snake_case, camelCase, CONSTANTS, hex ids, UUIDs)
- quoted strings
- negations ("not", "never", "except", "must not")

:func:`safe_compress` uses this to compress as hard as it can while staying
provably anchor-preserving, falling back a level at a time and ultimately
returning the original untouched. That turns "aggressive compression is
risky" into a bounded, auditable operation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from tokenopt.compress import CompressionLevel, CompressionResult, compress

# Order matters only for readability; all patterns are applied.
_ANCHOR_PATTERNS: Dict[str, str] = {
    # Contact / locators first -- they contain digits and dots that the
    # numeric patterns would otherwise shred into meaningless fragments.
    "url": r"https?://[^\s<>()\[\]{}\"']+|www\.[^\s<>()\[\]{}\"']+",
    "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    "ip": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "uuid": r"\b[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}\b",
    "path": r"(?:[A-Za-z]:\\|\.{0,2}/)[\w.\-/\\]+",
    "date": r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b",
    "time": r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:[APap]\.?[Mm]\.?)?\b",
    "currency": r"[$€£¥]\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?(?:USD|EUR|GBP|JPY|INR)\b",
    "percent": r"\b\d+(?:\.\d+)?\s?%",
    "version": r"\bv?\d+\.\d+(?:\.\d+)*(?:-[\w.]+)?\b",
    "hex": r"\b0[xX][0-9a-fA-F]+\b|\b[0-9a-fA-F]{7,40}\b",
    "number": r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\w.])",
    "identifier": r"\b(?:[a-z]+(?:_[a-z0-9]+)+|[a-z]+(?:[A-Z][a-z0-9]*)+|[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)\b",
    "quoted": r"\"[^\"\n]{1,200}\"|'[^'\n]{1,200}'|`[^`\n]{1,200}`",
    "negation": r"\b(?:not|never|no|none|without|except|unless|avoid|don't|do not|must not|cannot|can't|shouldn't)\b",
}

_COMPILED = {
    name: re.compile(pat, re.IGNORECASE if name == "negation" else 0)
    for name, pat in _ANCHOR_PATTERNS.items()
}


@dataclass(frozen=True)
class Anchor:
    kind: str
    value: str

    def __str__(self) -> str:  # pragma: no cover - display helper
        return f"{self.kind}:{self.value}"


@dataclass
class SafetyReport:
    """Result of verifying a compression."""

    anchors_before: List[Anchor]
    anchors_after: List[Anchor]
    lost: List[Anchor] = field(default_factory=list)
    strict_counts: bool = False

    @property
    def safe(self) -> bool:
        return not self.lost

    @property
    def retention(self) -> float:
        """Fraction of anchors that survived (1.0 when nothing was lost)."""
        total = (
            len(self.anchors_before)
            if self.strict_counts
            else len(set(self.anchors_before))
        )
        if not total:
            return 1.0
        return 1 - len(self.lost) / total

    def describe(self) -> str:
        if self.safe:
            return f"safe: all {len(self.anchors_before)} anchors preserved"
        losses = ", ".join(str(a) for a in self.lost[:8])
        more = "" if len(self.lost) <= 8 else f" (+{len(self.lost) - 8} more)"
        return (
            f"UNSAFE: lost {len(self.lost)}/{len(self.anchors_before)} "
            f"anchors -- {losses}{more}"
        )


def extract_anchors(text: str) -> List[Anchor]:
    """Extract semantic anchors from *text*.

    Regions already claimed by an earlier (more specific) pattern are masked
    out, so the digits inside a URL or a UUID are not also reported as bare
    numbers.
    """
    claimed = bytearray(len(text))
    anchors: List[Anchor] = []
    for kind, pattern in _COMPILED.items():
        for m in pattern.finditer(text):
            start, end = m.span()
            if any(claimed[start:end]):
                continue
            claimed[start:end] = b"\x01" * (end - start)
            value = m.group(0).strip()
            if value:
                anchors.append(Anchor(kind, value))
    return anchors


def _multiset(anchors: Sequence[Anchor]) -> Dict[Anchor, int]:
    counts: Dict[Anchor, int] = {}
    for a in anchors:
        counts[a] = counts.get(a, 0) + 1
    return counts


def verify(
    original: str,
    compressed: str,
    strict_counts: bool = False,
) -> SafetyReport:
    """Check that every semantic anchor in *original* survives in *compressed*.

    By default an anchor counts as preserved if its **value** still appears.
    Anchors are matched by value, not position, so reordering is not a
    violation.

    Counting occurrences instead (``strict_counts=True``) sounds stricter but
    is wrong as a default, because it fights the pipeline's own lossless
    passes. Removing an exactly duplicated instruction line -- "Do not exceed
    15% CPU." stated twice -- is semantically lossless, yet halves the
    occurrence count of both anchors in it. Under multiset comparison that
    reads as data loss, so :func:`safe_compress` would refuse every level and
    return the prompt uncompressed. Repeated instructions are common enough in
    system prompts that this would quietly disable compression for a large
    share of real traffic.

    Use ``strict_counts=True`` when repetition itself is meaningful (tabular
    data, transcripts, test fixtures).
    """
    before = extract_anchors(original)
    after = extract_anchors(compressed)
    lost: List[Anchor] = []

    if strict_counts:
        after_counts = _multiset(after)
        for anchor, needed in _multiset(before).items():
            available = after_counts.get(anchor, 0)
            if available >= needed:
                continue
            # A negation may legitimately re-tokenise ("do not" -> "don't");
            # fall back to a raw substring check before declaring it lost.
            if anchor.kind == "negation" and anchor.value in compressed:
                continue
            lost.extend([anchor] * (needed - available))
    else:
        after_values = {a.value for a in after}
        for anchor in dict.fromkeys(before):  # distinct, order-preserving
            if anchor.value in after_values or anchor.value in compressed:
                continue
            lost.append(anchor)

    return SafetyReport(
        anchors_before=before,
        anchors_after=after,
        lost=lost,
        strict_counts=strict_counts,
    )


@dataclass
class SafeCompressionResult:
    """A compression that has been proven anchor-preserving."""

    result: CompressionResult
    level_used: CompressionLevel
    level_requested: CompressionLevel
    report: SafetyReport
    downgraded: bool

    @property
    def compressed(self) -> str:
        return self.result.compressed

    @property
    def tokens_saved(self) -> int:
        return self.result.tokens_saved


def safe_compress(
    text: str,
    level: CompressionLevel = CompressionLevel.AGGRESSIVE,
) -> SafeCompressionResult:
    """Compress as hard as possible without losing any semantic anchor.

    Tries *level*, then each gentler level in turn. If even ``LIGHT``
    compression would drop an anchor, the original text is returned unchanged
    -- the guarantee is never traded away for a saving.
    """
    requested = CompressionLevel(level)
    for candidate in sorted(
        (l for l in CompressionLevel if l <= requested), reverse=True
    ):
        result = compress(text, level=candidate)
        report = verify(text, result.compressed)
        if report.safe:
            return SafeCompressionResult(
                result=result,
                level_used=candidate,
                level_requested=requested,
                report=report,
                downgraded=candidate != requested,
            )

    identity = CompressionResult(
        original=text,
        compressed=text,
        original_tokens=result.original_tokens,
        compressed_tokens=result.original_tokens,
        applied=[],
    )
    return SafeCompressionResult(
        result=identity,
        level_used=CompressionLevel.LIGHT,
        level_requested=requested,
        report=verify(text, text),
        downgraded=True,
    )
