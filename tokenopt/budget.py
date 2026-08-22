"""Budget-aware context packing.

Given candidate context chunks and a query, rank chunks by relevance and pack
the best ones into a fixed token budget. This turns "dump everything into the
prompt" into "spend the budget where it pays", which is usually the single
largest token saving in retrieval-style workloads.

Relevance scoring is a lightweight TF-IDF-style keyword overlap -- no
embeddings or network calls -- chosen so packing itself costs zero tokens.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

from tokenopt.tokenizer import count_tokens

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "how", "in", "is", "it", "its", "of", "on", "or", "that",
    "the", "this", "to", "was", "what", "when", "where", "which", "who",
    "why", "will", "with",
}


def _terms(text: str) -> List[str]:
    return [
        t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS
    ]


@dataclass
class Chunk:
    """One candidate piece of context."""

    text: str
    source: str = ""
    # Pinned chunks are always included (first), regardless of score.
    pinned: bool = False
    tokens: int = field(init=False)

    def __post_init__(self) -> None:
        self.tokens = count_tokens(self.text)


@dataclass
class PackResult:
    included: List[Chunk]
    excluded: List[Chunk]
    scores: Dict[int, float]  # index into the original sequence -> score
    budget: int
    used_tokens: int

    @property
    def tokens_saved(self) -> int:
        """Tokens avoided versus naively including every chunk."""
        return sum(c.tokens for c in self.excluded)


def score_chunks(chunks: Sequence[Chunk], query: str) -> Dict[int, float]:
    """Score each chunk's relevance to *query* (higher is more relevant).

    TF-IDF-weighted overlap: query terms that appear in few chunks are worth
    more, and term frequency within a chunk is dampened logarithmically.
    Scores are length-normalised so long chunks don't win by volume alone.
    """
    query_terms = set(_terms(query))
    n = len(chunks)
    if not query_terms or n == 0:
        return {i: 0.0 for i in range(n)}

    chunk_terms: List[Dict[str, int]] = []
    df: Dict[str, int] = {}
    for chunk in chunks:
        counts: Dict[str, int] = {}
        for t in _terms(chunk.text):
            counts[t] = counts.get(t, 0) + 1
        chunk_terms.append(counts)
        for t in set(counts) & query_terms:
            df[t] = df.get(t, 0) + 1

    scores: Dict[int, float] = {}
    for i, counts in enumerate(chunk_terms):
        score = 0.0
        for t in query_terms:
            tf = counts.get(t, 0)
            if tf:
                idf = math.log((n + 1) / (df[t] + 0.5))
                score += (1 + math.log(tf)) * max(idf, 0.1)
        # Dampened length normalisation.
        score /= math.sqrt(max(sum(counts.values()), 1))
        scores[i] = score
    return scores


def pack_context(
    chunks: Sequence[Chunk],
    query: str,
    budget: int,
    min_score: float = 0.0,
    preserve_order: bool = True,
) -> PackResult:
    """Select the most relevant chunks that fit within *budget* tokens.

    Greedy by score-per-relevance (pinned chunks first, then best score).
    ``min_score`` drops chunks below a relevance floor even when the budget
    has room -- irrelevant context costs tokens *and* dilutes attention.
    ``preserve_order`` re-sorts the selection back into input order, which
    keeps documents coherent for the model.
    """
    scores = score_chunks(chunks, query)
    order = sorted(
        range(len(chunks)),
        key=lambda i: (not chunks[i].pinned, -scores[i]),
    )

    included_idx: List[int] = []
    used = 0
    for i in order:
        chunk = chunks[i]
        if not chunk.pinned and scores[i] <= min_score and min_score > 0:
            continue
        if used + chunk.tokens > budget:
            if chunk.pinned:
                # Pinned chunks are contractual: fail loudly, don't drop.
                raise ValueError(
                    f"Pinned chunk from {chunk.source or 'input'} "
                    f"({chunk.tokens} tokens) exceeds remaining budget "
                    f"({budget - used} of {budget})."
                )
            continue
        included_idx.append(i)
        used += chunk.tokens

    if preserve_order:
        included_idx.sort()

    included_set = set(included_idx)
    included = [chunks[i] for i in included_idx]
    excluded = [c for i, c in enumerate(chunks) if i not in included_set]
    return PackResult(
        included=included,
        excluded=excluded,
        scores=scores,
        budget=budget,
        used_tokens=used,
    )


def split_text(
    text: str,
    max_chunk_tokens: int = 300,
    source: str = "",
) -> List[Chunk]:
    """Split *text* into paragraph-aligned chunks of at most ~max_chunk_tokens.

    Paragraphs are kept whole where possible; oversized paragraphs are split
    on sentence boundaries.
    """
    if max_chunk_tokens <= 0:
        raise ValueError("max_chunk_tokens must be positive.")

    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[Chunk] = []
    buf: List[str] = []
    buf_tokens = 0

    def flush() -> None:
        nonlocal buf, buf_tokens
        if buf:
            chunks.append(Chunk("\n\n".join(buf), source=source))
            buf, buf_tokens = [], 0

    def emit_oversized(fragment: str) -> None:
        """Force *fragment* under the limit when no natural boundary exists.

        Minified JSON, base64 blobs, and logs without sentence punctuation
        have no paragraph or sentence breaks at all. Splitting on words, then
        on raw characters, guarantees termination -- without this a single
        pathological input yields one chunk that can never fit any budget.
        """
        words = fragment.split(" ")
        wbuf: List[str] = []
        wtoks = 0
        for w in words:
            wt = count_tokens(w)
            if wt > max_chunk_tokens:
                if wbuf:
                    chunks.append(Chunk(" ".join(wbuf), source=source))
                    wbuf, wtoks = [], 0
                # Character-level split, sized from the observed token density.
                span = max(1, int(len(w) * max_chunk_tokens / max(wt, 1)))
                for start in range(0, len(w), span):
                    chunks.append(Chunk(w[start : start + span], source=source))
                continue
            if wbuf and wtoks + wt > max_chunk_tokens:
                chunks.append(Chunk(" ".join(wbuf), source=source))
                wbuf, wtoks = [], 0
            wbuf.append(w)
            wtoks += wt
        if wbuf:
            chunks.append(Chunk(" ".join(wbuf), source=source))

    for para in paragraphs:
        p_tokens = count_tokens(para)
        if p_tokens > max_chunk_tokens:
            flush()
            sentences = re.split(r"(?<=[.!?])\s+", para)
            sbuf: List[str] = []
            stoks = 0
            for s in sentences:
                st = count_tokens(s)
                if st > max_chunk_tokens:
                    if sbuf:
                        chunks.append(Chunk(" ".join(sbuf), source=source))
                        sbuf, stoks = [], 0
                    emit_oversized(s)
                    continue
                if sbuf and stoks + st > max_chunk_tokens:
                    chunks.append(Chunk(" ".join(sbuf), source=source))
                    sbuf, stoks = [], 0
                sbuf.append(s)
                stoks += st
            if sbuf:
                chunks.append(Chunk(" ".join(sbuf), source=source))
            continue
        if buf and buf_tokens + p_tokens > max_chunk_tokens:
            flush()
        buf.append(para)
        buf_tokens += p_tokens
    flush()
    return chunks
