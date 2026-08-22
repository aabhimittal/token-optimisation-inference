"""Near-duplicate context elimination.

Retrieval pipelines routinely return the same passage several times: chunk
windows overlap, documents get re-indexed under different ids, and the same
boilerplate header rides along with every hit. Paying to send that passage
three times buys nothing and actively dilutes attention.

Exact-match deduplication misses all of it, because the copies differ by a
few words. This module finds *near* duplicates using word-shingle Jaccard
similarity, accelerated by MinHash + LSH banding so it stays linear-ish
instead of comparing every pair:

- shingle each chunk into overlapping word n-grams
- build a MinHash signature per chunk (deterministic -- no PYTHONHASHSEED
  dependence, so results are reproducible across processes)
- band the signatures into LSH buckets to generate candidate pairs
- verify candidates exactly with Jaccard *and* containment

Containment matters as much as Jaccard here: a 40-word chunk fully contained
inside a 400-word chunk has a Jaccard of only ~0.1, but it is 100% redundant.
"""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from tokenopt.budget import Chunk

_WORD_RE = re.compile(r"[a-z0-9]+")

# A 61-bit Mersenne prime, standard for MinHash permutations.
_MERSENNE = (1 << 61) - 1
_NUM_PERM = 64
_BANDS = 16
_ROWS = _NUM_PERM // _BANDS  # 4 -> catches pairs above ~0.5 similarity


def _permutations(num: int) -> List[Tuple[int, int]]:
    """Deterministic (a, b) coefficients for ``h(x) = (a*x + b) mod p``."""
    perms = []
    for i in range(num):
        a = (zlib.crc32(f"a{i}".encode()) * 2 + 1) % _MERSENNE  # odd => invertible
        b = zlib.crc32(f"b{i}".encode()) % _MERSENNE
        perms.append((a, b))
    return perms


_PERMS = _permutations(_NUM_PERM)


def shingles(text: str, k: int = 5) -> FrozenSet[str]:
    """Overlapping word k-grams of *text*.

    Texts shorter than *k* words fall back to their word set, so short chunks
    still compare meaningfully instead of producing an empty signature.
    """
    words = _WORD_RE.findall(text.lower())
    if not words:
        return frozenset()
    if len(words) < k:
        return frozenset(words)
    return frozenset(
        " ".join(words[i : i + k]) for i in range(len(words) - k + 1)
    )


def minhash(shingle_set: FrozenSet[str]) -> Tuple[int, ...]:
    """MinHash signature for a shingle set."""
    if not shingle_set:
        return tuple([_MERSENNE] * _NUM_PERM)
    base = [zlib.crc32(s.encode()) for s in shingle_set]
    return tuple(
        min((a * h + b) % _MERSENNE for h in base) for a, b in _PERMS
    )


def jaccard(a: FrozenSet[str], b: FrozenSet[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if not inter:
        return 0.0
    return inter / len(a | b)


def containment(a: FrozenSet[str], b: FrozenSet[str]) -> float:
    """Fraction of the *smaller* set contained in the other."""
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


@dataclass
class DuplicateGroup:
    """One representative chunk and the near-duplicates it subsumes."""

    kept_index: int
    duplicate_indices: List[int] = field(default_factory=list)
    similarity: Dict[int, float] = field(default_factory=dict)


@dataclass
class DedupeResult:
    kept: List[Chunk]
    dropped: List[Chunk]
    groups: List[DuplicateGroup]

    @property
    def tokens_saved(self) -> int:
        return sum(c.tokens for c in self.dropped)

    def describe(self) -> str:
        if not self.dropped:
            return f"no near-duplicates among {len(self.kept)} chunks"
        return (
            f"dropped {len(self.dropped)} near-duplicate chunk(s), "
            f"saving {self.tokens_saved} tokens; "
            f"{len(self.kept)} chunks kept"
        )


# A shingle present in more chunks than this discriminates nothing (it is
# boilerplate), and pairing every chunk that shares it would be quadratic.
_MAX_POSTINGS = 200


def _lsh_pairs(signatures: Sequence[Tuple[int, ...]]) -> Set[Tuple[int, int]]:
    """LSH banding: chunks sharing any band are candidate duplicates.

    Recall is strong above roughly 0.5 Jaccard and falls away below it.
    """
    pairs: Set[Tuple[int, int]] = set()
    for band in range(_BANDS):
        buckets: Dict[Tuple[int, ...], List[int]] = {}
        lo = band * _ROWS
        hi = lo + _ROWS
        for idx, sig in enumerate(signatures):
            buckets.setdefault(sig[lo:hi], []).append(idx)
        for members in buckets.values():
            if len(members) < 2:
                continue
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    pairs.add((members[i], members[j]))
    return pairs


def _overlap_pairs(
    shingle_sets: Sequence[FrozenSet[str]],
) -> Set[Tuple[int, int]]:
    """Candidate pairs from an inverted shingle index.

    LSH alone cannot find *containment*: a short passage quoted verbatim
    inside a long document shares few shingles relative to their union, so
    its Jaccard is low and banding never surfaces the pair -- even though the
    short chunk is 100% redundant and is exactly what a retriever duplicates.
    An inverted index catches any pair sharing at least one shingle, which is
    precisely the set of pairs whose similarity could be non-zero.
    """
    postings: Dict[str, List[int]] = {}
    for idx, shingle_set in enumerate(shingle_sets):
        for sh in shingle_set:
            postings.setdefault(sh, []).append(idx)

    pairs: Set[Tuple[int, int]] = set()
    for members in postings.values():
        if len(members) < 2 or len(members) > _MAX_POSTINGS:
            continue
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pairs.add((members[i], members[j]))
    return pairs


def _candidate_pairs(
    signatures: Sequence[Tuple[int, ...]],
    shingle_sets: Sequence[FrozenSet[str]],
) -> Set[Tuple[int, int]]:
    """Union of LSH (high-Jaccard) and inverted-index (containment) candidates."""
    return _lsh_pairs(signatures) | _overlap_pairs(shingle_sets)


def _anchor_conflict(victim: str, keeper: str) -> List[str]:
    """Guarded anchors on which two chunks disagree, in either direction.

    The comparison is deliberately symmetric. Checking only "anchors the
    victim adds" would happily drop "You must rotate the key" in favour of
    "You must **not** rotate the key", because the survivor's anchor set is a
    superset of the victim's -- the single most damaging collapse this module
    could make.

    Lexical similarity cannot distinguish "same meaning, different words" from
    "opposite meaning, same words". Measured on real text, a negation flip
    ("must not rotate" -> "must rotate") scores *higher* similarity than a
    harmless synonym swap ("administrator" -> "admin"), because the flip
    changes one short token while the swap changes a long one.

    Any threshold low enough to collapse paraphrases is therefore also low
    enough to collapse contradictions -- silently, and with no way to detect
    it downstream. This guard closes that hole: a chunk is never dropped if
    it carries a negation, quantity, or identifier absent from the chunk
    replacing it, whatever the similarity score says.
    """
    from tokenopt.safety import extract_anchors  # local: avoids import cycle

    guarded = {"negation", "number", "currency", "percent", "date", "version"}

    def guarded_values(text: str) -> Set[str]:
        return {
            a.value.lower()
            for a in extract_anchors(text)
            if a.kind in guarded
        }

    return sorted(guarded_values(victim) ^ guarded_values(keeper))


def dedupe_chunks(
    chunks: Sequence[Chunk],
    threshold: float = 0.8,
    containment_threshold: float = 0.9,
    shingle_size: int = 5,
    guard_anchors: bool = True,
) -> DedupeResult:
    """Drop chunks that are near-duplicates of one already kept.

    A chunk is redundant when its Jaccard similarity to a kept chunk reaches
    *threshold*, or when *containment_threshold* of its content is already
    present in a kept chunk. When two chunks are mutually redundant the
    longer one is kept, since it is the superset.

    Defaults are deliberately conservative. Dropping a chunk is lossy and
    irreversible, so the defaults collapse only near-identical or fully
    contained text; genuine paraphrases are kept. Lower the thresholds to
    dedupe harder -- ``guard_anchors`` (on by default) keeps that safe by
    refusing to drop any chunk carrying a negation or quantity the survivor
    lacks.

    Pinned chunks are never dropped, and are preferred as representatives.
    """
    n = len(chunks)
    if n < 2:
        return DedupeResult(kept=list(chunks), dropped=[], groups=[])

    shingle_sets = [shingles(c.text, k=shingle_size) for c in chunks]
    signatures = [minhash(s) for s in shingle_sets]

    # Union-like assignment: walk candidates, map duplicates onto a survivor.
    dropped_by: Dict[int, int] = {}
    similarity: Dict[int, float] = {}

    for i, j in sorted(_candidate_pairs(signatures, shingle_sets)):
        if i in dropped_by or j in dropped_by:
            continue
        si, sj = shingle_sets[i], shingle_sets[j]
        jac = jaccard(si, sj)
        cont = containment(si, sj)
        if jac < threshold and cont < containment_threshold:
            continue

        # Decide which survives: pinned wins, then the larger chunk.
        if chunks[i].pinned and not chunks[j].pinned:
            keeper, victim = i, j
        elif chunks[j].pinned and not chunks[i].pinned:
            keeper, victim = j, i
        elif len(si) >= len(sj):
            keeper, victim = i, j
        else:
            keeper, victim = j, i

        if chunks[victim].pinned:
            continue
        if guard_anchors and _anchor_conflict(
            chunks[victim].text, chunks[keeper].text
        ):
            continue
        dropped_by[victim] = keeper
        similarity[victim] = max(jac, cont)

    groups: Dict[int, DuplicateGroup] = {}
    for victim, keeper in sorted(dropped_by.items()):
        # Resolve transitive chains so every victim points at a live keeper.
        while keeper in dropped_by:
            keeper = dropped_by[keeper]
        group = groups.setdefault(keeper, DuplicateGroup(kept_index=keeper))
        group.duplicate_indices.append(victim)
        group.similarity[victim] = similarity[victim]

    dropped_idx = set(dropped_by)
    return DedupeResult(
        kept=[c for i, c in enumerate(chunks) if i not in dropped_idx],
        dropped=[c for i, c in enumerate(chunks) if i in dropped_idx],
        groups=[groups[k] for k in sorted(groups)],
    )
