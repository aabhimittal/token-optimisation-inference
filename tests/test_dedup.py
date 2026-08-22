"""Near-duplicate context elimination."""

import pytest

from tokenopt.budget import Chunk
from tokenopt.dedup import (
    containment,
    dedupe_chunks,
    jaccard,
    minhash,
    shingles,
)

BASE = (
    "The API key is rotated every ninety days through the security console "
    "by an administrator with the owner role."
)
NEAR = (
    "The API key is rotated every ninety days through the security console "
    "by an admin with the owner role."
)
UNRELATED = (
    "Quarterly revenue grew twelve percent year over year across every "
    "region we operate in worldwide."
)
CONTAINED = "rotated every ninety days through the security console"


def test_shingles_are_word_ngrams():
    s = shingles("a b c d e f", k=5)
    assert "a b c d e" in s
    assert "b c d e f" in s


def test_short_text_falls_back_to_word_set():
    s = shingles("only three words", k=5)
    assert s == frozenset({"only", "three", "words"})


def test_shingles_empty_text():
    assert shingles("") == frozenset()
    assert shingles("!!! ???") == frozenset()


def test_minhash_is_deterministic_across_calls():
    a = minhash(shingles(BASE))
    b = minhash(shingles(BASE))
    assert a == b


def test_minhash_of_empty_set_is_stable():
    sig = minhash(frozenset())
    assert len(set(sig)) == 1


def test_jaccard_bounds():
    s = shingles(BASE)
    assert jaccard(s, s) == 1.0
    assert jaccard(s, shingles(UNRELATED)) == 0.0
    assert jaccard(frozenset(), s) == 0.0


def test_containment_detects_subset():
    assert containment(shingles(CONTAINED), shingles(BASE)) == 1.0


def test_identical_duplicate_is_dropped():
    result = dedupe_chunks([Chunk(BASE, "a"), Chunk(BASE, "b")])
    assert len(result.kept) == 1
    assert result.tokens_saved > 0


def test_paraphrase_survives_conservative_default():
    """Defaults are deliberately lossy-averse: a paraphrase is not redundant."""
    assert jaccard(shingles(BASE), shingles(NEAR)) < 0.8
    result = dedupe_chunks([Chunk(BASE, "a"), Chunk(NEAR, "b")])
    assert len(result.kept) == 2


def test_paraphrase_collapses_at_lower_threshold():
    result = dedupe_chunks(
        [Chunk(BASE, "a"), Chunk(NEAR, "b")],
        threshold=0.5,
        containment_threshold=0.6,
    )
    assert len(result.kept) == 1


def test_unrelated_chunks_are_both_kept():
    result = dedupe_chunks([Chunk(BASE, "a"), Chunk(UNRELATED, "b")])
    assert len(result.kept) == 2
    assert result.dropped == []


def test_contained_chunk_is_dropped_despite_low_jaccard():
    """LSH alone misses this; the inverted index must catch it."""
    assert jaccard(shingles(CONTAINED), shingles(BASE)) < 0.5
    result = dedupe_chunks([Chunk(BASE, "long"), Chunk(CONTAINED, "short")])
    assert [c.source for c in result.kept] == ["long"]


def test_longer_chunk_survives_when_mutually_redundant():
    result = dedupe_chunks([Chunk(CONTAINED, "short"), Chunk(BASE, "long")])
    assert [c.source for c in result.kept] == ["long"]


def test_pinned_chunk_is_never_dropped():
    result = dedupe_chunks(
        [Chunk(BASE, "a"), Chunk(NEAR, "b", pinned=True)]
    )
    kept_sources = [c.source for c in result.kept]
    assert "b" in kept_sources


def test_exact_duplicates_collapse_to_one():
    chunks = [Chunk(BASE, f"copy{i}") for i in range(5)]
    result = dedupe_chunks(chunks)
    assert len(result.kept) == 1
    assert len(result.dropped) == 4


def test_groups_report_what_subsumed_what():
    result = dedupe_chunks([Chunk(BASE, "a"), Chunk(BASE, "b")])
    assert len(result.groups) == 1
    group = result.groups[0]
    assert group.duplicate_indices == [1]
    assert group.similarity[1] >= 0.8


# -- the anchor guard: similarity alone is not a safe drop criterion --------

NEG = "You must not rotate the API key manually under any circumstances at all."
POS = "You must rotate the API key manually under any circumstances at all."


def test_negation_flip_scores_higher_than_benign_paraphrase():
    """Why the guard exists: the dangerous pair looks *more* similar."""
    flip = containment(shingles(NEG), shingles(POS))
    benign = containment(shingles(BASE), shingles(NEAR))
    assert flip > benign


def test_contradictory_chunks_never_collapse_even_at_low_threshold():
    result = dedupe_chunks(
        [Chunk(NEG, "forbid"), Chunk(POS, "permit")],
        threshold=0.1,
        containment_threshold=0.1,
    )
    assert len(result.kept) == 2, "a negation flip must never be deduped away"


def test_differing_quantities_never_collapse():
    a = Chunk("Retry the failed upload at most 3 times before alerting on-call.")
    b = Chunk("Retry the failed upload at most 9 times before alerting on-call.")
    result = dedupe_chunks([a, b], threshold=0.1, containment_threshold=0.1)
    assert len(result.kept) == 2


def test_guard_can_be_disabled_explicitly():
    result = dedupe_chunks(
        [Chunk(NEG, "forbid"), Chunk(POS, "permit")],
        threshold=0.1,
        containment_threshold=0.1,
        guard_anchors=False,
    )
    assert len(result.kept) == 1


def test_guard_does_not_block_identical_anchors():
    """Same anchors on both sides must still dedupe normally."""
    text = "Rotate the key within 30 days of issue."
    result = dedupe_chunks([Chunk(text, "a"), Chunk(text, "b")])
    assert len(result.kept) == 1


def test_transitive_chain_resolves_to_live_keeper():
    """A dropped chunk must never be recorded as another's representative."""
    variants = [
        Chunk(BASE, "v0"),
        Chunk(NEAR, "v1"),
        Chunk(BASE.replace("administrator", "administrator user"), "v2"),
    ]
    result = dedupe_chunks(variants)
    kept_idx = {g.kept_index for g in result.groups}
    dropped_idx = {i for g in result.groups for i in g.duplicate_indices}
    assert not (kept_idx & dropped_idx)


def test_threshold_controls_strictness():
    loose = dedupe_chunks([Chunk(BASE), Chunk(NEAR)], threshold=0.99,
                          containment_threshold=0.99)
    assert len(loose.kept) == 2  # too strict to match
    strict = dedupe_chunks([Chunk(BASE), Chunk(NEAR)], threshold=0.5,
                           containment_threshold=0.5)
    assert len(strict.kept) == 1


@pytest.mark.parametrize("chunks", [[], [Chunk("only one")]])
def test_degenerate_inputs(chunks):
    result = dedupe_chunks(chunks)
    assert len(result.kept) == len(chunks)
    assert result.dropped == []
    assert "no near-duplicates" in result.describe() or not chunks


def test_empty_text_chunks_do_not_match_each_other():
    """Empty shingle sets must not be treated as identical content."""
    result = dedupe_chunks([Chunk("!!!", "a"), Chunk("???", "b")])
    assert len(result.kept) == 2
