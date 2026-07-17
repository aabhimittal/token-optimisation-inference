import pytest

from tokenopt.budget import Chunk, pack_context, score_chunks, split_text


CHUNKS = [
    Chunk("The API key is rotated every 90 days via the security console.",
          source="security.md"),
    Chunk("Our office has a ping-pong table and free snacks on Fridays.",
          source="culture.md"),
    Chunk("To rotate an API key, open Settings > Keys and click Rotate.",
          source="howto.md"),
    Chunk("Quarterly revenue grew 12% year over year.", source="finance.md"),
]


def test_relevant_chunks_score_higher():
    scores = score_chunks(CHUNKS, "how do I rotate my API key?")
    assert scores[2] > scores[1]
    assert scores[0] > scores[3]


def test_pack_respects_budget():
    budget = 25
    result = pack_context(CHUNKS, "rotate API key", budget=budget)
    assert result.used_tokens <= budget
    assert result.tokens_saved == sum(c.tokens for c in result.excluded)


def test_pack_prefers_relevant():
    result = pack_context(CHUNKS, "how do I rotate my API key?", budget=40)
    sources = {c.source for c in result.included}
    assert "howto.md" in sources
    assert "culture.md" not in sources or len(result.included) == len(CHUNKS)


def test_pinned_always_included():
    chunks = [Chunk("SYSTEM: always answer in French.", pinned=True)] + CHUNKS
    result = pack_context(chunks, "rotate API key", budget=40)
    assert any(c.pinned for c in result.included)


def test_pinned_over_budget_raises():
    big = Chunk("word " * 500, pinned=True)
    with pytest.raises(ValueError):
        pack_context([big], "anything", budget=10)


def test_preserve_order():
    result = pack_context(CHUNKS, "API key", budget=10_000)
    texts = [c.text for c in result.included]
    original = [c.text for c in CHUNKS]
    assert texts == [t for t in original if t in texts]


def test_min_score_drops_irrelevant_even_with_room():
    result = pack_context(CHUNKS, "rotate API key", budget=10_000,
                          min_score=0.01)
    sources = {c.source for c in result.included}
    assert "culture.md" not in sources


def test_split_text_respects_chunk_size():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(10))
    chunks = split_text(text, max_chunk_tokens=100)
    assert len(chunks) > 1
    assert all(c.tokens <= 130 for c in chunks)  # small tolerance


def test_split_text_splits_giant_paragraph():
    text = ("This is a sentence. " * 100).strip()
    chunks = split_text(text, max_chunk_tokens=50)
    assert len(chunks) > 1
