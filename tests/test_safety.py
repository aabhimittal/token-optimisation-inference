"""Semantic-anchor safety verification."""

import pytest

from tokenopt.compress import CompressionLevel
from tokenopt.safety import (
    extract_anchors,
    safe_compress,
    verify,
)


def kinds(text):
    return {a.kind for a in extract_anchors(text)}


def values(text):
    return {a.value for a in extract_anchors(text)}


def test_extracts_money_percent_and_dates():
    text = "Refund $40.50 within 30 days if usage is under 15% as of 2026-01-02."
    assert "currency" in kinds(text)
    assert "percent" in kinds(text)
    assert "date" in kinds(text)
    assert "$40.50" in values(text)


def test_urls_not_shredded_into_numbers():
    text = "See https://example.com/v2/docs?id=42 for details."
    anchors = extract_anchors(text)
    urls = [a for a in anchors if a.kind == "url"]
    assert len(urls) == 1
    # The 42 and the 2 inside the URL must not also surface as bare numbers.
    assert not any(a.kind == "number" and a.value == "42" for a in anchors)


def test_uuid_not_split_into_hex_fragments():
    text = "Trace 123e4567-e89b-12d3-a456-426614174000 failed."
    anchors = extract_anchors(text)
    assert any(a.kind == "uuid" for a in anchors)
    assert sum(1 for a in anchors if a.kind == "hex") == 0


def test_identity_is_always_safe():
    text = "Charge $5, do not refund, see /etc/hosts at 10.0.0.1"
    assert verify(text, text).safe


def test_lost_negation_is_unsafe():
    report = verify("Do not delete the archive", "delete the archive")
    assert not report.safe
    assert any(a.kind == "negation" for a in report.lost)
    assert "UNSAFE" in report.describe()


def test_lost_number_is_unsafe():
    report = verify("Retry at most 3 times", "Retry at most times")
    assert not report.safe
    assert report.retention < 1.0


def test_repeated_anchor_is_preserved_by_value_by_default():
    """Default rule: the value still appears, so nothing vanished."""
    report = verify("Pay $10 then pay $10 again", "Pay $10 again")
    assert report.safe


def test_strict_counts_treats_dropped_repeat_as_loss():
    report = verify(
        "Pay $10 then pay $10 again", "Pay $10 again", strict_counts=True
    )
    assert not report.safe
    assert len(report.lost) == 1


def test_duplicate_instruction_removal_is_safe():
    """Regression: multiset checking here disabled compression entirely."""
    original = "Do not exceed 15% CPU.\nDo not exceed 15% CPU.\nOther text."
    compressed = "Do not exceed 15% CPU.\nOther text."
    assert verify(original, compressed).safe


def test_safe_compress_compresses_prompts_with_repeated_lines():
    original = "Do not exceed 15% CPU.\nDo not exceed 15% CPU.\nOther text."
    result = safe_compress(original, CompressionLevel.LIGHT)
    assert not result.downgraded
    assert result.compressed != original
    assert "15%" in result.compressed


def test_reordering_is_not_a_violation():
    original = "Send $5 to alice@example.com"
    reordered = "To alice@example.com send $5"
    assert verify(original, reordered).safe


def test_retention_is_one_when_no_anchors():
    report = verify("hello there", "hello")
    assert report.retention == 1.0
    assert report.safe


def test_safe_compress_keeps_aggressive_when_harmless():
    text = "Could you please kindly summarize this in order to help me?"
    result = safe_compress(text, CompressionLevel.AGGRESSIVE)
    assert result.report.safe
    assert not result.downgraded
    assert result.tokens_saved > 0


def test_safe_compress_never_returns_unsafe_output():
    # Whatever the pipeline does, the contract is that anchors survive.
    text = (
        "Do not exceed 15% CPU. Contact ops@example.com before 2026-01-02. "
        "Please note that the limit is $40.50 and must not be raised.\n"
        "```python\nx = 1  # keep\n```"
    )
    result = safe_compress(text, CompressionLevel.AGGRESSIVE)
    assert result.report.safe
    assert verify(text, result.compressed).safe


def test_safe_compress_reports_requested_level():
    result = safe_compress("plain text here", CompressionLevel.MEDIUM)
    assert result.level_requested == CompressionLevel.MEDIUM
    assert result.level_used <= CompressionLevel.MEDIUM


def test_safe_compress_light_request_stays_light():
    text = "Could you please summarize this."
    result = safe_compress(text, CompressionLevel.LIGHT)
    assert result.level_used == CompressionLevel.LIGHT
    # LIGHT must not remove filler.
    assert "Could you please" in result.compressed


def test_safe_compress_falls_back_to_original_when_all_levels_unsafe(monkeypatch):
    """If even LIGHT would destroy an anchor, return the input untouched."""
    import tokenopt.safety as safety_mod

    def destructive(text, level):
        from tokenopt.compress import CompressionResult

        return CompressionResult(
            original=text,
            compressed="",  # destroys everything
            original_tokens=10,
            compressed_tokens=0,
            applied=["destroy"],
        )

    monkeypatch.setattr(safety_mod, "compress", destructive)
    result = safe_compress("Do not refund $5", CompressionLevel.AGGRESSIVE)
    assert result.compressed == "Do not refund $5"
    assert result.downgraded
    assert result.report.safe


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "a",
        "\n\n\n",
        "😀",
        "日本語のテキスト",
    ],
)
def test_verify_handles_degenerate_inputs(text):
    assert verify(text, text).safe
