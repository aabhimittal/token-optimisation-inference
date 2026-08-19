"""Multi-turn history compaction, including tool-call pairing integrity."""

import pytest

from tokenopt.conversation import (
    Message,
    compact_history,
    validate_pairing,
)


def convo():
    return [
        Message("system", "You are terse and helpful."),
        Message("user", "What is the weather in Paris today please?"),
        Message("assistant", "Let me look that up for you.", tool_calls=["c1"]),
        Message("tool", "Paris: sunny, 22C, wind 8kph", tool_call_id="c1"),
        Message("assistant", "It is sunny and 22C in Paris."),
        Message("user", "And what about Rome tomorrow?"),
    ]


def test_no_compaction_needed_under_budget():
    msgs = convo()
    result = compact_history(msgs, budget=10_000)
    assert len(result.messages) == len(msgs)
    assert result.dropped == []
    assert not result.summary_needed


def test_system_message_always_survives():
    result = compact_history(convo(), budget=30, keep_recent=1)
    assert any(m.is_system for m in result.messages)


def test_recent_messages_kept_verbatim():
    msgs = convo()
    result = compact_history(msgs, budget=40, keep_recent=2)
    assert result.messages[-1].content == msgs[-1].content


def test_tool_pairing_never_broken_by_eviction():
    """The core invariant: an orphaned tool result is a provider 400.

    Swept across every budget, because the bug only appears at the specific
    sizes where eviction lands mid-group.
    """
    checked = 0
    for budget in range(15, 80):
        try:
            result = compact_history(convo(), budget=budget, keep_recent=1)
        except ValueError:
            continue  # budget below the protected floor; raising is correct
        checked += 1
        assert validate_pairing(result.messages) == [], (
            f"pairing broken at budget={budget}"
        )
    assert checked > 20, "sweep did not exercise enough satisfiable budgets"


def test_tool_group_evicted_atomically():
    msgs = convo()
    result = compact_history(msgs, budget=32, keep_recent=1)
    kept_ids = {m.tool_call_id for m in result.messages if m.tool_call_id}
    issued = {c for m in result.messages for c in m.tool_calls}
    assert kept_ids == issued


def test_tool_result_pulled_in_when_its_caller_is_recent():
    """keep_recent must not slice a group in half."""
    msgs = convo()
    # keep_recent=3 lands mid-group; the assistant that issued c1 must come too.
    result = compact_history(msgs, budget=200, keep_recent=3)
    assert validate_pairing(result.messages) == []


def test_pinned_message_survives():
    msgs = convo()
    msgs[1].pinned = True
    result = compact_history(msgs, budget=45, keep_recent=1)
    assert any(m.content == msgs[1].content for m in result.messages)


def test_oversized_protected_set_raises_rather_than_overflowing():
    msgs = [Message("system", "word " * 500), Message("user", "hi")]
    with pytest.raises(ValueError, match="Protected messages"):
        compact_history(msgs, budget=50)


def test_budget_is_respected_when_satisfiable():
    msgs = convo()
    result = compact_history(msgs, budget=45, keep_recent=1)
    assert result.final_tokens <= 45


def test_middle_messages_are_compressed():
    msgs = [
        Message("system", "sys"),
        Message("user", "Could you please kindly tell me in order to help?"),
        Message("assistant", "Sure."),
        Message("user", "Now what?"),
    ]
    result = compact_history(msgs, budget=10_000, keep_recent=2)
    assert result.compressed_count >= 1
    assert result.final_tokens < result.original_tokens


def test_compression_can_be_disabled():
    msgs = [
        Message("system", "sys"),
        Message("user", "Could you please kindly tell me in order to help?"),
        Message("user", "Now what?"),
    ]
    result = compact_history(
        msgs, budget=10_000, keep_recent=1, compress_middle=False
    )
    assert result.compressed_count == 0


def test_dropped_transcript_is_summarisable():
    result = compact_history(convo(), budget=40, keep_recent=1)
    if result.dropped:
        transcript = result.dropped_transcript()
        assert ":" in transcript
        assert result.summary_needed


def test_empty_history():
    result = compact_history([], budget=100)
    assert result.messages == []
    assert result.final_tokens == 0


def test_keep_recent_zero_is_allowed():
    result = compact_history(convo(), budget=40, keep_recent=0)
    assert any(m.is_system for m in result.messages)


def test_keep_recent_larger_than_history():
    msgs = convo()
    result = compact_history(msgs, budget=10_000, keep_recent=99)
    assert len(result.messages) == len(msgs)


def test_describe_mentions_budget():
    result = compact_history(convo(), budget=10_000)
    assert "budget" in result.describe()


# -- pairing validator ------------------------------------------------------


def test_validate_detects_orphaned_result():
    problems = validate_pairing([Message("tool", "x", tool_call_id="ghost")])
    assert any("orphaned" in p for p in problems)


def test_validate_detects_unanswered_call():
    problems = validate_pairing(
        [Message("assistant", "calling", tool_calls=["c9"])]
    )
    assert any("unanswered" in p for p in problems)


def test_validate_accepts_well_formed_history():
    assert validate_pairing(convo()) == []


def test_parallel_tool_calls_are_one_group():
    msgs = [
        Message("system", "sys"),
        Message("assistant", "working", tool_calls=["a", "b"]),
        Message("tool", "result a", tool_call_id="a"),
        Message("tool", "result b", tool_call_id="b"),
        Message("user", "thanks, and now something else entirely please"),
    ]
    assert validate_pairing(msgs) == []
    result = compact_history(msgs, budget=30, keep_recent=1)
    assert validate_pairing(result.messages) == []
