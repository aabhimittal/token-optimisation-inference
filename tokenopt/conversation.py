"""Multi-turn conversation compaction.

Chat and agent loops re-send the entire history on every turn, so a
conversation's cost grows quadratically with its length: turn 50 pays for
turns 1-49 all over again. Trimming that history is the single biggest lever
in any long-running agent.

Trimming it *correctly* is where implementations break. Two invariants are
easy to violate and both produce hard failures rather than merely worse
answers:

1. **Tool-call pairing.** An assistant message that issues a tool call and the
   tool result that answers it are one atomic unit. Evicting the assistant
   message while keeping the orphaned result -- or vice versa -- is rejected
   by every major provider with a 400, not silently tolerated.
2. **System messages are not history.** They are configuration, and dropping
   one to save 200 tokens changes the model's behaviour for every later turn.

This module evicts whole tool-call groups, never splits one, always keeps
system messages, and reports exactly what it removed so the caller can
summarise the evicted span if continuity matters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

from tokenopt.compress import CompressionLevel, compress
from tokenopt.tokenizer import count_tokens


@dataclass
class Message:
    """One conversation message.

    ``tool_calls`` holds the ids of tool calls an assistant message issues;
    ``tool_call_id`` is the id a tool/result message answers. Populating these
    is what lets compaction preserve pairing.
    """

    role: str
    content: str
    tool_calls: List[str] = field(default_factory=list)
    tool_call_id: Optional[str] = None
    pinned: bool = False
    tokens: int = field(init=False)

    def __post_init__(self) -> None:
        self.tokens = count_tokens(self.content)
        # Per-message envelope overhead (role tags, delimiters). Small, but it
        # compounds: at 200 messages this is thousands of tokens.
        self.tokens += 4

    @property
    def is_system(self) -> bool:
        return self.role == "system"


@dataclass
class CompactionResult:
    messages: List[Message]
    dropped: List[Message]
    compressed_count: int
    original_tokens: int
    final_tokens: int
    budget: int
    summary_needed: bool

    @property
    def tokens_saved(self) -> int:
        return self.original_tokens - self.final_tokens

    def dropped_transcript(self) -> str:
        """The evicted span, ready to hand to a summarisation call."""
        return "\n".join(f"{m.role}: {m.content}" for m in self.dropped)

    def describe(self) -> str:
        parts = [
            f"history: {self.original_tokens} -> {self.final_tokens} tokens "
            f"(budget {self.budget})",
            f"kept {len(self.messages)} messages, dropped {len(self.dropped)}",
        ]
        if self.compressed_count:
            parts.append(f"compressed {self.compressed_count} mid-history messages")
        if self.summary_needed:
            parts.append(
                "summary recommended: evicted messages carry context the "
                "model can no longer see"
            )
        return "; ".join(parts)


def _group_key(messages: Sequence[Message]) -> Dict[int, int]:
    """Map each message index to an atomic-group id.

    An assistant message issuing tool calls and every message answering those
    calls share a group id, so eviction can only take them together.
    """
    call_owner: Dict[str, int] = {}
    for i, m in enumerate(messages):
        for call_id in m.tool_calls:
            call_owner[call_id] = i

    group_of: Dict[int, int] = {}
    for i, m in enumerate(messages):
        if m.tool_call_id is not None and m.tool_call_id in call_owner:
            group_of[i] = call_owner[m.tool_call_id]
        else:
            group_of[i] = i
    return group_of


def compact_history(
    messages: Sequence[Message],
    budget: int,
    keep_recent: int = 4,
    level: CompressionLevel = CompressionLevel.MEDIUM,
    compress_middle: bool = True,
) -> CompactionResult:
    """Fit a conversation into *budget* tokens without breaking it.

    Strategy, in order of preference:

    1. Keep all system messages and the last *keep_recent* messages verbatim.
    2. Compress the middle of the history in place.
    3. Evict the oldest remaining tool-call groups until it fits.

    Raises ``ValueError`` if the protected messages alone exceed the budget --
    that is a configuration error (an oversized system prompt or too large a
    ``keep_recent``), and silently violating the budget would be worse than
    failing loudly.
    """
    msgs = list(messages)
    original_tokens = sum(m.tokens for m in msgs)
    if not msgs:
        return CompactionResult([], [], 0, 0, 0, budget, False)

    group_of = _group_key(msgs)

    protected: Set[int] = {i for i, m in enumerate(msgs) if m.is_system or m.pinned}
    if keep_recent > 0:
        recent = set(range(max(0, len(msgs) - keep_recent), len(msgs)))
        # Pull in the whole group for any protected member, so a kept tool
        # result never outlives the assistant message that requested it.
        recent_groups = {group_of[i] for i in recent}
        recent |= {i for i in range(len(msgs)) if group_of[i] in recent_groups}
        protected |= recent

    protected_tokens = sum(msgs[i].tokens for i in protected)
    if protected_tokens > budget:
        raise ValueError(
            f"Protected messages (system + {keep_recent} recent) need "
            f"{protected_tokens} tokens but the budget is {budget}. Lower "
            f"keep_recent or raise the budget."
        )

    working = list(msgs)
    compressed_count = 0
    if compress_middle:
        for i, m in enumerate(working):
            if i in protected:
                continue
            result = compress(m.content, level=level)
            if result.compressed_tokens < result.original_tokens:
                working[i] = Message(
                    role=m.role,
                    content=result.compressed,
                    tool_calls=list(m.tool_calls),
                    tool_call_id=m.tool_call_id,
                    pinned=m.pinned,
                )
                compressed_count += 1

    total = sum(m.tokens for m in working)
    dropped_idx: Set[int] = set()

    # Evict oldest-first, whole groups at a time.
    for i in range(len(working)):
        if total <= budget:
            break
        if i in protected or i in dropped_idx:
            continue
        group = {j for j in range(len(working)) if group_of[j] == group_of[i]}
        if group & protected:
            continue
        for j in group:
            if j not in dropped_idx:
                dropped_idx.add(j)
                total -= working[j].tokens

    kept = [m for i, m in enumerate(working) if i not in dropped_idx]
    dropped = [m for i, m in enumerate(msgs) if i in dropped_idx]
    final_tokens = sum(m.tokens for m in kept)

    return CompactionResult(
        messages=kept,
        dropped=dropped,
        compressed_count=compressed_count,
        original_tokens=original_tokens,
        final_tokens=final_tokens,
        budget=budget,
        summary_needed=bool(dropped),
    )


def validate_pairing(messages: Sequence[Message]) -> List[str]:
    """Return a list of tool-call pairing violations in *messages*.

    Use this as a post-condition check in your own pipeline: an orphaned tool
    result or an unanswered tool call is a 400 from the provider, and it is
    far cheaper to catch it here than in production.
    """
    issued: Set[str] = set()
    answered: Set[str] = set()
    problems: List[str] = []

    for m in messages:
        issued.update(m.tool_calls)
        if m.tool_call_id is not None:
            answered.add(m.tool_call_id)

    for call_id in sorted(answered - issued):
        problems.append(
            f"orphaned tool result: no assistant message issues call {call_id!r}"
        )
    for call_id in sorted(issued - answered):
        problems.append(
            f"unanswered tool call: nothing responds to call {call_id!r}"
        )
    return problems
