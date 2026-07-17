"""Response caching with savings accounting.

The cheapest token is the one you never send. This cache keys on a
*normalised* form of the prompt (case, whitespace, and trailing punctuation
folded away) so trivially rephrased repeats still hit. It tracks exactly how
many tokens and dollars each hit avoided, so the saving is measurable rather
than anecdotal.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

from tokenopt.pricing import estimate_cost
from tokenopt.tokenizer import count_tokens


def normalize_prompt(prompt: str) -> str:
    text = prompt.strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = text.rstrip(".!?")
    return text


def _key(prompt: str) -> str:
    return hashlib.sha256(normalize_prompt(prompt).encode()).hexdigest()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    tokens_saved: int = 0
    cost_saved_usd: float = 0.0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


@dataclass
class _Entry:
    response: str
    prompt_tokens: int
    response_tokens: int
    created_at: float = field(default_factory=time.time)


class ResponseCache:
    """In-memory response cache with optional JSON-file persistence.

    Parameters
    ----------
    model:
        Model name used to convert saved tokens into saved dollars.
    ttl_seconds:
        Entries older than this are treated as misses. ``None`` = no expiry.
    path:
        If given, the cache loads from and persists to this JSON file.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-5",
        ttl_seconds: Optional[float] = None,
        path: Optional[Path] = None,
    ) -> None:
        self.model = model
        self.ttl_seconds = ttl_seconds
        self.path = Path(path) if path else None
        self.stats = CacheStats()
        self._entries: Dict[str, _Entry] = {}
        if self.path and self.path.exists():
            self._load()

    def get(self, prompt: str) -> Optional[str]:
        """Return the cached response for *prompt*, or ``None`` on a miss."""
        entry = self._entries.get(_key(prompt))
        if entry is not None and self._expired(entry):
            entry = None
        if entry is None:
            self.stats.misses += 1
            return None
        self.stats.hits += 1
        saved = entry.prompt_tokens + entry.response_tokens
        self.stats.tokens_saved += saved
        self.stats.cost_saved_usd += estimate_cost(
            entry.prompt_tokens, entry.response_tokens, model=self.model
        )
        return entry.response

    def put(self, prompt: str, response: str) -> None:
        self._entries[_key(prompt)] = _Entry(
            response=response,
            prompt_tokens=count_tokens(prompt),
            response_tokens=count_tokens(response),
        )
        if self.path:
            self._save()

    def _expired(self, entry: _Entry) -> bool:
        return (
            self.ttl_seconds is not None
            and time.time() - entry.created_at > self.ttl_seconds
        )

    def __len__(self) -> int:
        return len(self._entries)

    # -- persistence -------------------------------------------------------

    def _save(self) -> None:
        data = {
            k: {
                "response": e.response,
                "prompt_tokens": e.prompt_tokens,
                "response_tokens": e.response_tokens,
                "created_at": e.created_at,
            }
            for k, e in self._entries.items()
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data))

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text())
        except (json.JSONDecodeError, OSError):
            return
        for k, v in data.items():
            self._entries[k] = _Entry(
                response=v["response"],
                prompt_tokens=v["prompt_tokens"],
                response_tokens=v["response_tokens"],
                created_at=v.get("created_at", time.time()),
            )
