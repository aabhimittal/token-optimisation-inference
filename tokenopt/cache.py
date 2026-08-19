"""Response caching with savings accounting.

The cheapest token is the one you never send. This cache keys on a
*normalised* form of the prompt (case, whitespace, and trailing punctuation
folded away) so trivially rephrased repeats still hit. It tracks exactly how
many tokens and dollars each hit avoided, so the saving is measurable rather
than anecdotal.

Two properties matter for long-running services and are easy to omit:

- **Bounded.** Entries are evicted LRU once ``max_entries`` is reached. An
  unbounded dict keyed on user input is a memory leak with extra steps.
- **Thread-safe.** All mutation is under a lock, so the cache can be shared
  by request handlers without racing on the statistics counters.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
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
    evictions: int = 0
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
    """Bounded, thread-safe response cache with optional JSON persistence.

    Parameters
    ----------
    model:
        Model name used to convert saved tokens into saved dollars.
    ttl_seconds:
        Entries older than this are treated as misses. ``None`` = no expiry.
    path:
        If given, the cache loads from and persists to this JSON file.
    max_entries:
        Maximum entries retained; least-recently-used entries are evicted
        beyond this.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-5",
        ttl_seconds: Optional[float] = None,
        path: Optional[Path] = None,
        max_entries: int = 10_000,
    ) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive.")
        self.model = model
        self.ttl_seconds = ttl_seconds
        self.path = Path(path) if path else None
        self.max_entries = max_entries
        self.stats = CacheStats()
        self._entries: "OrderedDict[str, _Entry]" = OrderedDict()
        self._lock = threading.RLock()
        if self.path and self.path.exists():
            self._load()

    def get(self, prompt: str) -> Optional[str]:
        """Return the cached response for *prompt*, or ``None`` on a miss."""
        key = _key(prompt)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and self._expired(entry):
                del self._entries[key]
                entry = None
            if entry is None:
                self.stats.misses += 1
                return None
            self._entries.move_to_end(key)
            self.stats.hits += 1
            self.stats.tokens_saved += entry.prompt_tokens + entry.response_tokens
            self.stats.cost_saved_usd += estimate_cost(
                entry.prompt_tokens, entry.response_tokens, model=self.model
            )
            return entry.response

    def put(self, prompt: str, response: str) -> None:
        key = _key(prompt)
        entry = _Entry(
            response=response,
            prompt_tokens=count_tokens(prompt),
            response_tokens=count_tokens(response),
        )
        with self._lock:
            self._entries[key] = entry
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self.stats.evictions += 1
            if self.path:
                self._save()

    def _expired(self, entry: _Entry) -> bool:
        return (
            self.ttl_seconds is not None
            and time.time() - entry.created_at > self.ttl_seconds
        )

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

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
        # Write-then-rename: a crash mid-write must not corrupt an existing
        # cache file, and a partial file would poison every later start-up.
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(self.path)

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text())
        except (json.JSONDecodeError, OSError, UnicodeDecodeError):
            return
        if not isinstance(data, dict):
            return
        for k, v in data.items():
            try:
                self._entries[k] = _Entry(
                    response=v["response"],
                    prompt_tokens=int(v["prompt_tokens"]),
                    response_tokens=int(v["response_tokens"]),
                    created_at=float(v.get("created_at", time.time())),
                )
            except (KeyError, TypeError, ValueError):
                continue  # skip malformed rows rather than failing to start
