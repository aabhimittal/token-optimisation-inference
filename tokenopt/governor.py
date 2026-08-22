"""Spend governance.

An agent loop that retries on failure can spend a month's budget in an
afternoon, and the failure mode is silent: nothing errors, the bill just
arrives. This module is the circuit breaker.

Two details make it usable in real services rather than only in demos:

- **Reserve then settle.** You cannot know output cost before the call
  returns, so :meth:`SpendGovernor.reserve` holds an *estimate* against the
  budget, and settling with the actual cost refunds or charges the
  difference. Without this, concurrent callers all see the same stale
  "remaining" figure and collectively blow through the cap.
- **Injectable clock.** Sliding windows are tested by advancing a fake clock,
  not by sleeping. Tests stay deterministic and instant.

All state is guarded by a re-entrant lock, so a governor may be shared across
worker threads.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Optional, Tuple


class BudgetExceeded(RuntimeError):
    """Raised when a call would push spend past the hard limit."""

    def __init__(self, requested: float, remaining: float, limit: float) -> None:
        super().__init__(
            f"Call would cost ${requested:.6f} but only ${remaining:.6f} of "
            f"the ${limit:.2f} budget remains."
        )
        self.requested = requested
        self.remaining = remaining
        self.limit = limit


@dataclass
class Reservation:
    """A held claim on the budget, settled with the actual cost."""

    governor: "SpendGovernor"
    estimated: float
    _settled: bool = False

    def settle(self, actual_cost: float) -> None:
        """Replace the estimate with the real cost."""
        if self._settled:
            raise RuntimeError("Reservation already settled.")
        self._settled = True
        self.governor._settle(self.estimated, actual_cost)

    def cancel(self) -> None:
        """Release the reservation without spending (e.g. the call failed)."""
        if self._settled:
            return
        self._settled = True
        self.governor._settle(self.estimated, 0.0)

    def __enter__(self) -> "Reservation":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # An unsettled reservation on the way out means the call never
        # completed; release it rather than leaking budget forever.
        if not self._settled:
            self.cancel()


class SpendGovernor:
    """Thread-safe spend limiter with an optional sliding window.

    Parameters
    ----------
    hard_limit_usd:
        Spending beyond this raises :class:`BudgetExceeded`.
    window_seconds:
        When set, spend older than this drops out of the total, giving a
        rolling limit ("$50/hour"). When ``None``, the limit is cumulative.
    soft_limit_ratio:
        Fraction of the limit at which :attr:`warning` starts reporting.
    clock:
        Time source, injectable for testing.
    """

    def __init__(
        self,
        hard_limit_usd: float,
        window_seconds: Optional[float] = None,
        soft_limit_ratio: float = 0.8,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if hard_limit_usd <= 0:
            raise ValueError("hard_limit_usd must be positive.")
        if not 0 < soft_limit_ratio <= 1:
            raise ValueError("soft_limit_ratio must be in (0, 1].")
        self.hard_limit_usd = hard_limit_usd
        self.window_seconds = window_seconds
        self.soft_limit_ratio = soft_limit_ratio
        self._clock = clock
        self._lock = threading.RLock()
        self._events: Deque[Tuple[float, float]] = deque()
        self._reserved = 0.0
        self._total_calls = 0
        self._rejected_calls = 0

    # -- internals ---------------------------------------------------------

    def _expire(self) -> None:
        if self.window_seconds is None:
            return
        cutoff = self._clock() - self.window_seconds
        while self._events and self._events[0][0] <= cutoff:
            self._events.popleft()

    def _spent_locked(self) -> float:
        self._expire()
        return sum(cost for _, cost in self._events)

    def _settle(self, estimated: float, actual: float) -> None:
        with self._lock:
            self._reserved -= estimated
            if self._reserved < 0:
                self._reserved = 0.0
            if actual:
                self._events.append((self._clock(), actual))

    # -- public API --------------------------------------------------------

    def spent(self) -> float:
        """Spend recorded so far (within the window, if one is set)."""
        with self._lock:
            return self._spent_locked()

    def committed(self) -> float:
        """Spend plus outstanding reservations."""
        with self._lock:
            return self._spent_locked() + self._reserved

    def remaining(self) -> float:
        with self._lock:
            return max(0.0, self.hard_limit_usd - self._spent_locked() - self._reserved)

    @property
    def warning(self) -> bool:
        """True once committed spend crosses the soft limit."""
        return self.committed() >= self.hard_limit_usd * self.soft_limit_ratio

    def can_afford(self, estimated_cost: float) -> bool:
        return estimated_cost <= self.remaining()

    def reserve(self, estimated_cost: float) -> Reservation:
        """Hold *estimated_cost* against the budget.

        Raises :class:`BudgetExceeded` if it does not fit. Use as a context
        manager so a failed call always releases its hold.
        """
        if estimated_cost < 0:
            raise ValueError("estimated_cost must not be negative.")
        with self._lock:
            self._total_calls += 1
            remaining = max(
                0.0, self.hard_limit_usd - self._spent_locked() - self._reserved
            )
            if estimated_cost > remaining:
                self._rejected_calls += 1
                raise BudgetExceeded(
                    estimated_cost, remaining, self.hard_limit_usd
                )
            self._reserved += estimated_cost
            return Reservation(governor=self, estimated=estimated_cost)

    def record(self, actual_cost: float) -> None:
        """Record a completed call directly, bypassing reservation.

        Only safe for sequential callers; concurrent ones should reserve.
        """
        if actual_cost < 0:
            raise ValueError("actual_cost must not be negative.")
        with self._lock:
            self._events.append((self._clock(), actual_cost))

    def stats(self) -> Dict[str, float]:
        with self._lock:
            spent = self._spent_locked()
            return {
                "spent_usd": spent,
                "reserved_usd": self._reserved,
                "remaining_usd": max(
                    0.0, self.hard_limit_usd - spent - self._reserved
                ),
                "limit_usd": self.hard_limit_usd,
                "utilisation": spent / self.hard_limit_usd,
                "total_calls": float(self._total_calls),
                "rejected_calls": float(self._rejected_calls),
            }

    def reset(self) -> None:
        with self._lock:
            self._events.clear()
            self._reserved = 0.0


class TenantGovernor:
    """Per-tenant spend limits sharing one global ceiling.

    A multi-tenant service needs both: one noisy customer must not exhaust the
    global budget, and the global budget must still bound total exposure. A
    call has to fit *both* limits, and the global reservation is released if
    the tenant limit rejects it.
    """

    def __init__(
        self,
        global_limit_usd: float,
        per_tenant_limit_usd: float,
        window_seconds: Optional[float] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.per_tenant_limit_usd = per_tenant_limit_usd
        self.window_seconds = window_seconds
        self._clock = clock
        self._lock = threading.RLock()
        self.global_governor = SpendGovernor(
            global_limit_usd, window_seconds=window_seconds, clock=clock
        )
        self._tenants: Dict[str, SpendGovernor] = {}

    def for_tenant(self, tenant: str) -> SpendGovernor:
        with self._lock:
            if tenant not in self._tenants:
                self._tenants[tenant] = SpendGovernor(
                    self.per_tenant_limit_usd,
                    window_seconds=self.window_seconds,
                    clock=self._clock,
                )
            return self._tenants[tenant]

    def reserve(self, tenant: str, estimated_cost: float) -> Reservation:
        """Reserve against the tenant and global budgets atomically."""
        tenant_gov = self.for_tenant(tenant)
        global_res = self.global_governor.reserve(estimated_cost)
        try:
            tenant_res = tenant_gov.reserve(estimated_cost)
        except BudgetExceeded:
            global_res.cancel()
            raise
        return _PairedReservation(global_res, tenant_res, estimated_cost)

    def tenants(self) -> Dict[str, float]:
        with self._lock:
            return {name: gov.spent() for name, gov in self._tenants.items()}


class _PairedReservation(Reservation):
    """A reservation held simultaneously against two governors."""

    def __init__(
        self, first: Reservation, second: Reservation, estimated: float
    ) -> None:
        self._first = first
        self._second = second
        self.estimated = estimated
        self._settled = False

    def settle(self, actual_cost: float) -> None:
        if self._settled:
            raise RuntimeError("Reservation already settled.")
        self._settled = True
        self._first.settle(actual_cost)
        self._second.settle(actual_cost)

    def cancel(self) -> None:
        if self._settled:
            return
        self._settled = True
        self._first.cancel()
        self._second.cancel()
