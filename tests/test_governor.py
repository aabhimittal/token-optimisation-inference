"""Spend governance: limits, reservations, windows, and concurrency."""

import threading

import pytest

from tokenopt.governor import (
    BudgetExceeded,
    SpendGovernor,
    TenantGovernor,
)


class FakeClock:
    """Deterministic clock -- sliding windows are tested by advancing time,
    never by sleeping."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_rejects_invalid_construction():
    with pytest.raises(ValueError):
        SpendGovernor(0)
    with pytest.raises(ValueError):
        SpendGovernor(1.0, soft_limit_ratio=0)


def test_record_and_remaining():
    gov = SpendGovernor(1.0)
    gov.record(0.25)
    assert gov.spent() == pytest.approx(0.25)
    assert gov.remaining() == pytest.approx(0.75)


def test_reserve_holds_budget_before_settling():
    gov = SpendGovernor(1.0)
    res = gov.reserve(0.4)
    assert gov.remaining() == pytest.approx(0.6)
    assert gov.spent() == 0.0  # not yet spent, but not available either
    res.settle(0.1)
    assert gov.spent() == pytest.approx(0.1)
    assert gov.remaining() == pytest.approx(0.9)


def test_settle_above_estimate_is_charged():
    gov = SpendGovernor(1.0)
    res = gov.reserve(0.1)
    res.settle(0.5)  # output was longer than predicted
    assert gov.spent() == pytest.approx(0.5)


def test_cancel_releases_the_hold():
    gov = SpendGovernor(1.0)
    res = gov.reserve(0.9)
    res.cancel()
    assert gov.remaining() == pytest.approx(1.0)
    assert gov.spent() == 0.0


def test_context_manager_releases_on_exception():
    gov = SpendGovernor(1.0)
    with pytest.raises(RuntimeError):
        with gov.reserve(0.9):
            raise RuntimeError("provider call failed")
    assert gov.remaining() == pytest.approx(1.0)


def test_context_manager_keeps_settled_cost():
    gov = SpendGovernor(1.0)
    with gov.reserve(0.5) as res:
        res.settle(0.3)
    assert gov.spent() == pytest.approx(0.3)


def test_double_settle_is_an_error():
    gov = SpendGovernor(1.0)
    res = gov.reserve(0.1)
    res.settle(0.1)
    with pytest.raises(RuntimeError):
        res.settle(0.1)


def test_cancel_after_settle_is_a_noop():
    gov = SpendGovernor(1.0)
    res = gov.reserve(0.1)
    res.settle(0.1)
    res.cancel()
    assert gov.spent() == pytest.approx(0.1)


def test_over_budget_reservation_raises():
    gov = SpendGovernor(1.0)
    gov.record(0.9)
    with pytest.raises(BudgetExceeded) as exc:
        gov.reserve(0.5)
    assert exc.value.limit == 1.0
    assert "budget remains" in str(exc.value)


def test_outstanding_reservations_block_further_spend():
    """The bug this prevents: two callers both seeing the same headroom."""
    gov = SpendGovernor(1.0)
    gov.reserve(0.8)
    with pytest.raises(BudgetExceeded):
        gov.reserve(0.5)


def test_negative_amounts_rejected():
    gov = SpendGovernor(1.0)
    with pytest.raises(ValueError):
        gov.reserve(-1)
    with pytest.raises(ValueError):
        gov.record(-1)


def test_zero_cost_reservation_allowed():
    gov = SpendGovernor(1.0)
    gov.reserve(0.0).settle(0.0)
    assert gov.spent() == 0.0


def test_exact_limit_is_allowed():
    gov = SpendGovernor(1.0)
    gov.reserve(1.0).settle(1.0)
    assert gov.remaining() == 0.0
    with pytest.raises(BudgetExceeded):
        gov.reserve(0.000001)


def test_soft_limit_warning():
    gov = SpendGovernor(1.0, soft_limit_ratio=0.8)
    gov.record(0.5)
    assert not gov.warning
    gov.record(0.35)
    assert gov.warning


def test_sliding_window_expires_old_spend():
    clock = FakeClock()
    gov = SpendGovernor(1.0, window_seconds=60, clock=clock)
    gov.record(0.9)
    assert gov.remaining() == pytest.approx(0.1)
    clock.advance(61)
    assert gov.spent() == 0.0
    assert gov.remaining() == pytest.approx(1.0)


def test_sliding_window_boundary_is_exclusive():
    clock = FakeClock()
    gov = SpendGovernor(1.0, window_seconds=60, clock=clock)
    gov.record(0.5)
    clock.advance(60)  # exactly at the edge
    assert gov.spent() == 0.0


def test_cumulative_limit_never_expires():
    clock = FakeClock()
    gov = SpendGovernor(1.0, window_seconds=None, clock=clock)
    gov.record(0.9)
    clock.advance(10_000)
    assert gov.spent() == pytest.approx(0.9)


def test_stats_and_reset():
    gov = SpendGovernor(2.0)
    gov.record(0.5)
    stats = gov.stats()
    assert stats["spent_usd"] == pytest.approx(0.5)
    assert stats["utilisation"] == pytest.approx(0.25)
    assert stats["total_calls"] == 0
    gov.reset()
    assert gov.spent() == 0.0


def test_rejected_calls_are_counted():
    gov = SpendGovernor(1.0)
    gov.record(1.0)
    for _ in range(3):
        with pytest.raises(BudgetExceeded):
            gov.reserve(0.1)
    assert gov.stats()["rejected_calls"] == 3


# -- concurrency ------------------------------------------------------------


def test_concurrent_reservations_never_exceed_the_limit():
    """Without locking, threads race the check-then-reserve and overshoot."""
    gov = SpendGovernor(10.0)
    granted = []
    errors = []
    barrier = threading.Barrier(20)

    def worker():
        barrier.wait()  # maximise contention
        try:
            res = gov.reserve(1.0)
            granted.append(res)
        except BudgetExceeded:
            errors.append(1)

    threads = [threading.Thread(target=worker) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(granted) == 10, "governor granted more than the budget allows"
    assert len(errors) == 10
    assert gov.remaining() == 0.0


def test_concurrent_settles_do_not_lose_spend():
    gov = SpendGovernor(1000.0)
    reservations = [gov.reserve(1.0) for _ in range(50)]
    barrier = threading.Barrier(50)

    def worker(res):
        barrier.wait()
        res.settle(0.5)

    threads = [threading.Thread(target=worker, args=(r,)) for r in reservations]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert gov.spent() == pytest.approx(25.0)
    assert gov.committed() == pytest.approx(25.0)


# -- multi-tenant -----------------------------------------------------------


def test_tenant_limit_isolates_noisy_neighbour():
    gov = TenantGovernor(global_limit_usd=10.0, per_tenant_limit_usd=1.0)
    gov.reserve("noisy", 1.0).settle(1.0)
    with pytest.raises(BudgetExceeded):
        gov.reserve("noisy", 0.5)
    # A quiet tenant is unaffected.
    gov.reserve("quiet", 0.5).settle(0.5)
    assert gov.tenants()["quiet"] == pytest.approx(0.5)


def test_global_limit_bounds_all_tenants_together():
    gov = TenantGovernor(global_limit_usd=2.0, per_tenant_limit_usd=1.0)
    gov.reserve("a", 1.0).settle(1.0)
    gov.reserve("b", 1.0).settle(1.0)
    with pytest.raises(BudgetExceeded):
        gov.reserve("c", 0.5)


def test_tenant_rejection_releases_the_global_hold():
    """A leak here would let rejected calls silently drain the global budget."""
    gov = TenantGovernor(global_limit_usd=10.0, per_tenant_limit_usd=1.0)
    with pytest.raises(BudgetExceeded):
        gov.reserve("greedy", 5.0)
    assert gov.global_governor.remaining() == pytest.approx(10.0)


def test_paired_reservation_settles_both_ledgers():
    gov = TenantGovernor(global_limit_usd=10.0, per_tenant_limit_usd=5.0)
    gov.reserve("t", 2.0).settle(1.5)
    assert gov.global_governor.spent() == pytest.approx(1.5)
    assert gov.for_tenant("t").spent() == pytest.approx(1.5)


def test_paired_reservation_cancel_releases_both():
    gov = TenantGovernor(global_limit_usd=10.0, per_tenant_limit_usd=5.0)
    gov.reserve("t", 2.0).cancel()
    assert gov.global_governor.remaining() == pytest.approx(10.0)
    assert gov.for_tenant("t").remaining() == pytest.approx(5.0)


def test_tenant_governors_are_created_once():
    gov = TenantGovernor(global_limit_usd=10.0, per_tenant_limit_usd=5.0)
    assert gov.for_tenant("x") is gov.for_tenant("x")
