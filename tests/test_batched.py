"""Policy 2, including the subtle failure that made lambda inert."""

from __future__ import annotations

import pytest

from fleetsim.experiment import Scenario
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.greedy import GreedyNearest

FLEET = 3000  # contested in both tiers: greedy leaves ~10-21% unserved


def test_batching_dominates_greedy_on_every_kpi(peak, sim):
    """Wait, deadhead and unserved all improve at once. If this fails, the
    headline claim is gone."""
    g, _ = sim(peak, GreedyNearest(), FLEET)
    b, _ = sim(peak, BatchedAssignment(30, 0.0), FLEET)
    assert b["wait_all_p50_min"] < g["wait_all_p50_min"]
    assert b["deadhead_mi_per_trip"] < g["deadhead_mi_per_trip"]
    assert b["unserved_pct"] < g["unserved_pct"]


def test_lambda_trades_wait_for_served_riders(peak, sim):
    """lam is a fairness dial, not a wait reducer: it rescues riders greedy
    starves, and the median rider pays for it."""
    lo, _ = sim(peak, BatchedAssignment(30, 0.0), FLEET)
    hi, _ = sim(peak, BatchedAssignment(30, 1.0), FLEET)
    assert hi["unserved_pct"] < lo["unserved_pct"]
    assert hi["wait_all_p50_min"] > lo["wait_all_p50_min"]


def test_lambda_is_inert_when_vehicles_outnumber_requests(sim):
    """Regression guard for a real bug.

    cost[i][j] = eta - lam*elapsed[i] varies only by row. When every request
    can be matched, a per-row constant cannot change the optimal assignment, so
    lam is provably a no-op. That is correct -- fairness is moot when nobody is
    turned away -- but it silently invalidates any lambda sweep run in an
    oversupplied regime, which is how it was found: a sweep over midnight-to-6am
    produced byte-identical rows for every lam.
    """
    quiet = Scenario.load(hours=6)  # 00:00-06:00, the day's demand trough
    a, _ = sim(quiet, BatchedAssignment(30, 0.0), FLEET)
    b, _ = sim(quiet, BatchedAssignment(30, 2.0), FLEET)
    assert a["unserved_pct"] == 0.0, "regime is not oversupplied; test is void"
    assert a["wait_all_p50_min"] == b["wait_all_p50_min"]
    assert a["deadhead_mi_per_trip"] == b["deadhead_mi_per_trip"]


def test_solve_fits_inside_its_window(peak, sim):
    """A window is only deployable if the solve finishes before the next one."""
    for w in (10, 60, 300):
        r, _ = sim(peak, BatchedAssignment(w, 0.0), FLEET)
        assert r["solve_fits_window"]
        assert r["solve_ms_max"] < 0.05 * w * 1000  # 20x headroom, not just 1x


def test_batched_is_deterministic(peak, sim):
    a, _ = sim(peak, BatchedAssignment(30, 0.25), FLEET, fresh=True)
    b, _ = sim(peak, BatchedAssignment(30, 0.25), FLEET, fresh=True)
    for k in ("wait_all_p50_min", "deadhead_mi_per_trip", "unserved_pct", "served"):
        assert a[k] == b[k]


@pytest.mark.slow
def test_batching_dominates_greedy_over_a_full_day(full_day, sim):
    """The README's headline table comes from this run."""
    g, _ = sim(full_day, GreedyNearest(), FLEET)
    b, _ = sim(full_day, BatchedAssignment(30, 0.0), FLEET)
    assert b["wait_all_p50_min"] < g["wait_all_p50_min"]
    assert b["deadhead_mi_per_trip"] < g["deadhead_mi_per_trip"]
    assert b["unserved_pct"] < g["unserved_pct"]


@pytest.mark.slow
def test_longer_window_monotonically_cuts_deadhead(full_day, sim):
    """The window's whole purpose: see more of the problem, match better."""
    dh = [
        sim(full_day, BatchedAssignment(w, 0.0), FLEET)[0]["deadhead_mi_per_trip"]
        for w in (30, 120, 300)
    ]
    assert dh == sorted(dh, reverse=True)
