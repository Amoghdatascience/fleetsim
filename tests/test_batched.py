"""Policy 2 correctness, including the subtle failure that made lambda inert."""

from __future__ import annotations

import numpy as np
import pytest

from fleetsim.experiment import Scenario, run
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.greedy import GreedyNearest

FLEET = 3000  # contested: greedy leaves ~10% of demand unserved here


@pytest.fixture(scope="module")
def scenario():
    return Scenario.load()


@pytest.fixture(scope="module")
def greedy(scenario):
    return run(scenario, GreedyNearest(), FLEET)


def test_batching_dominates_greedy_on_every_kpi(scenario, greedy):
    """W=30, lam=0 should beat greedy on wait, deadhead and unserved at once.
    If this ever fails, the headline claim is gone."""
    b = run(scenario, BatchedAssignment(30, 0.0), FLEET)
    assert b["wait_all_p50_min"] < greedy["wait_all_p50_min"]
    assert b["deadhead_mi_per_trip"] < greedy["deadhead_mi_per_trip"]
    assert b["unserved_pct"] < greedy["unserved_pct"]


def test_longer_window_monotonically_cuts_deadhead(scenario):
    """The window's whole purpose: see more of the problem, match better."""
    dh = [
        run(scenario, BatchedAssignment(w, 0.0), FLEET)["deadhead_mi_per_trip"]
        for w in (30, 120, 300)
    ]
    assert dh == sorted(dh, reverse=True)


def test_lambda_trades_wait_for_served_riders(scenario):
    """lam is a fairness dial, not a wait reducer: it rescues riders greedy
    starves, and the median rider pays for it."""
    lo = run(scenario, BatchedAssignment(30, 0.0), FLEET)
    hi = run(scenario, BatchedAssignment(30, 1.0), FLEET)
    assert hi["unserved_pct"] < lo["unserved_pct"]
    assert hi["wait_all_p50_min"] > lo["wait_all_p50_min"]


def test_lambda_is_inert_when_vehicles_outnumber_requests(scenario):
    """Regression guard for a real bug.

    cost[i][j] = eta - lam*elapsed[i] varies only by row. When every request
    can be matched, a per-row constant cannot change the optimal assignment,
    so lam is provably a no-op. That is correct behaviour -- fairness is moot
    when nobody has to be turned away -- but it silently invalidates any
    lambda sweep run in an oversupplied regime, which is how it was found.
    """
    quiet = Scenario.load(hours=6)  # 00:00-06:00, the day's demand trough
    a = run(quiet, BatchedAssignment(30, 0.0), FLEET)
    b = run(quiet, BatchedAssignment(30, 2.0), FLEET)
    assert a["unserved_pct"] == 0.0, "regime is not oversupplied; test is void"
    assert a["wait_all_p50_min"] == b["wait_all_p50_min"]
    assert a["deadhead_mi_per_trip"] == b["deadhead_mi_per_trip"]


def test_solve_fits_inside_its_window(scenario):
    """A window is only deployable if the solve finishes before the next one."""
    for w in (10, 60, 300):
        r = run(scenario, BatchedAssignment(w, 0.0), FLEET)
        assert r["solve_fits_window"]
        assert r["solve_ms_max"] < 0.05 * w * 1000  # 20x headroom, not just 1x


def test_batched_is_deterministic(scenario):
    a = run(scenario, BatchedAssignment(30, 0.25), FLEET)
    b = run(scenario, BatchedAssignment(30, 0.25), FLEET)
    for k in ("wait_all_p50_min", "deadhead_mi_per_trip", "unserved_pct", "served"):
        assert a[k] == b[k]
