"""Policy 3 behaviour, and the two regime traps that make it look different."""

from __future__ import annotations

import pytest

from fleetsim.data.prepare import load_slice
from fleetsim.experiment import Scenario, run
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.repositioning import BatchedWithRepositioning
from fleetsim.world import forecast as F

IDLE_FLEET = 5000  # 0% unserved, ~2000 vehicles idle: repositioning can act
TIGHT_FLEET = 3000  # median 71 idle: there is nothing to redistribute


@pytest.fixture(scope="module")
def sc():
    return Scenario.load()


@pytest.fixture(scope="module")
def forecasts(sc):
    df = load_slice()
    return (
        F.historical_mean(df[df["split"] == "train"], sc.world.zone_ids),
        F.oracle(sc.requests, sc.world.zone_ids),
    )


def test_repositioning_costs_more_empty_miles_than_it_saves(sc, forecasts):
    """The headline negative result. Repositioning cuts *pickup* deadhead but
    adds more repositioning mileage than it saves, so total empty miles rise.
    Reporting pickup deadhead alone would show a free win that is not real."""
    hist, _ = forecasts
    base = run(sc, BatchedAssignment(30, 0.0), IDLE_FLEET)
    repo = run(sc, BatchedWithRepositioning(hist, 30, 0.0), IDLE_FLEET)

    assert repo["deadhead_mi_per_trip"] < base["deadhead_mi_per_trip"]
    assert repo["empty_mi_per_trip"] > base["empty_mi_per_trip"]
    assert repo["wait_all_p50_min"] < base["wait_all_p50_min"]


def test_oracle_forecast_barely_beats_the_dumb_one(sc, forecasts):
    """The bracket that makes the negative result interpretable.

    If a forecast with perfect knowledge of the day performs the same as a
    historical mean, then forecast quality is not what limits repositioning --
    so the null result is about the geography, not the prediction.
    """
    hist, orc = forecasts
    h = run(sc, BatchedWithRepositioning(hist, 30, 0.0), IDLE_FLEET)
    o = run(sc, BatchedWithRepositioning(orc, 30, 0.0), IDLE_FLEET)
    assert o["wait_all_p50_min"] == pytest.approx(h["wait_all_p50_min"], abs=0.05)


def test_repositioning_is_inert_without_idle_vehicles(sc, forecasts):
    """Second regime trap, sibling to the lambda one.

    At fleet 3000 the median idle count is 71 across the whole fleet: vehicles
    are reassigned within a tick of freeing up, so there is no misplaced idle
    capacity to correct. Evaluating repositioning here measures the regime,
    not the policy.
    """
    hist, _ = forecasts
    base = run(sc, BatchedAssignment(30, 0.0), TIGHT_FLEET)
    repo = run(sc, BatchedWithRepositioning(hist, 30, 0.0), TIGHT_FLEET)
    assert base["unserved_pct"] > 5.0, "regime is not supply-constrained; test void"
    assert repo["wait_all_p50_min"] == pytest.approx(
        base["wait_all_p50_min"], abs=0.05
    )


def test_forecast_horizon_does_not_matter(sc, forecasts):
    """Corollary of the oracle result: if knowing the future exactly does not
    help, neither does looking further into it."""
    hist, _ = forecasts
    short = run(sc, BatchedWithRepositioning(hist, 30, 0.0, horizon_s=300.0), IDLE_FLEET)
    long_ = run(sc, BatchedWithRepositioning(hist, 30, 0.0, horizon_s=3600.0), IDLE_FLEET)
    assert short["wait_all_p50_min"] == pytest.approx(
        long_["wait_all_p50_min"], abs=0.05
    )


def test_historical_forecast_level_bias_is_cancelled(sc, forecasts):
    """The historical mean over-predicts this day's volume by 18%. Targets are
    proportional shares of the idle fleet, so a pure level error cancels."""
    hist, _ = forecasts
    total = hist.expected(12 * 3600, 900.0)
    scaled = F.BinnedForecast(hist.name, hist.counts * 3.0, hist.bin_seconds)
    a = run(sc, BatchedWithRepositioning(hist, 30, 0.0), IDLE_FLEET)
    b = run(sc, BatchedWithRepositioning(scaled, 30, 0.0), IDLE_FLEET)
    assert total.sum() > 0
    assert a["repositions"] == b["repositions"]
    assert a["wait_all_p50_min"] == b["wait_all_p50_min"]
