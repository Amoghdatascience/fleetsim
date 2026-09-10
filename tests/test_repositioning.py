"""Policy 3, and the regime trap that makes it look like it does nothing."""

from __future__ import annotations

import pytest

from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.repositioning import BatchedWithRepositioning
from fleetsim.world import forecast as F

IDLE_FLEET = 6000  # 0% unserved: idle capacity exists, so repositioning can act
TIGHT_FLEET = 3000  # ~20% unserved at peak: nothing is idle to redistribute


def test_repositioning_moves_vehicles_and_they_cost_empty_miles(peak, sim, forecasts):
    """Structural, and a guard on the reachability cap.

    Every reposition is an empty mile, so the bill must appear -- reporting
    pickup deadhead alone would show it as free. The `repositions > 0` assertion
    is the one that matters: with the cap at 600 s this was zero across every
    fleet size, because at midday only 5.5% of zone pairs are reachable within
    ten minutes. The policy was not declining to move, it had nowhere to go.
    """
    base, _ = sim(peak, BatchedAssignment(30, 0.0), IDLE_FLEET)
    repo, _ = sim(peak, BatchedWithRepositioning(forecasts, 30, 0.0), IDLE_FLEET)
    assert repo["repositions"] > 0
    assert repo["reposition_miles"] > 0
    assert repo["empty_mi_per_trip"] > base["empty_mi_per_trip"]


def test_repositioning_is_inert_without_idle_vehicles(peak, sim, forecasts):
    """The regime trap, sibling to the lambda one.

    Where supply is tight, vehicles are reassigned within a tick of freeing up,
    so there is no misplaced idle capacity to correct. At fleet 3000 over a full
    day the median idle count is 71 vehicles fleet-wide. Evaluating repositioning
    there measures the regime, not the policy.
    """
    base, _ = sim(peak, BatchedAssignment(30, 0.0), TIGHT_FLEET)
    repo, _ = sim(peak, BatchedWithRepositioning(forecasts, 30, 0.0), TIGHT_FLEET)
    assert base["unserved_pct"] > 5.0, "regime is not tight; test is void"
    assert repo["repositions"] == 0
    assert repo["wait_all_p50_min"] == base["wait_all_p50_min"]


def test_historical_forecast_level_bias_is_cancelled(peak, sim, forecasts):
    """The historical mean over-predicts this day's volume by 18%. Targets are
    proportional shares of the idle fleet, so a pure level error cancels."""
    scaled = F.BinnedForecast(
        forecasts.name, forecasts.counts * 3.0, forecasts.bin_seconds
    )
    a, _ = sim(peak, BatchedWithRepositioning(forecasts, 30, 0.0), IDLE_FLEET)
    b, _ = sim(peak, BatchedWithRepositioning(scaled, 30, 0.0), IDLE_FLEET)
    assert a["repositions"] == b["repositions"]
    assert a["wait_all_p50_min"] == b["wait_all_p50_min"]


@pytest.mark.slow
def test_repositioning_costs_more_empty_miles_than_it_saves(full_day, sim, forecasts):
    """The headline negative result. Repositioning cuts *pickup* deadhead but
    adds more repositioning mileage than it saves, so total empty miles rise:
    about 5.5% more empty miles per 1% of wait removed."""
    base, _ = sim(full_day, BatchedAssignment(30, 0.0), 5000)
    repo, _ = sim(full_day, BatchedWithRepositioning(forecasts, 30, 0.0), 5000)
    assert repo["deadhead_mi_per_trip"] < base["deadhead_mi_per_trip"]
    assert repo["empty_mi_per_trip"] > base["empty_mi_per_trip"]
    assert repo["wait_all_p50_min"] < base["wait_all_p50_min"]


@pytest.mark.slow
def test_oracle_forecast_barely_beats_the_dumb_one(full_day, sim, forecasts):
    """The bracket that makes the negative result interpretable.

    A forecast with perfect knowledge of the day performs the same as a
    historical mean, so forecast quality is not what limits repositioning --
    the null result is about the geography, not the prediction. This cannot be
    concluded from the dumb run alone.
    """
    orc = F.oracle(full_day.requests, full_day.world.zone_ids)
    h, _ = sim(full_day, BatchedWithRepositioning(forecasts, 30, 0.0), 5000)
    o, _ = sim(full_day, BatchedWithRepositioning(orc, 30, 0.0), 5000)
    assert o["wait_all_p50_min"] == pytest.approx(h["wait_all_p50_min"], abs=0.05)


@pytest.mark.slow
def test_forecast_horizon_does_not_matter(full_day, sim, forecasts):
    """Corollary of the oracle result: if knowing the future exactly does not
    help, neither does looking further into it."""
    short, _ = sim(full_day, BatchedWithRepositioning(forecasts, 30, 0.0,
                                                     horizon_s=300.0), 5000)
    long_, _ = sim(full_day, BatchedWithRepositioning(forecasts, 30, 0.0,
                                                     horizon_s=3600.0), 5000)
    assert short["wait_all_p50_min"] == pytest.approx(
        long_["wait_all_p50_min"], abs=0.05
    )
