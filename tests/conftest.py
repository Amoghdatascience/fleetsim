"""Shared fixtures, a run cache, and the fast/slow split.

Two tiers:

*fast* (default) runs on a three-hour window over the morning peak. It guards
structure -- the invariants that break silently, including the three cases where
a cost term turned out to be provably inert. It finishes in seconds, so it can
gate every commit.

*slow* (`--slow`) runs full simulated days. Those are the runs the headline
numbers in the README come from; several of the claims only develop over a full
day, because batteries deplete and idle capacity accumulates on that timescale.

The window start matters. Truncating from midnight lands in the demand trough,
where supply is loose, and both lambda and the charging urgency term are
provably inert there -- a short scenario taken from midnight tests neither.
"""

from __future__ import annotations

import numpy as np
import pytest

from fleetsim.data.prepare import load_slice
from fleetsim.experiment import Scenario, run
from fleetsim.world import forecast as F
from fleetsim.world.charging import place_chargers
from fleetsim.world.travel_time import TravelTimeMatrix

# Morning peak. Contested at fleet 3000 (~20% unserved) and ~5x faster than a
# full day.
PEAK_START_HOUR = 8
PEAK_HOURS = 3

# A fleet already needing charge, so charging is active inside a short window.
# Over three hours a fleet starting at normal charge barely depletes: the naive
# threshold fired exactly once, which tests nothing.
DEPLETED_SOC = (0.08, 0.35)


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true",
                     help="also run the full-day tests behind the headline numbers")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--slow"):
        return
    skip = pytest.mark.skip(reason="full-day run; pass --slow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def depleted_soc():
    """A fleet already needing charge. Over three hours a normally-charged fleet
    barely depletes -- the naive threshold fired exactly once, testing nothing."""
    return DEPLETED_SOC


@pytest.fixture(scope="session")
def slice_df():
    return load_slice()


@pytest.fixture(scope="session")
def world():
    return TravelTimeMatrix.load()


@pytest.fixture(scope="session")
def peak():
    return Scenario.load(start_hour=PEAK_START_HOUR, hours=PEAK_HOURS)


@pytest.fixture(scope="session")
def full_day():
    return Scenario.load()


@pytest.fixture(scope="session")
def net(world, slice_df):
    counts = slice_df[slice_df["split"] == "train"]["PULocationID"].value_counts()
    demand = np.array([counts.get(int(z), 1) for z in world.zone_ids])
    return place_chargers(world, demand)


@pytest.fixture(scope="session")
def forecasts(world, slice_df):
    train = slice_df[slice_df["split"] == "train"]
    return F.historical_mean(train, world.zone_ids)


@pytest.fixture(scope="session")
def sim():
    """Memoised `run`, returning (row, policy).

    Identical configurations were re-simulated across tests -- JointCharging at
    fleet 5000 ran five separate times. Cached results are shared, so tests must
    only read from the returned policy, never mutate it. Pass fresh=True where a
    test genuinely needs an independent run, such as the determinism checks.
    """
    cache: dict[tuple, tuple[dict, object]] = {}

    def _run(scenario, policy, fleet, fresh=False, **kw):
        key = (
            scenario.label, len(scenario.requests), policy.name, fleet,
            kw.get("seed"), kw.get("soc_range"), kw.get("placement"),
            kw.get("charging") is not None,
        )
        if not fresh and key in cache:
            return cache[key]
        row = run(scenario, policy, fleet, **kw)
        result = (row, policy)
        if not fresh:
            cache[key] = result
        return result

    return _run
