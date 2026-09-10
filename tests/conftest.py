"""Shared fixtures, a run cache, and the fast/slow split.

Two tiers, split by what they need as much as by how long they take.

*fast* (default) runs against the committed CI fixture -- 20,000 requests over
the morning peak, 348 KB in the repository. It needs no raw data, so it runs
anywhere, including CI, and finishes in seconds. It guards *structure*: the
invariants that break silently, including three cases where a cost term turned
out to be provably inert.

*slow* (`--slow`) runs full simulated days against the real development slice.
Those are the runs the README numbers come from, and several claims only develop
over a full day. The slice is 462 MB and not in the repository, so these skip
automatically when it is absent.

The window start is load-bearing. Truncating from midnight lands in the demand
trough, where supply is loose and both lambda and the charging urgency term are
provably inert -- a short scenario taken from there tests neither. The fixture
covers 08:00-11:00.
"""

from __future__ import annotations

import numpy as np
import pytest

from fleetsim import config as fleetsim_config
from fleetsim import fixture
from fleetsim.experiment import Scenario, run

# Fleet sizes calibrated to the fixture's 20,000 requests. Each names the regime
# it puts the fleet in, because every policy here is only testable in one.
CONTESTED_FLEET = 2000    # ~27% unserved: nothing is idle
BALANCED_FLEET = 3000     # ~2% unserved: batching beats greedy on every KPI
LOOSE_FLEET = 4000        # 0% unserved: idle capacity exists to reposition
OVERSUPPLIED_FLEET = 4500  # vehicles outnumber requests: lambda is provably inert

DEPLETED_SOC = (0.08, 0.35)


def pytest_addoption(parser):
    parser.addoption("--slow", action="store_true",
                     help="also run the full-day tests behind the README numbers")


def pytest_collection_modifyitems(config, items):
    if not config.getoption("--slow"):
        skip = pytest.mark.skip(reason="full-day run; pass --slow")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip)
        return
    if not fleetsim_config.SLICE_PARQUET.exists():
        skip = pytest.mark.skip(
            reason=f"needs the development slice at "
                   f"{fleetsim_config.SLICE_PARQUET}; "
                   "run scripts/01_prepare_data.py"
        )
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip)


@pytest.fixture(scope="session")
def peak():
    """The committed CI fixture: 08:00-11:00, 20,000 requests, no raw data."""
    return fixture.load()


@pytest.fixture(scope="session")
def world(peak):
    return peak.world


@pytest.fixture(scope="session")
def net(peak):
    return fixture.charging_network(peak)


@pytest.fixture(scope="session")
def forecasts(peak):
    return fixture.demand_forecast(peak)


@pytest.fixture(scope="session")
def depleted_soc():
    """A fleet already needing charge. Over three hours a normally-charged fleet
    barely depletes -- the naive threshold fired exactly once, testing nothing."""
    return DEPLETED_SOC


@pytest.fixture(scope="session")
def full_day():
    return Scenario.load()


@pytest.fixture(scope="session")
def real_forecast(full_day):
    from fleetsim.data.prepare import load_slice
    from fleetsim.world import forecast as F

    df = load_slice()
    return F.historical_mean(df[df["split"] == "train"], full_day.world.zone_ids)


@pytest.fixture(scope="session")
def real_net(full_day):
    from fleetsim.data.prepare import load_slice
    from fleetsim.world.charging import place_chargers

    df = load_slice()
    counts = df[df["split"] == "train"]["PULocationID"].value_counts()
    demand = np.array([counts.get(int(z), 1) for z in full_day.world.zone_ids])
    return place_chargers(full_day.world, demand)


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
