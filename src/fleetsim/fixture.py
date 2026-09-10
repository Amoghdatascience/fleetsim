"""A small, committed input for CI.

The real pipeline needs a 462 MB TLC parquet that is not in the repository, so
CI cannot run it. A regression gate does not need realistic demand -- it needs
an input that is byte-identical on every machine, forever. This module builds
one from the development slice and loads it back without touching pandas or the
raw data.

Numbers produced from the fixture are not the numbers in the README. It exists
to detect change, not to measure the system.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fleetsim import config
from fleetsim.experiment import Scenario
from fleetsim.policy.base import Request
from fleetsim.world.travel_time import TravelTimeMatrix

FIXTURE_DIR = config.ROOT / "benchmarks" / "fixture"
REQUESTS_NPZ = FIXTURE_DIR / "requests.npz"
MATRIX_NPZ = FIXTURE_DIR / "travel_time.npz"

# Morning peak, where supply is contested and every policy has something to do.
START_HOUR = 8
HOURS = 3


def build(sample: int | None = 20_000, seed: int = 11) -> dict:
    """Derive the fixture from the development slice. Run locally, commit output."""
    sc = Scenario.load(start_hour=START_HOUR, hours=HOURS)
    reqs = sc.requests
    if sample is not None and len(reqs) > sample:
        # Evenly spaced rather than random: preserves the demand profile over
        # the window instead of thinning it unevenly.
        idx = np.linspace(0, len(reqs) - 1, sample).astype(int)
        reqs = [reqs[i] for i in idx]

    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        REQUESTS_NPZ,
        request_time=np.array([r.request_time for r in reqs], dtype=np.float64),
        origin=np.array([r.origin for r in reqs], dtype=np.int32),
        dest=np.array([r.dest for r in reqs], dtype=np.int32),
        pickup_counts=sc.pickup_counts.astype(np.int64),
        start_time=np.float64(sc.start_time),
        end_time=np.float64(sc.end_time),
    )
    sc.world.save(MATRIX_NPZ)
    return {
        "requests": len(reqs),
        "requests_mb": REQUESTS_NPZ.stat().st_size / 1e6,
        "matrix_mb": MATRIX_NPZ.stat().st_size / 1e6,
    }


def load() -> Scenario:
    """Load the committed fixture as a Scenario. No pandas, no raw data."""
    if not REQUESTS_NPZ.exists():
        raise FileNotFoundError(
            f"{REQUESTS_NPZ} missing - run scripts/14_make_ci_fixture.py"
        )
    z = np.load(REQUESTS_NPZ)
    world = TravelTimeMatrix.load(MATRIX_NPZ)
    requests = [
        Request(i, float(t), int(o), int(d))
        for i, (t, o, d) in enumerate(zip(z["request_time"], z["origin"], z["dest"]))
    ]
    return Scenario(
        requests=requests,
        world=world,
        pickup_counts=z["pickup_counts"],
        day="fixture",
        end_time=float(z["end_time"]),
        start_time=float(z["start_time"]),
        label="ci-fixture",
    )


# Derived inputs, built from the fixture itself so CI needs nothing else.

CHARGER_SITES = 6
CHARGERS_PER_SITE = 8


def demand_forecast(scenario):
    """A dumb forecast from the fixture's own demand. Not the historical mean
    the real runs use -- CI has no training weeks -- but deterministic, which is
    what a regression gate needs."""
    from fleetsim.world.forecast import BIN_SECONDS, BinnedForecast

    n_bins = int(config.SIM_END_SECONDS / BIN_SECONDS)
    counts = np.zeros((scenario.world.n_zones, n_bins), dtype=np.float64)
    for r in scenario.requests:
        b = int(r.request_time // BIN_SECONDS)
        if 0 <= b < n_bins:
            counts[r.origin, b] += 1.0
    return BinnedForecast("fixture-demand", counts)


def charging_network(scenario):
    from fleetsim.world.charging import place_chargers

    return place_chargers(
        scenario.world, scenario.pickup_counts,
        n_sites=CHARGER_SITES, per_site=CHARGERS_PER_SITE,
    )
