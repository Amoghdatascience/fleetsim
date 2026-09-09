"""v0 correctness: determinism, world-model sanity, and a golden KPI run.

The golden run is the regression guard the whole comparison rests on. It uses a
truncated day so it stays fast enough to run on every commit.
"""

from __future__ import annotations

import numpy as np
import pytest

from fleetsim import config
from fleetsim.data.prepare import load_slice
from fleetsim.policy.greedy import GreedyNearest
from fleetsim.sim.engine import Simulator, requests_from_frame
from fleetsim.sim.fleet import FleetState
from fleetsim.sim.metrics import Metrics, StreamingHistogram
from fleetsim.world.travel_time import TravelTimeMatrix

GOLDEN_FLEET = 800
GOLDEN_END = 6 * 3600.0  # first six hours of the day


@pytest.fixture(scope="module")
def world():
    return TravelTimeMatrix.load()


@pytest.fixture(scope="module")
def day_requests():
    df = load_slice()
    day = sorted(df.loc[df["split"] == "holdout", "date"].unique())[0]
    return [r for r in requests_from_frame(df, day, TravelTimeMatrix.load()) if r.request_time < GOLDEN_END]


@pytest.fixture(scope="module")
def pickup_counts(world):
    df = load_slice()
    counts = df[df["split"] == "train"]["PULocationID"].value_counts()
    return np.array([counts.get(int(z), 1) for z in world.zone_ids])


def _run(world, requests, pickup_counts, seed=config.SIM_SEED, fleet=GOLDEN_FLEET):
    fs = FleetState.seeded_by_demand(fleet, world.zone_ids, pickup_counts, seed)
    m = Metrics(warmup_until=1800.0, count_until=GOLDEN_END - config.ABANDON_AFTER_SECONDS)
    sim = Simulator(requests, fs, world, GreedyNearest(), m, config.ABANDON_AFTER_SECONDS)
    sim.run(GOLDEN_END)
    return m.summary()


# --- world model -----------------------------------------------------------

def test_matrix_diagonal_is_nonzero(world):
    """Same-zone trips are 3.6% of demand and still take time to drive. A zero
    diagonal would silently collapse wait times in the busiest zones."""
    Z = world.n_zones
    diag = world.seconds[np.arange(Z), np.arange(Z), :]
    assert diag.min() >= config.MIN_TRIP_SECONDS


def test_matrix_has_no_missing_or_absurd_values(world):
    assert np.isfinite(world.seconds).all()
    assert np.isfinite(world.miles).all()
    assert world.seconds.min() >= config.MIN_TRIP_SECONDS
    assert world.seconds.max() <= config.MAX_TRIP_SECONDS
    assert world.miles.min() > 0


def test_matrix_is_not_symmetric(world):
    """One-way streets and directional traffic are real; forcing symmetry would
    discard information the data actually contains."""
    assert not np.allclose(world.miles, world.miles.T)


# --- metrics ---------------------------------------------------------------

def test_histogram_percentiles_track_numpy():
    rng = np.random.default_rng(0)
    values = rng.gamma(2.0, 180.0, size=50_000)
    h = StreamingHistogram(bin_width=5.0, max_value=7200.0)
    for v in values:
        h.add(v)
    assert h.count == len(values)
    assert h.mean == pytest.approx(values.mean(), rel=1e-9)
    for q in (0.5, 0.9, 0.99):
        assert h.percentile(q) == pytest.approx(np.quantile(values, q), abs=10.0)


# --- engine ----------------------------------------------------------------

def test_run_is_deterministic(world, day_requests, pickup_counts):
    """Equal-timestamp events must break ties on the sequence counter. Without
    it heapq falls through to comparing payloads and reorders between runs."""
    a = _run(world, day_requests, pickup_counts)
    b = _run(world, day_requests, pickup_counts)
    assert a == b


def test_seed_changes_placement_but_not_much_else(world, day_requests, pickup_counts):
    a = _run(world, day_requests, pickup_counts, seed=1)
    b = _run(world, day_requests, pickup_counts, seed=2)
    assert a != b
    assert a["wait_p50_min"] == pytest.approx(b["wait_p50_min"], abs=1.5)


def test_every_counted_request_resolves(world, day_requests, pickup_counts):
    """served + unserved must equal requests, or configurations with different
    fleet sizes are being compared on different denominators."""
    s = _run(world, day_requests, pickup_counts)
    assert s["served"] + s["unserved"] == s["requests"]


def test_larger_fleet_is_monotonically_better(world, day_requests, pickup_counts):
    small = _run(world, day_requests, pickup_counts, fleet=400)
    large = _run(world, day_requests, pickup_counts, fleet=1600)
    assert large["unserved_pct"] <= small["unserved_pct"]
    assert large["wait_p50_min"] <= small["wait_p50_min"]
    assert large["utilization_pct"] <= small["utilization_pct"]


def test_golden_run_kpis(world, day_requests, pickup_counts):
    """Fixed-seed golden run. Tolerances are tight: this exists to catch
    unintended behaviour changes, not to accommodate them."""
    s = _run(world, day_requests, pickup_counts)
    assert s["requests"] == 7_551
    assert s["served"] == 7_441
    assert s["wait_p50_min"] == pytest.approx(5.71, abs=0.02)
    assert s["wait_p90_min"] == pytest.approx(13.38, abs=0.02)
    assert s["wait_p99_min"] == pytest.approx(23.21, abs=0.02)
    assert s["unserved_pct"] == pytest.approx(1.46, abs=0.02)
    assert s["deadhead_mi_per_trip"] == pytest.approx(1.455, abs=0.005)
    assert s["utilization_pct"] == pytest.approx(32.07, abs=0.05)
