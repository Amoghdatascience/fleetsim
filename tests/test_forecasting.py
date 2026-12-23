"""The learned-forecast extension: zone mapping, leakage, overlap combination,
exported coverage, and that the default policy is untouched.

Fast tests use synthetic data, the committed CI fixture and the committed
forecasts.csv. Tests that need raw TLC data or the slice skip without it.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fleetsim import config
from fleetsim.world.learned_forecast import (DEFAULT_CSV, BucketForecast,
                                             forecast_p50, forecast_p90,
                                             load_bucket_forecast)
from forecasting import HOLIDAYS, SIM_DAYS
from forecasting.features import ALL_LAGS, MIN_LAG, build_features, frame_for
from forecasting.zones import ZoneMap

ROOT = Path(__file__).resolve().parents[1]


# -- zones -------------------------------------------------------------------

def test_zone_map_covers_all_67_matrix_zones_both_ways(world):
    zmap = ZoneMap.from_world(world)
    assert zmap.n == 67
    assert list(zmap.zone_ids) == [int(z) for z in world.zone_ids]
    for i in range(zmap.n):
        assert zmap.index(zmap.location_id(i)) == i
    for z in world.zone_ids:
        assert zmap.location_id(zmap.index(int(z))) == int(z)
    assert list(zmap.to_index_array(world.zone_ids)) == list(range(67))


def test_zone_map_is_manhattan_minus_the_two_islands(world):
    if not config.ZONE_LOOKUP_CSV.exists():
        pytest.skip("needs data/raw/taxi_zone_lookup.csv")
    manhattan = set(config.manhattan_zone_ids())
    assert manhattan - set(ZoneMap.from_world(world).zone_ids) == {103, 104}


def test_unknown_location_id_fails_loudly(world):
    with pytest.raises(ValueError):
        ZoneMap.from_world(world).index(1)  # Newark, not Manhattan


# -- features: leakage and train/serve parity -----------------------------------

def _synthetic(n_days=35, Z=5, seed=0):
    rng = np.random.default_rng(seed)
    times = pd.date_range("2024-04-29", periods=n_days * 96, freq="15min")
    demand = rng.poisson(5.0, size=(len(times), Z)).astype(float)
    return demand, times


def test_holiday_feature_includes_memorial_day_and_juneteenth():
    assert dt.date(2024, 5, 27) in HOLIDAYS
    assert dt.date(2024, 6, 19) in HOLIDAYS
    times = pd.DatetimeIndex(["2024-05-27 08:00", "2024-06-19 08:00", "2024-06-18 08:00"])
    X = build_features(np.ones((3000, 2)), np.array([2900, 2901, 2902]), times)
    assert list(X["holiday"]) == [1, 1, 1, 1, 0, 0]


def test_no_feature_reads_the_target_bucket_or_the_one_before_it():
    """Corrupt every row from j-1 onward: features for j must not move.
    That is the whole leakage contract -- at boundary s, j = b+1 is forecast
    with bucket b (= j-1) still unknown."""
    demand, times = _synthetic()
    j = len(times) - 50
    X0 = build_features(demand, [j], times[[j]])
    corrupt = demand.copy()
    corrupt[j - 1:] = 1e6
    X1 = build_features(corrupt, [j], times[[j]])
    pd.testing.assert_frame_equal(X0, X1)


def test_lag_two_is_actually_used():
    """The converse, so the test above cannot pass on a builder that ignores
    recent data altogether."""
    demand, times = _synthetic()
    j = len(times) - 50
    corrupt = demand.copy()
    corrupt[j - MIN_LAG] += 100
    X0 = build_features(demand, [j], times[[j]])
    X1 = build_features(corrupt, [j], times[[j]])
    assert not X0.equals(X1)
    assert min(ALL_LAGS) == MIN_LAG == 2


def test_training_and_forecasting_build_identical_features():
    """Train/serve parity: a bucket's features are the same whether built in a
    long training batch or alone at forecast time with only its past."""
    demand, times = _synthetic()
    idx = np.arange(28 * 96, 30 * 96)
    X_batch, _, _, _ = frame_for(demand, times, idx)
    Z = demand.shape[1]
    for k in (0, 37, 95, 191):
        j = idx[k]
        X_one = build_features(demand[:j + 1], [j], times[[j]])  # history ends at j
        got = X_batch.iloc[k * Z:(k + 1) * Z].reset_index(drop=True)
        pd.testing.assert_frame_equal(got, X_one)


# -- the overlap combination ------------------------------------------------------

def test_bucket_forecast_combines_two_buckets_by_overlap():
    values = np.array([[10.0, 20.0, 30.0], [1.0, 2.0, 3.0]])
    fc = BucketForecast("t", values)
    # Aligned: exactly bucket 0.
    np.testing.assert_allclose(fc.expected(0.0, 900.0), [10.0, 1.0])
    # 2 minutes in: 13/15 of bucket 0 + 2/15 of bucket 1.
    np.testing.assert_allclose(fc.expected(120.0, 900.0),
                               [10 * 13 / 15 + 20 * 2 / 15, 1 * 13 / 15 + 2 * 2 / 15])
    # 10 minutes into bucket 1.
    np.testing.assert_allclose(fc.expected(1500.0, 900.0),
                               [20 * 5 / 15 + 30 * 10 / 15, 2 * 5 / 15 + 3 * 10 / 15])
    # Past the end of the day: zero, not an error.
    np.testing.assert_allclose(fc.expected(2700.0, 900.0), [0.0, 0.0])


# -- the exported forecasts --------------------------------------------------------

csv_missing = pytest.mark.skipif(not DEFAULT_CSV.exists(), reason="run python -m forecasting.export")


@csv_missing
def test_every_zone_bucket_of_every_simulated_day_has_a_forecast(world):
    df = pd.read_csv(DEFAULT_CSV, parse_dates=["bucket_start"])
    for day in SIM_DAYS:
        d = df[df["bucket_start"].dt.date == day]
        assert len(d) == 96 * 67
        assert set(d["zone"]) == {int(z) for z in world.zone_ids}
        assert d["bucket_start"].nunique() == 96
        assert d[["p50", "p90", "p10"]].notna().all().all()
        assert (d["p90"] >= d["p10"]).all() and (d["p10"] >= 0).all()
    assert set(df["bucket_start"].dt.date) == set(SIM_DAYS)


@csv_missing
def test_each_mode_reads_its_own_column_in_matrix_zone_order(world):
    df = pd.read_csv(DEFAULT_CSV, parse_dates=["bucket_start"])
    day = SIM_DAYS[2]
    p50, p90 = forecast_p50(day, world.zone_ids), forecast_p90(day, world.zone_ids)
    assert p50.values.shape == p90.values.shape == (67, 96)
    zmap = ZoneMap.from_world(world)
    for i, b in ((0, 0), (17, 40), (66, 95)):
        row = df[(df["bucket_start"] == pd.Timestamp(day) + pd.Timedelta(minutes=15 * b))
                 & (df["zone"] == zmap.location_id(i))].iloc[0]
        assert p50.values[i, b] == pytest.approx(row["p50"])
        assert p90.values[i, b] == pytest.approx(row["p90"])
        assert row["zone_index"] == i
    assert p50.name != p90.name


@csv_missing
def test_a_day_without_forecasts_is_an_error_not_zeros(world):
    with pytest.raises(KeyError):
        load_bucket_forecast(dt.date(2024, 6, 21), world.zone_ids)


# -- checks against the real data ----------------------------------------------------

needs_table = pytest.mark.skipif(
    not (config.CACHE / "demand_15min.parquet").exists() or not config.SLICE_PARQUET.exists(),
    reason="needs the slice and python -m forecasting.counts",
)


@needs_table
@pytest.mark.slow
def test_duckdb_counts_reproduce_the_slice_exactly():
    from fleetsim.data.prepare import load_slice
    df = load_slice()
    table = pd.read_parquet(config.CACHE / "demand_15min.parquet").set_index(["zone", "bucket_start"])["trips"]
    days = pd.to_datetime(sorted(df["date"].unique()))
    table = table[table.index.get_level_values(1).normalize().isin(days)]
    mine = (df.assign(b=df["request_datetime"].dt.floor("15min"))
            .groupby(["PULocationID", "b"]).size().reindex(table.index, fill_value=0))
    assert int((mine != table).sum()) == 0
    assert int(table.sum()) == len(df)


@needs_table
@pytest.mark.slow
def test_historical_profile_matches_fleetsims_historical_mean(full_day, real_forecast):
    from forecasting import baselines as BL
    from forecasting.counts import load_matrix
    demand, times = load_matrix(ZoneMap.from_world(full_day.world))
    prof = BL.hist_profile(demand, times, BL.SHIPPED_HIST_DAYS)
    np.testing.assert_allclose(BL.hist_binned(prof).counts, real_forecast.counts, rtol=1e-12)
    assert all(d < SIM_DAYS[0] for d in BL.SHIPPED_HIST_DAYS)


@pytest.mark.slow
def test_historical_average_mode_reproduces_the_committed_result(full_day, real_forecast):
    """The default is unchanged: the historical-average run on June 24 must
    match the committed five-seed artifact for that seed exactly."""
    from fleetsim.experiment import run
    from fleetsim.policy.repositioning import BatchedWithRepositioning
    committed = pd.read_csv(config.ARTIFACTS / "seed_runs_fixed.csv")
    ref = committed[(committed["config"] == "reposition historical")
                    & (committed["seed"] == config.SIM_SEED)].iloc[0]
    row = run(full_day, BatchedWithRepositioning(real_forecast, 30, 0.0), 5000)
    for key in ("served", "unserved", "repositions", "wait_all_mean_min",
                "wait_all_p50_min", "empty_mi_per_trip"):
        assert row[key] == pytest.approx(ref[key], rel=0, abs=1e-9), key
