"""Learned 15-minute forecasts, as forecast objects the repositioning policy reads.

Sits beside `forecast.py` and leaves it untouched: `historical_mean` and
`oracle` remain exactly what they were, and `BatchedWithRepositioning` is not
modified. It only ever calls `.expected(t, horizon_s)` and `.name`, so a new
demand source is a new object with those two members.

The forecasts themselves are produced offline by the `forecasting/` package
(LightGBM, see forecasting/README section) and read here from
`forecasting/forecasts.csv`; this module has no ML dependency.

How a window is answered
------------------------
Forecasts are per 15-minute bucket. At a 15-minute boundary s the forecaster
has issued values for bucket b = [s, s+15) and bucket b+1 = [s+15, s+30) using
only data before s. Repositioning asks at tick t (every 2 minutes) for the
window [t, t+H) with H = 15 minutes, which overlaps b and b+1. The answer is
the overlap-weighted sum, assuming requests are uniform within a bucket:

    expected = f[b] * |[t, t+H) & b| / 15min  +  f[b+1] * |[t, t+H) & b+1| / 15min

For the p90 mode the same combination is applied to the per-bucket p90 values.
That is a conservative approximation: the 90th percentile of a sum is at most
the sum of the 90th percentiles (exactly equal only when the two buckets'
errors are perfectly correlated), so the combined value overstates the window's
own p90. Repositioning normalises demand to shares, so only the shape across
zones is affected, and the README reports it as such.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

BUCKET_SECONDS = 900.0
DEFAULT_CSV = Path(__file__).resolve().parents[3] / "forecasting" / "forecasts.csv"


@dataclass
class BucketForecast:
    """Expected requests per (matrix zone index, 15-minute bucket) for one day."""

    name: str
    values: np.ndarray  # (Z, n_buckets)
    bucket_seconds: float = BUCKET_SECONDS

    def expected(self, t: float, horizon_s: float) -> np.ndarray:
        """Expected requests per zone over [t, t + horizon_s), by bucket overlap."""
        Z, n = self.values.shape
        lo_t, hi_t = float(t), float(t) + float(horizon_s)
        out = np.zeros(Z)
        if hi_t <= lo_t:
            return out
        first = int(lo_t // self.bucket_seconds)
        last = int(np.ceil(hi_t / self.bucket_seconds))  # exclusive
        for b in range(max(first, 0), min(last, n)):
            b0 = b * self.bucket_seconds
            overlap = min(hi_t, b0 + self.bucket_seconds) - max(lo_t, b0)
            if overlap > 0:
                out += self.values[:, b] * (overlap / self.bucket_seconds)
        return out


def load_bucket_forecast(day: dt.date, zone_ids, column: str = "p50",
                         path: Path | str = DEFAULT_CSV) -> BucketForecast:
    """One simulated day's forecasts in matrix zone order.

    `zone_ids` is `world.zone_ids`. The CSV is keyed by TLC LocationID; the
    reindex below is the single place that translation happens, and it fails
    loudly on any zone or bucket that is missing rather than filling zeros.
    """
    df = pd.read_csv(path, parse_dates=["bucket_start"])
    df = df[df["bucket_start"].dt.date == day]
    if df.empty:
        raise KeyError(f"no forecasts for {day} in {path}")
    wide = df.pivot(index="zone", columns="bucket_start", values=column).sort_index(axis=1)
    zone_ids = [int(z) for z in zone_ids]
    missing = sorted(set(zone_ids) - set(wide.index.astype(int)))
    if missing:
        raise KeyError(f"{day}: no {column} forecast for zones {missing}")
    wide = wide.loc[zone_ids]
    if wide.shape[1] != 96 or wide.isna().any().any():
        raise ValueError(f"{day}: expected 96 complete buckets, got {wide.shape[1]}")
    return BucketForecast(f"lgbm-{column}", wide.to_numpy(np.float64))


def forecast_p50(day, zone_ids, path: Path | str = DEFAULT_CSV) -> BucketForecast:
    return load_bucket_forecast(day, zone_ids, "p50", path)


def forecast_p90(day, zone_ids, path: Path | str = DEFAULT_CSV) -> BucketForecast:
    return load_bucket_forecast(day, zone_ids, "p90", path)
