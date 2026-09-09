"""Demand forecasts for repositioning.

Two implementations, deliberately.

`HistoricalMean` is the dumb one the spec calls for: mean requests per
zone-hour over the training weeks, and nothing more. Holding the forecast dumb
and fixed is what makes any repositioning gain attributable to the optimisation
rather than to a prediction model. Swap in a good learned forecast and you can
no longer tell which half produced the result.

`Oracle` cheats -- it reads the actual realised demand of the day being
simulated. It is not a policy, it is an upper bound. Without it, a repositioning
result that shows no gain is ambiguous between "repositioning does not help" and
"the forecast is too weak to steer it". The dumb/oracle gap prices forecast
quality, and that gap is itself a finding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fleetsim import config

BIN_SECONDS = 300.0  # 5-minute resolution; any horizon is a sum over bins


@dataclass
class BinnedForecast:
    """Expected requests per (zone index, time bin). Both variants share it."""

    name: str
    counts: np.ndarray  # (Z, n_bins), expected requests originating per bin
    bin_seconds: float = BIN_SECONDS

    def expected(self, t: float, horizon_s: float) -> np.ndarray:
        """Expected requests per zone over [t, t + horizon_s)."""
        lo = int(t // self.bin_seconds)
        hi = int(np.ceil((t + horizon_s) / self.bin_seconds))
        lo = max(0, min(lo, self.counts.shape[1]))
        hi = max(0, min(hi, self.counts.shape[1]))
        if hi <= lo:
            return np.zeros(self.counts.shape[0])
        return self.counts[:, lo:hi].sum(axis=1)


def _empty(n_zones: int) -> np.ndarray:
    n_bins = int(config.SIM_END_SECONDS / BIN_SECONDS)
    return np.zeros((n_zones, n_bins), dtype=np.float64)


def historical_mean(df_train: pd.DataFrame, zone_ids: np.ndarray) -> BinnedForecast:
    """Mean requests per zone-hour across training weekdays. Nothing more."""
    z_index = {int(z): i for i, z in enumerate(zone_ids)}
    n_days = df_train["date"].nunique()

    per_zone_hour = (
        df_train.groupby(["PULocationID", "hour"]).size() / n_days
    )  # mean requests in that zone during that hour, per day

    counts = _empty(len(zone_ids))
    bins_per_hour = int(3600 / BIN_SECONDS)
    for (zone, hour), mean_count in per_zone_hour.items():
        i = z_index.get(int(zone))
        if i is None:
            continue
        lo = int(hour) * bins_per_hour
        counts[i, lo : lo + bins_per_hour] = mean_count / bins_per_hour
    return BinnedForecast("historical-mean", counts)


def oracle(requests, zone_ids: np.ndarray) -> BinnedForecast:
    """Actual realised demand of the simulated day. An upper bound, not a policy."""
    z_index = {int(z): i for i, z in enumerate(zone_ids)}
    counts = _empty(len(zone_ids))
    n_bins = counts.shape[1]
    for r in requests:
        i = z_index.get(int(r.origin))
        if i is None:
            continue
        b = int(r.request_time // BIN_SECONDS)
        if 0 <= b < n_bins:
            counts[i, b] += 1.0
    return BinnedForecast("oracle", counts)


def score(forecast: BinnedForecast, truth: BinnedForecast,
          horizon_s: float = 900.0) -> dict:
    """How wrong is the forecast, at the horizon repositioning actually uses?"""
    step = int(horizon_s // BIN_SECONDS) or 1
    n_bins = truth.counts.shape[1]
    pred, act = [], []
    for lo in range(0, n_bins - step + 1, step):
        t = lo * BIN_SECONDS
        pred.append(forecast.expected(t, horizon_s))
        act.append(truth.expected(t, horizon_s))
    pred = np.concatenate(pred)
    act = np.concatenate(act)
    denom = act.sum()
    return {
        "forecast": forecast.name,
        "horizon_min": horizon_s / 60,
        "mae": float(np.abs(pred - act).mean()),
        "rmse": float(np.sqrt(((pred - act) ** 2).mean())),
        "corr": float(np.corrcoef(pred, act)[0, 1]),
        # The quantity repositioning actually cares about: how much of the
        # zone-level demand mass is misplaced.
        "share_misallocated": float(np.abs(pred - act).sum() / denom / 2)
        if denom
        else float("nan"),
    }
