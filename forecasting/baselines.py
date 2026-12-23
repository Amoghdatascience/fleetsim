"""Baselines and the repositioning-window scorer, shared by evaluate and export."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from fleetsim import config
from fleetsim.world import forecast as F
from forecasting import BUCKETS_PER_DAY, HOLIDAYS

B = BUCKETS_PER_DAY

# fleetsim's historical average is fitted on the slice's train split: weekdays
# of June 1-21 that survived prepare's filters, i.e. June 3-21 minus June 19.
SHIPPED_HIST_DAYS = tuple(
    dt.date(2024, 6, d) for d in config.TRAIN_DAYS
    if dt.date(2024, 6, d).weekday() < 5 and dt.date(2024, 6, d) not in config.EXCLUDED_DATES
)


def last_week(demand: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Same bucket, 7 days earlier. (len(idx), Z)."""
    return demand[idx - 7 * B]


def mean_4w(demand: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Mean of the same bucket over the previous 4 weeks."""
    return np.mean([demand[idx - 7 * B * w] for w in range(1, 5)], axis=0)


def hist_profile(demand: np.ndarray, times: pd.DatetimeIndex, days) -> np.ndarray:
    """fleetsim's `historical_mean`, rebuilt from the demand matrix.

    Mean requests per zone-*hour* across `days`, spread evenly over the hour's
    four 15-minute buckets. Returns (96, Z). tests/test_forecasting.py checks
    this equals `fleetsim.world.forecast.historical_mean` on the shipped days.
    """
    days = set(days)
    m = np.array([d in days for d in times.date])
    sel = demand[m].reshape(len(days), 24, 4, demand.shape[1])
    hourly = sel.sum(axis=2).mean(axis=0)          # (24, Z)
    return np.repeat(hourly / 4.0, 4, axis=0)       # (96, Z)


def weekdays_before(day: dt.date, n: int) -> list[dt.date]:
    """The n non-holiday weekdays immediately before `day` (fleetsim's rule)."""
    out, d = [], day
    while len(out) < n:
        d -= dt.timedelta(days=1)
        if d.weekday() < 5 and d not in HOLIDAYS:
            out.append(d)
    return sorted(out)


# -- scoring at the windows repositioning actually asks for -------------------

REPOSITION_EVERY_S = 120.0  # 4 ticks x 30 s
HORIZON_S = 900.0


def ticks(start_s: float = config.WARMUP_SECONDS,
          end_s: float = config.SIM_END_SECONDS - HORIZON_S) -> np.ndarray:
    return np.arange(start_s, end_s + 1e-9, REPOSITION_EVERY_S)


def realised_windows(requests, Z: int, tick_s: np.ndarray, horizon_s=HORIZON_S) -> np.ndarray:
    """Actual requests per zone in [t, t+H) for every tick. (n_ticks, Z)."""
    by_zone = [[] for _ in range(Z)]
    for r in requests:
        by_zone[int(r.origin)].append(r.request_time)
    out = np.zeros((len(tick_s), Z))
    for z in range(Z):
        ts = np.sort(np.asarray(by_zone[z]))
        out[:, z] = np.searchsorted(ts, tick_s + horizon_s, "left") - np.searchsorted(ts, tick_s, "left")
    return out


def window_preds(fc, tick_s: np.ndarray, horizon_s=HORIZON_S) -> np.ndarray:
    return np.stack([fc.expected(float(t), horizon_s) for t in tick_s])


def window_metrics(pred: np.ndarray, act: np.ndarray) -> dict:
    """Level-sensitive and shape-only error. Repositioning normalises demand to
    shares of the idle fleet, so `share_misallocated` (as in forecast.score) is
    the error that can actually move a car."""
    p_share = pred / np.maximum(pred.sum(axis=1, keepdims=True), 1e-12)
    a_share = act / np.maximum(act.sum(axis=1, keepdims=True), 1e-12)
    return {
        "mae": float(np.abs(pred - act).mean()),
        "rmse": float(np.sqrt(((pred - act) ** 2).mean())),
        "share_misallocated": float(np.abs(pred - act).sum() / act.sum() / 2),
        "shape_misallocated": float(np.abs(p_share - a_share).sum(axis=1).mean() / 2),
    }


def hist_binned(profile_96xZ: np.ndarray, name="historical-average") -> F.BinnedForecast:
    """A (96, Z) bucket profile as fleetsim's 5-minute BinnedForecast."""
    per_bin = np.repeat(profile_96xZ.T / 3.0, 3, axis=1)  # (Z, 288)
    return F.BinnedForecast(name, per_bin)
