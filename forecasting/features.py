"""Feature builder shared by training and forecasting.

Adapted from taxi-demand-forecasting's `forecast/features.py`
(github.com/Amoghdatascience/taxi-demand-forecasting): same structure -- one
function reads a (time, zone) demand matrix and builds every feature for a set
of target positions -- re-cut for 15-minute buckets, 67 Manhattan zones, 2024
holidays and no weather.

The one structural change: **every lag starts 2 buckets back.** At a 15-minute
boundary s the simulator needs forecasts for the bucket starting at s (b) and
the next one (b+1). For b+1 the most recent complete bucket is b-1, i.e. lag 2.
Making lag 2 the floor for every feature lets one model serve both, and it has
a useful consequence: the forecast for bucket j depends only on data through
j-2, so it is the same number whether issued at the start of j or of j-1.

Leakage rule, enforced by tests/test_forecasting.py: a feature for target
position t reads history[t - lag] only for lag >= MIN_LAG.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from forecasting import BUCKETS_PER_DAY, HOLIDAYS

B = BUCKETS_PER_DAY
MIN_LAG = 2

SHORT_LAGS = list(range(MIN_LAG, 9))                      # 30 min .. 2 h
DAILY_LAGS = [B * d for d in (1, 2, 3, 4, 5, 6, 7, 14, 21, 28)]  # same bucket, earlier days
EXTRA_LAGS = [B - 1, B + 1, 7 * B - 1, 7 * B + 1]           # around yesterday / last week
ALL_LAGS = sorted(set(SHORT_LAGS + DAILY_LAGS + EXTRA_LAGS))
ROLL_WIDTHS = (4, 16, B, 7 * B)                             # 1 h, 4 h, 1 day, 1 week

CATEGORICAL = ["zone"]
MIN_HISTORY = 7 * B  # first target position used for training


def _lag(history: np.ndarray, target_idx: np.ndarray, lag: int) -> np.ndarray:
    """history[t - lag] for every target t, NaN where that is before the start."""
    assert lag >= MIN_LAG
    src = target_idx - lag
    out = np.full((len(target_idx), history.shape[1]), np.nan)
    ok = src >= 0
    out[ok] = history[src[ok]]
    return out


def _window_stats(csum, csum_sq, target_idx, width):
    """Mean and std of the `width` buckets ending at t - MIN_LAG (inclusive)."""
    end = target_idx - MIN_LAG + 1        # exclusive end in cumsum coordinates
    start = end - width
    ok = start >= 0
    mean = np.full((len(target_idx), csum.shape[1]), np.nan)
    std = np.full_like(mean, np.nan)
    s = csum[end[ok]] - csum[start[ok]]
    sq = csum_sq[end[ok]] - csum_sq[start[ok]]
    mean[ok] = s / width
    std[ok] = np.sqrt(np.maximum(sq / width - mean[ok] ** 2, 0))
    return mean, std


def build_features(history: np.ndarray, target_idx, target_times) -> pd.DataFrame:
    """Long format: one row per (target bucket, zone), target-major.

    history      (n_buckets, Z) demand in matrix zone order. Rows at or after
                 t - 1 are never read for target t, so they may hold anything.
    target_idx   positions in `history` being forecast
    target_times bucket start timestamps of those targets
    """
    history = np.asarray(history, dtype=float)
    target_idx = np.asarray(target_idx, dtype=int)
    target_times = pd.DatetimeIndex(target_times)
    n_t, Z = len(target_idx), history.shape[1]

    cols: dict[str, np.ndarray] = {}
    lags = {lag: _lag(history, target_idx, lag) for lag in ALL_LAGS}
    for lag in ALL_LAGS:
        cols[f"lag_{lag}"] = lags[lag]

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN early rows -> NaN
        cols["same_bucket_mean_7d"] = np.nanmean(
            np.stack([lags[B * d] for d in range(1, 8)]), axis=0)
        cols["same_bucket_mean_4w"] = np.nanmean(
            np.stack([lags[B * 7 * w] for w in range(1, 5)]), axis=0)

    # Prefix sums over the history; the windows below never extend past t - 2.
    csum = np.vstack([np.zeros((1, Z)), np.cumsum(np.nan_to_num(history), axis=0)])
    csum_sq = np.vstack([np.zeros((1, Z)), np.cumsum(np.nan_to_num(history) ** 2, axis=0)])
    for width in ROLL_WIDTHS:
        mean, std = _window_stats(csum, csum_sq, target_idx, width)
        cols[f"roll_mean_{width}"] = mean
        if width in (16, B):
            cols[f"roll_std_{width}"] = std

    # Momentum: is today running above or below yesterday at this time?
    yday_same = _lag(history, target_idx, B + MIN_LAG)
    cols["diff_2_98"] = lags[MIN_LAG] - yday_same
    cols["ratio_2_98"] = (lags[MIN_LAG] + 1) / (yday_same + 1)
    # Yesterday's change from this bucket's predecessor into this bucket.
    cols["yday_step"] = lags[B] - lags[B + 1]

    frame = pd.DataFrame({name: arr.reshape(-1) for name, arr in cols.items()})

    bod = (target_times.hour * 4 + target_times.minute // 15).to_numpy()
    dows = target_times.day_of_week.to_numpy()
    hours = target_times.hour.to_numpy()
    frame["bucket_of_day"] = np.repeat(bod, Z)
    frame["hour"] = np.repeat(hours, Z)
    frame["dow"] = np.repeat(dows, Z)
    frame["is_weekend"] = np.repeat((dows >= 5).astype(int), Z)
    frame["peak"] = np.repeat(
        (((hours >= 16) & (hours <= 20)) | ((dows < 5) & (hours >= 6) & (hours <= 10))).astype(int), Z)
    frame["holiday"] = np.repeat(
        np.array([d in HOLIDAYS for d in target_times.date], dtype=int), Z)
    frame["zone"] = pd.Categorical(np.tile(np.arange(Z), n_t), categories=range(Z))
    return frame


def frame_for(demand: np.ndarray, times: pd.DatetimeIndex, target_idx) -> tuple:
    """Features, targets and per-row (time, zone index) for the given positions."""
    target_idx = np.asarray(target_idx, dtype=int)
    X = build_features(demand, target_idx, times[target_idx])
    y = demand[target_idx].reshape(-1)
    Z = demand.shape[1]
    t = np.repeat(times[target_idx].to_numpy(), Z)
    z = np.tile(np.arange(Z), len(target_idx))
    return X, y, t, z


def positions(times: pd.DatetimeIndex, start, end) -> np.ndarray:
    """Positions of buckets with start <= time < end (dates or timestamps)."""
    t = times
    m = (t >= pd.Timestamp(start)) & (t < pd.Timestamp(end))
    return np.flatnonzero(m)
