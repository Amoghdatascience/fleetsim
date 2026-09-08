"""Holdout validation for the travel-time matrix.

The matrix is fit on weeks 1-3 and tested here on week 4, which it has never
seen. This is a fidelity check on the world model only -- it says nothing about
dispatch policy quality, which is measured inside the simulator by comparing
policies against each other.

KS p-values are deliberately not reported. At n in the hundreds of thousands
any trivial difference gives p ~ 0, so the test rejects everything and says
nothing. The KS *statistic* (max CDF gap) and Wasserstein distance (in minutes,
interpretable) are the useful numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from fleetsim.world.travel_time import LEVEL_NAMES, TravelTimeMatrix


@dataclass
class Scores:
    name: str
    n: int
    median_abs_error_min: float
    mean_abs_error_min: float
    median_signed_error_min: float
    ks_statistic: float
    wasserstein_min: float
    within_2min_pct: float
    within_5min_pct: float

    @staticmethod
    def compute(name: str, actual_s: np.ndarray, predicted_s: np.ndarray) -> "Scores":
        err_min = (predicted_s - actual_s) / 60.0
        abs_err = np.abs(err_min)
        return Scores(
            name=name,
            n=len(actual_s),
            median_abs_error_min=float(np.median(abs_err)),
            mean_abs_error_min=float(abs_err.mean()),
            median_signed_error_min=float(np.median(err_min)),
            ks_statistic=float(stats.ks_2samp(actual_s, predicted_s).statistic),
            wasserstein_min=float(
                stats.wasserstein_distance(actual_s / 60.0, predicted_s / 60.0)
            ),
            within_2min_pct=float(100 * (abs_err <= 2).mean()),
            within_5min_pct=float(100 * (abs_err <= 5).mean()),
        )


def predict(matrix: TravelTimeMatrix, df: pd.DataFrame) -> np.ndarray:
    """Vectorised matrix lookup for every row. Returns seconds."""
    oi = np.array([matrix.idx(z) for z in df["PULocationID"].to_numpy()])
    di = np.array([matrix.idx(z) for z in df["DOLocationID"].to_numpy()])
    hi = df["hour"].to_numpy().astype(int)
    return matrix.seconds[oi, di, hi]


def provenance(matrix: TravelTimeMatrix, df: pd.DataFrame) -> np.ndarray:
    oi = np.array([matrix.idx(z) for z in df["PULocationID"].to_numpy()])
    di = np.array([matrix.idx(z) for z in df["DOLocationID"].to_numpy()])
    hi = df["hour"].to_numpy().astype(int)
    return matrix.level[oi, di, hi]


def evaluate(
    matrix: TravelTimeMatrix, df_holdout: pd.DataFrame, df_train: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Score the matrix against baselines, and break results down by provenance."""
    usable = df_holdout[
        df_holdout["PULocationID"].isin(matrix.zone_ids)
        & df_holdout["DOLocationID"].isin(matrix.zone_ids)
    ]
    actual = usable["trip_time"].to_numpy().astype(float)
    pred = predict(matrix, usable).astype(float)

    # Baselines the matrix has to beat to justify existing.
    global_median = float(df_train["trip_time"].median())
    flat = np.full_like(actual, global_median)

    hourly = df_train.groupby("hour")["trip_time"].median()
    hour_only = usable["hour"].map(hourly).to_numpy().astype(float)

    results = [
        Scores.compute("travel-time matrix", actual, pred),
        Scores.compute("baseline: hour-of-day median", actual, hour_only),
        Scores.compute("baseline: global median", actual, flat),
    ]
    summary = pd.DataFrame([r.__dict__ for r in results]).set_index("name")

    # Does the fallback hierarchy actually order by quality?
    lv = provenance(matrix, usable)
    rows = []
    for level in sorted(set(int(x) for x in lv)):
        mask = lv == level
        rows.append(
            {
                "level": level,
                "source": LEVEL_NAMES[level],
                "trips": int(mask.sum()),
                "share_%": round(100 * mask.mean(), 1),
                "median_abs_err_min": round(
                    float(np.median(np.abs(pred[mask] - actual[mask]) / 60)), 2
                ),
                "within_5min_%": round(
                    float(100 * (np.abs(pred[mask] - actual[mask]) / 60 <= 5).mean()), 1
                ),
            }
        )
    by_level = pd.DataFrame(rows)

    detail = {
        "actual": actual,
        "predicted": pred,
        "flat": flat,
        "level": lv,
        "hour": usable["hour"].to_numpy(),
        "n_dropped_unknown_zone": int(len(df_holdout) - len(usable)),
    }
    return summary, by_level, detail
