"""The travel-time matrix: M[origin][destination][hour] -> seconds.

This is the entire world model. Every ETA, deadhead leg and trip duration in
the simulation is a lookup here, so it is fit on the training split and
validated against the holdout before anything is built on top of it.

Cells are filled by a fallback hierarchy, and the level used for each cell is
recorded so thin coverage is visible rather than silently imputed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fleetsim import config

# Provenance levels, most to least trusted.
#
# There is deliberately no distance-derived level. Trip miles and trip time come
# from the same rows, so any pair with enough observations to estimate distance
# also has enough to take its duration median directly -- a distance level could
# never fire. Distance only helps for pairs with no observations at all, and
# without coordinates there is no distance for those either.
LEVEL_PAIR_HOUR = 0  # median of this (origin, destination, hour)
LEVEL_PAIR_SCALED = 1  # median of this pair, any hour, scaled by hourly congestion
LEVEL_GLOBAL = 2  # global median duration (diagonal-aware), scaled by hour
LEVEL_NAMES = {
    LEVEL_PAIR_HOUR: "pair+hour",
    LEVEL_PAIR_SCALED: "pair, hour-scaled",
    LEVEL_GLOBAL: "global fallback",
}


@dataclass
class TravelTimeMatrix:
    zone_ids: np.ndarray  # shape (Z,), sorted zone LocationIDs
    seconds: np.ndarray  # shape (Z, Z, 24), float32
    level: np.ndarray  # shape (Z, Z, 24), uint8 provenance
    hourly_congestion: np.ndarray  # shape (24,), multiplier vs all-day median
    miles: np.ndarray  # shape (Z, Z), float32 -- distance does not vary by hour

    def __post_init__(self) -> None:
        self._index = {int(z): i for i, z in enumerate(self.zone_ids)}

    @property
    def n_zones(self) -> int:
        return len(self.zone_ids)

    def idx(self, zone_id: int) -> int:
        return self._index[int(zone_id)]

    def lookup(self, origin: int, dest: int, hour: int) -> float:
        """Travel time in seconds. Scalar path, for readability not speed."""
        return float(self.seconds[self._index[origin], self._index[dest], hour])

    def travel_s(self, oi: int, di: int, hour: int) -> float:
        """Travel time by matrix index. The simulator uses this everywhere:
        translating zone IDs to indices per lookup cost 281M dict calls and 38%
        of runtime before indices became the native representation."""
        return float(self.seconds[oi, di, hour])

    def dist_mi(self, oi: int, di: int) -> float:
        return float(self.miles[oi, di])

    def distance(self, origin: int, dest: int) -> float:
        """Trip distance in miles. Deadhead miles is a headline KPI, and the
        duration matrix alone cannot produce it."""
        return float(self.miles[self._index[origin], self._index[dest]])

    def coverage(self) -> pd.DataFrame:
        total = self.level.size
        rows = []
        for lvl, name in LEVEL_NAMES.items():
            n = int((self.level == lvl).sum())
            rows.append({"level": lvl, "source": name, "cells": n,
                         "pct": round(100 * n / total, 2)})
        return pd.DataFrame(rows)

    def save(self, path=None) -> None:
        path = path or config.TRAVEL_TIME_NPZ
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            zone_ids=self.zone_ids,
            seconds=self.seconds,
            level=self.level,
            hourly_congestion=self.hourly_congestion,
            miles=self.miles,
        )

    @classmethod
    def load(cls, path=None) -> "TravelTimeMatrix":
        path = path or config.TRAVEL_TIME_NPZ
        z = np.load(path)
        return cls(
            z["zone_ids"], z["seconds"], z["level"], z["hourly_congestion"], z["miles"]
        )


def _hourly_congestion(df: pd.DataFrame) -> np.ndarray:
    """Seconds-per-mile by hour, normalised against the all-day median.

    Captures 'the same journey takes longer at 5pm' without needing a traffic
    model, and lets a pair's all-hours median be projected onto a given hour.
    """
    sec_per_mile = df["trip_time"] / df["trip_miles"]
    by_hour = sec_per_mile.groupby(df["hour"]).median()
    overall = float(sec_per_mile.median())
    factors = np.ones(config.HOURS, dtype=np.float32)
    for h, v in by_hour.items():
        factors[int(h)] = float(v) / overall
    return factors


def build(df_train: pd.DataFrame, verbose: bool = True) -> TravelTimeMatrix:
    # A zone may appear only as a destination, so the axis is the union.
    zone_ids = np.array(
        sorted(
            set(df_train["PULocationID"].unique())
            | set(df_train["DOLocationID"].unique())
        ),
        dtype=np.int32,
    )
    z_index = {int(z): i for i, z in enumerate(zone_ids)}
    Z = len(zone_ids)

    congestion = _hourly_congestion(df_train)
    global_median = float(df_train["trip_time"].median())

    seconds = np.zeros((Z, Z, config.HOURS), dtype=np.float32)
    level = np.full((Z, Z, config.HOURS), LEVEL_GLOBAL, dtype=np.uint8)

    # Level 2 baseline: global median, projected onto each hour. Same-zone
    # cells get their own baseline -- an intra-zone hop is nothing like the
    # median Manhattan trip, and using the all-pairs median inflates the
    # diagonal, which carries 3.6% of demand and is heavily used in dense zones.
    same_zone = df_train["PULocationID"] == df_train["DOLocationID"]
    diag_median = (
        float(df_train.loc[same_zone, "trip_time"].median())
        if same_zone.any()
        else global_median
    )
    seconds[:, :, :] = (global_median * congestion)[None, None, :]
    diag = np.arange(Z)
    seconds[diag, diag, :] = (diag_median * congestion)[None, :]

    # Level 1: pair median duration (any hour), projected onto each hour.
    pair = df_train.groupby(["PULocationID", "DOLocationID"])["trip_time"].agg(
        ["median", "size"]
    )
    pair = pair[pair["size"] >= config.MIN_CELL_OBSERVATIONS]
    if len(pair):
        oi = np.array([z_index[o] for o, _ in pair.index])
        di = np.array([z_index[d] for _, d in pair.index])
        est = pair["median"].to_numpy()[:, None] * congestion[None, :]
        seconds[oi, di, :] = est.astype(np.float32)
        level[oi, di, :] = LEVEL_PAIR_SCALED

    # Level 0: the cell's own median, where there are enough observations.
    cell = df_train.groupby(["PULocationID", "DOLocationID", "hour"])["trip_time"].agg(
        ["median", "size"]
    )
    cell = cell[cell["size"] >= config.MIN_CELL_OBSERVATIONS]
    if len(cell):
        oi = np.array([z_index[o] for o, _, _ in cell.index])
        di = np.array([z_index[d] for _, d, _ in cell.index])
        hi = np.array([h for _, _, h in cell.index])
        seconds[oi, di, hi] = cell["median"].to_numpy().astype(np.float32)
        level[oi, di, hi] = LEVEL_PAIR_HOUR

    # A journey can never take less than a minute in this world; the diagonal
    # is real (same-zone trips still take time) and comes from the data.
    np.clip(seconds, config.MIN_TRIP_SECONDS, config.MAX_TRIP_SECONDS, out=seconds)

    # Distance, on the same fallback logic but without the hour dimension.
    global_miles = float(df_train["trip_miles"].median())
    diag_miles = (
        float(df_train.loc[same_zone, "trip_miles"].median())
        if same_zone.any()
        else global_miles
    )
    miles = np.full((Z, Z), global_miles, dtype=np.float32)
    miles[diag, diag] = diag_miles
    pair_mi = df_train.groupby(["PULocationID", "DOLocationID"])["trip_miles"].agg(
        ["median", "size"]
    )
    pair_mi = pair_mi[pair_mi["size"] >= config.MIN_CELL_OBSERVATIONS]
    if len(pair_mi):
        oi = np.array([z_index[o] for o, _ in pair_mi.index])
        di = np.array([z_index[d] for _, d in pair_mi.index])
        miles[oi, di] = pair_mi["median"].to_numpy().astype(np.float32)

    m = TravelTimeMatrix(zone_ids, seconds, level, congestion, miles)

    if verbose:
        print(f"zones: {Z}   cells: {seconds.size:,}   "
              f"size: {seconds.nbytes / 1e6:.1f} MB")
        print(f"\ncell provenance:\n{m.coverage().to_string(index=False)}")
        hi = congestion.max()
        peak_hours = [h for h in range(config.HOURS) if congestion[h] >= hi - 0.01]
        trough = int(np.argmin(congestion))
        print(f"\nhourly congestion: busiest {peak_hours[0]:02d}:00-{peak_hours[-1]:02d}:00 "
              f"({hi:.2f}x), quietest {trough:02d}:00 ({congestion[trough]:.2f}x)")
        print(f"distance: median pair {np.median(miles):.2f} mi, "
              f"same-zone {diag_miles:.2f} mi")
        diag = seconds[np.arange(Z), np.arange(Z), :]
        print(f"diagonal (same-zone trips): median "
              f"{np.median(diag) / 60:.1f} min, min {diag.min() / 60:.1f}, "
              f"max {diag.max() / 60:.1f}")

    return m
