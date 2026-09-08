"""Paths and constants. Every decision from CLAUDE.md that is a number lives here."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
CACHE = DATA / "cache"
ARTIFACTS = DATA / "artifacts"
FIGURES = ROOT / "figures"

TRIPS_PARQUET = RAW / "fhvhv_tripdata_2024-06.parquet"
ZONE_LOOKUP_CSV = RAW / "taxi_zone_lookup.csv"

# Cached development slice. Profiling numbers are meaningless if this moves,
# so the pipeline writes a hash alongside it.
SLICE_PARQUET = CACHE / "manhattan_weekday_2024-06.parquet"
SLICE_MANIFEST = CACHE / "manhattan_weekday_2024-06.manifest.json"

TRAVEL_TIME_NPZ = ARTIFACTS / "travel_time_matrix.npz"

# --- Scope -----------------------------------------------------------------

BOROUGH = "Manhattan"
MONTH = (2024, 6)

# Weeks 1-3 fit the travel-time matrix and the demand forecast; week 4 is held
# out and the simulator never sees it during fitting.
TRAIN_DAYS = range(1, 22)   # June 1-21
HOLDOUT_DAYS = range(22, 31)  # June 22-30

# Juneteenth. Atypical demand, excluded from both splits.
EXCLUDED_DATES: frozenset[dt.date] = frozenset({dt.date(2024, 6, 19)})

# Any day whose trip count deviates from the weekday median by more than this
# fraction is dropped as an outlier (weather events, incidents).
VOLUME_OUTLIER_TOLERANCE = 0.25

# --- Trip validity ---------------------------------------------------------
# TLC records contain impossible rows. These bounds drop them without being so
# tight that they reshape the duration distribution we later validate against.

MIN_TRIP_SECONDS = 60
MAX_TRIP_SECONDS = 3 * 3600
MIN_TRIP_MILES = 0.1
MAX_TRIP_MILES = 100.0
MAX_WAIT_SECONDS = 3600  # request -> on_scene

# --- Operators -------------------------------------------------------------
# Lyft (HV0005) reports on_scene_datetime on 0.3% of Manhattan trips; Uber
# (HV0003) reports it on 100%. Dropping null on_scene therefore silently makes
# the slice Uber-only. Instead: every operator contributes demand and trip
# durations, and rows are tagged with whether they can supply observed wait.
OPERATOR_NAMES = {
    "HV0002": "Juno",
    "HV0003": "Uber",
    "HV0004": "Via",
    "HV0005": "Lyft",
}
WAIT_GROUND_TRUTH_OPERATORS = frozenset({"HV0003"})

# --- Travel-time matrix ----------------------------------------------------

HOURS = 24
# A (origin, destination, hour) cell needs at least this many observations
# before its own median is trusted; otherwise it falls back up the hierarchy.
MIN_CELL_OBSERVATIONS = 5

COLUMNS_NEEDED = [
    "hvfhs_license_num",
    "request_datetime",
    "on_scene_datetime",
    "pickup_datetime",
    "dropoff_datetime",
    "PULocationID",
    "DOLocationID",
    "trip_miles",
    "trip_time",
]


def manhattan_zone_ids() -> list[int]:
    """Zone IDs for the target borough, read from the lookup rather than hardcoded."""
    lookup = pd.read_csv(ZONE_LOOKUP_CSV)
    return sorted(lookup.loc[lookup["Borough"] == BOROUGH, "LocationID"].tolist())


def ensure_dirs() -> None:
    for d in (RAW, CACHE, ARTIFACTS, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
