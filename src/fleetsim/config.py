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

# --- Simulation ------------------------------------------------------------

FLEET_SIZE = 3000
SIM_SEED = 20240603

# A simulated day runs 00:00-24:00. Metrics are discarded before the warm-up
# ends: the fleet starts in a placed-not-earned distribution, and counting from
# t=0 measures that artefact rather than the policy.
SIM_START_SECONDS = 0.0
SIM_END_SECONDS = 24 * 3600.0
WARMUP_SECONDS = 3600.0

# A rider unassigned this long gives up and is counted unserved. Abandonment is
# about waiting for an *assignment*: once a vehicle is dispatched the rider
# waits for it, so recorded wait can exceed this.
ABANDON_AFTER_SECONDS = 900.0

# Requests arriving in the final ABANDON_AFTER_SECONDS are simulated but not
# counted, so every counted request has time to resolve one way or the other.

# --- Charging --------------------------------------------------------------
# State of charge is tracked as remaining range in miles, which depletes 1:1
# with every mile driven -- revenue, pickup deadhead and repositioning alike.

BATTERY_RANGE_MILES = 250.0
CHARGE_MILES_PER_MINUTE = 6.0  # ~30 min for 180 miles, Supercharger-like
CHARGE_TARGET_FRACTION = 0.85  # charging sessions stop here, not at 100%

# A vehicle below this cannot be dispatched to a rider: it must charge. The
# reserve covers the drive to a charger from anywhere in the borough.
MIN_DISPATCH_RANGE_MILES = 20.0

N_CHARGING_ZONES = 10
CHARGERS_PER_ZONE = 12

# Baseline policy: charge when below this fraction of full.
NAIVE_CHARGE_THRESHOLD = 0.20

# Vehicles start with a spread of charge rather than all full. A fleet that
# begins uniformly full spends the first simulated day with charging inactive,
# which measures the initial condition rather than the policy.
INITIAL_SOC_RANGE = (0.30, 1.00)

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
