"""Raw TLC parquet -> cached Manhattan weekday slice.

The slice is written once to a fixed path with a content hash. Everything
downstream reads that file, so a silent change to the input shows up as a hash
mismatch rather than as an unexplained shift in results.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import pandas as pd
import pyarrow.parquet as pq

from fleetsim import config


@dataclass
class FilterStage:
    name: str
    rows_after: int
    dropped: int
    note: str = ""


@dataclass
class PrepareReport:
    stages: list[FilterStage] = field(default_factory=list)
    excluded_days: list[str] = field(default_factory=list)

    def add(self, name: str, before: int, after: int, note: str = "") -> None:
        self.stages.append(FilterStage(name, after, before - after, note))

    def to_frame(self) -> pd.DataFrame:
        rows = [
            {
                "stage": s.name,
                "rows_after": s.rows_after,
                "dropped": s.dropped,
                "pct_dropped": 100.0 * s.dropped / (s.rows_after + s.dropped)
                if (s.rows_after + s.dropped)
                else 0.0,
                "note": s.note,
            }
            for s in self.stages
        ]
        return pd.DataFrame(rows)


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(zone_ids: list[int]) -> pd.DataFrame:
    """Read only the needed columns, pushing the borough filter into the scan."""
    table = pq.read_table(
        config.TRIPS_PARQUET,
        columns=config.COLUMNS_NEEDED,
        filters=[
            ("PULocationID", "in", zone_ids),
            ("DOLocationID", "in", zone_ids),
        ],
    )
    return table.to_pandas()


def prepare(verbose: bool = True) -> tuple[pd.DataFrame, PrepareReport]:
    config.ensure_dirs()
    zone_ids = config.manhattan_zone_ids()
    report = PrepareReport()

    total_rows = pq.ParquetFile(config.TRIPS_PARQUET).metadata.num_rows
    df = load_raw(zone_ids)
    report.add(
        "manhattan origin+destination",
        total_rows,
        len(df),
        f"{len(zone_ids)} zones",
    )

    # Derived time columns, computed once.
    df["date"] = df["request_datetime"].dt.date
    df["dow"] = df["request_datetime"].dt.dayofweek  # Monday=0
    df["hour"] = df["request_datetime"].dt.hour
    df["day"] = df["request_datetime"].dt.day

    before = len(df)
    df = df[df["request_datetime"].dt.month == config.MONTH[1]]
    report.add("within target month", before, len(df), "drops spillover rows")

    before = len(df)
    df = df[df["dow"] < 5]
    report.add("weekdays only", before, len(df), "Mon-Fri")

    before = len(df)
    df = df[~df["date"].isin(config.EXCLUDED_DATES)]
    report.add("named exclusions", before, len(df), "Juneteenth")

    # --- validity -----------------------------------------------------------
    # on_scene_datetime is deliberately NOT required: Lyft omits it. Requiring
    # it would drop ~24% of demand and quietly make this an Uber-only slice.
    before = len(df)
    df = df.dropna(subset=["request_datetime", "pickup_datetime", "dropoff_datetime"])
    report.add("has trip timestamps", before, len(df), "on_scene not required")

    before = len(df)
    ordered = (df["request_datetime"] <= df["pickup_datetime"]) & (
        df["pickup_datetime"] < df["dropoff_datetime"]
    )
    # Where on_scene is present it must fall between request and pickup.
    has_scene = df["on_scene_datetime"].notna()
    scene_ok = ~has_scene | (
        (df["request_datetime"] <= df["on_scene_datetime"])
        & (df["on_scene_datetime"] <= df["pickup_datetime"])
    )
    df = df[ordered & scene_ok]
    report.add("timestamps ordered", before, len(df), "request<=scene<=pickup<drop")

    before = len(df)
    df = df[
        df["trip_time"].between(config.MIN_TRIP_SECONDS, config.MAX_TRIP_SECONDS)
    ]
    report.add(
        "trip duration in range",
        before,
        len(df),
        f"{config.MIN_TRIP_SECONDS}s-{config.MAX_TRIP_SECONDS}s",
    )

    before = len(df)
    df = df[df["trip_miles"].between(config.MIN_TRIP_MILES, config.MAX_TRIP_MILES)]
    report.add("trip miles in range", before, len(df))

    # Observed rider wait: ground truth for the KPI the dispatch policy
    # optimizes. Only available for operators that report on_scene.
    df["wait_seconds"] = (
        df["on_scene_datetime"] - df["request_datetime"]
    ).dt.total_seconds()
    df["has_observed_wait"] = (
        df["hvfhs_license_num"].isin(config.WAIT_GROUND_TRUTH_OPERATORS)
        & df["wait_seconds"].between(0, config.MAX_WAIT_SECONDS)
    )
    # An implausible wait invalidates the wait field, not the whole trip: the
    # row still carries usable demand and duration.
    df.loc[~df["has_observed_wait"], "wait_seconds"] = pd.NA
    report.add(
        "observed wait available",
        len(df),
        len(df),
        f"{df['has_observed_wait'].sum():,} rows carry ground-truth wait",
    )

    # --- volume outlier days ------------------------------------------------
    counts = df.groupby("date").size()
    median = counts.median()
    lo = median * (1 - config.VOLUME_OUTLIER_TOLERANCE)
    hi = median * (1 + config.VOLUME_OUTLIER_TOLERANCE)
    outliers = counts[(counts < lo) | (counts > hi)]
    report.excluded_days = [str(d) for d in outliers.index]

    before = len(df)
    df = df[~df["date"].isin(set(outliers.index))]
    report.add(
        "volume outlier days",
        before,
        len(df),
        f"median={int(median):,}/day, dropped {len(outliers)} day(s)",
    )

    # --- split --------------------------------------------------------------
    df["split"] = "unused"
    df.loc[df["day"].isin(config.TRAIN_DAYS), "split"] = "train"
    df.loc[df["day"].isin(config.HOLDOUT_DAYS), "split"] = "holdout"

    df = df.sort_values("request_datetime").reset_index(drop=True)

    if verbose:
        print(report.to_frame().to_string(index=False))
        ops = (
            df.groupby("hvfhs_license_num")
            .agg(trips=("hvfhs_license_num", "size"),
                 with_wait=("has_observed_wait", "sum"))
        )
        ops.index = [config.OPERATOR_NAMES.get(i, i) for i in ops.index]
        ops["share_%"] = (100 * ops["trips"] / len(df)).round(1)
        print(f"\noperator mix:\n{ops.to_string()}")
        print(f"\nexcluded outlier days: {report.excluded_days or 'none'}")
        print(f"\nsplit sizes:\n{df['split'].value_counts().to_string()}")

    return df, report


def write_slice(df: pd.DataFrame, report: PrepareReport) -> dict:
    df.to_parquet(config.SLICE_PARQUET, index=False)
    digest = _sha256(config.SLICE_PARQUET)

    manifest = {
        "source": config.TRIPS_PARQUET.name,
        "rows": int(len(df)),
        "sha256": digest,
        "borough": config.BOROUGH,
        "train_days": list(config.TRAIN_DAYS),
        "holdout_days": list(config.HOLDOUT_DAYS),
        "excluded_dates": [str(d) for d in sorted(config.EXCLUDED_DATES)],
        "excluded_outlier_days": report.excluded_days,
        "split_counts": df["split"].value_counts().to_dict(),
        "operator_counts": {
            config.OPERATOR_NAMES.get(k, k): int(v)
            for k, v in df["hvfhs_license_num"].value_counts().items()
        },
        "rows_with_observed_wait": int(df["has_observed_wait"].sum()),
        "date_range": [str(df["date"].min()), str(df["date"].max())],
        "stages": report.to_frame().to_dict(orient="records"),
    }
    config.SLICE_MANIFEST.write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def load_slice() -> pd.DataFrame:
    """Read the cached slice, verifying it matches the manifest hash."""
    if not config.SLICE_PARQUET.exists():
        raise FileNotFoundError(
            f"{config.SLICE_PARQUET} missing - run scripts/01_prepare_data.py"
        )
    manifest = json.loads(config.SLICE_MANIFEST.read_text())
    digest = _sha256(config.SLICE_PARQUET)
    if digest != manifest["sha256"]:
        raise RuntimeError(
            "cached slice hash mismatch - the input changed under you.\n"
            f"  manifest: {manifest['sha256']}\n  actual:   {digest}"
        )
    return pd.read_parquet(config.SLICE_PARQUET)
