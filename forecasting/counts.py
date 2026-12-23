"""Requests per (zone, 15-minute bucket), counted the way fleetsim counts them.

    uv run python -m forecasting.counts

Demand time is `request_datetime` -- the instant the simulator injects a
request -- not pickup time. Trips are kept only where fleetsim keeps them: the
validity filters below mirror `fleetsim.data.prepare.prepare` line for line,
and `tests/test_forecasting.py` asserts the result reproduces the slice's
counts exactly on every day the slice covers.

What is deliberately *not* mirrored: prepare's weekday, Juneteenth and
June-only filters. Those choose which days to *simulate*; the forecaster needs
a continuous series so a lag of one day always means the previous calendar
day. Calendar features carry day of week and holidays instead.

Missing (zone, bucket) rows are filled with 0: no request is a count of zero,
and dropping those rows would shift every lag feature.
"""

from __future__ import annotations

import json
import time

import duckdb
import numpy as np
import pandas as pd

from fleetsim import config
from forecasting import BUCKET_SECONDS, BUCKETS_PER_DAY, WINDOW_END, WINDOW_START
from forecasting.download import raw_trip_files
from forecasting.zones import ZoneMap

TABLE_PARQUET = config.CACHE / "demand_15min.parquet"  # git-ignored
TABLE_LOG = config.CACHE / "demand_15min.log.json"


def count_sql(files: list[str], zone_ids: list[int]) -> str:
    files_sql = ", ".join(f"'{f}'" for f in files)
    zones_sql = ", ".join(str(int(z)) for z in zone_ids)
    return f"""
    SELECT PULocationID AS zone,
           time_bucket(INTERVAL '{BUCKET_SECONDS} seconds', request_datetime,
                       TIMESTAMP '2000-01-01') AS bucket_start,
           count(*) AS trips
    FROM read_parquet([{files_sql}], union_by_name = true)
    WHERE PULocationID IN ({zones_sql})
      AND DOLocationID IN ({zones_sql})
      AND request_datetime >= TIMESTAMP '{WINDOW_START}'
      AND request_datetime <  TIMESTAMP '{WINDOW_END}'
      AND request_datetime IS NOT NULL
      AND pickup_datetime IS NOT NULL
      AND dropoff_datetime IS NOT NULL
      AND request_datetime <= pickup_datetime
      AND pickup_datetime < dropoff_datetime
      AND (on_scene_datetime IS NULL
           OR (request_datetime <= on_scene_datetime
               AND on_scene_datetime <= pickup_datetime))
      AND trip_time BETWEEN {config.MIN_TRIP_SECONDS} AND {config.MAX_TRIP_SECONDS}
      AND trip_miles BETWEEN {config.MIN_TRIP_MILES} AND {config.MAX_TRIP_MILES}
    GROUP BY 1, 2
    """


def build_table(zmap: ZoneMap | None = None) -> pd.DataFrame:
    zmap = zmap or ZoneMap.from_world()
    files = [str(p) for p in raw_trip_files()]
    if len(files) != 3:
        raise FileNotFoundError("need 3 raw files; run python -m forecasting.download")
    # Filter on fleetsim's borough list (69 IDs, as prepare does), then keep the
    # 67 the matrix knows. The two dropped islands have no trips at all.
    counted = duckdb.sql(count_sql(files, config.manhattan_zone_ids())).df()
    stray = set(counted["zone"]) - set(zmap.zone_ids)
    if stray:
        raise ValueError(f"trips in zones the matrix lacks: {sorted(stray)}")

    buckets = pd.date_range(
        pd.Timestamp(WINDOW_START), pd.Timestamp(WINDOW_END),
        freq=f"{BUCKET_SECONDS}s", inclusive="left",
    )
    full = pd.MultiIndex.from_product([list(zmap.zone_ids), buckets],
                                      names=["zone", "bucket_start"])
    table = (
        counted.set_index(["zone", "bucket_start"])["trips"]
        .reindex(full, fill_value=0)
        .astype(np.int32)
        .reset_index()
    )
    return table


def to_matrix(table: pd.DataFrame, zmap: ZoneMap) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """(n_buckets, Z) in matrix zone order, plus the bucket start times."""
    wide = table.pivot(index="bucket_start", columns="zone", values="trips")
    wide = wide[list(zmap.zone_ids)].sort_index()
    return wide.to_numpy(np.float64), pd.DatetimeIndex(wide.index)


def load_matrix(zmap: ZoneMap | None = None) -> tuple[np.ndarray, pd.DatetimeIndex]:
    zmap = zmap or ZoneMap.from_world()
    if not TABLE_PARQUET.exists():
        raise FileNotFoundError(f"{TABLE_PARQUET} missing - run python -m forecasting.counts")
    return to_matrix(pd.read_parquet(TABLE_PARQUET), zmap)


def main() -> None:
    t0 = time.perf_counter()
    zmap = ZoneMap.from_world()
    table = build_table(zmap)
    table.to_parquet(TABLE_PARQUET, index=False)
    n_days = table["bucket_start"].dt.date.nunique()
    log = {
        "rows": int(len(table)),
        "zones": int(table["zone"].nunique()),
        "buckets": int(table["bucket_start"].nunique()),
        "days": int(n_days),
        "buckets_per_day": BUCKETS_PER_DAY,
        "date_range": [str(table["bucket_start"].min()), str(table["bucket_start"].max())],
        "total_requests": int(table["trips"].sum()),
        "zero_rows_pct": round(100 * float((table["trips"] == 0).mean()), 2),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    TABLE_LOG.write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
