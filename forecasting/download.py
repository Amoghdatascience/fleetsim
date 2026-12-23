"""Fetch the raw TLC files the forecaster needs into data/raw (git-ignored).

    uv run python -m forecasting.download

The window (Apr 29 - Jun 28 2024) spans three monthly HVFHV files. The June
file is also fleetsim's own input. Files already present are not re-fetched.
"""

from __future__ import annotations

import urllib.request

from fleetsim import config

BASE = "https://d37ci6vzurychx.cloudfront.net"
FILES = {
    "taxi_zone_lookup.csv": f"{BASE}/misc/taxi_zone_lookup.csv",
    **{
        f"fhvhv_tripdata_2024-{m}.parquet": f"{BASE}/trip-data/fhvhv_tripdata_2024-{m}.parquet"
        for m in ("04", "05", "06")
    },
}


def raw_trip_files() -> list:
    return sorted(config.RAW.glob("fhvhv_tripdata_2024-0[456].parquet"))


def main() -> None:
    config.ensure_dirs()
    for name, url in FILES.items():
        dest = config.RAW / name
        if dest.exists():
            print(f"  have {name} ({dest.stat().st_size / 1e6:,.0f} MB)")
            continue
        print(f"  fetching {name} ...", flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
        print(f"  wrote {name} ({dest.stat().st_size / 1e6:,.0f} MB)")


if __name__ == "__main__":
    main()
