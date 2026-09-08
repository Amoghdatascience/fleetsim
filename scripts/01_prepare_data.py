"""Build the cached Manhattan weekday slice from the raw TLC parquet."""

import time

from fleetsim.data.prepare import prepare, write_slice

if __name__ == "__main__":
    t0 = time.perf_counter()
    df, report = prepare()
    manifest = write_slice(df, report)
    elapsed = time.perf_counter() - t0

    print(f"\nwrote {manifest['rows']:,} rows in {elapsed:.1f}s")
    print(f"sha256 {manifest['sha256'][:16]}...")
    print(f"dates  {manifest['date_range'][0]} .. {manifest['date_range'][1]}")
