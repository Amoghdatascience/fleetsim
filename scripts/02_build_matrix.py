"""Fit the travel-time matrix on the training split and save it."""

import time

from fleetsim.data.prepare import load_slice
from fleetsim.world import travel_time

if __name__ == "__main__":
    df = load_slice()
    train = df[df["split"] == "train"]
    print(f"fitting on {len(train):,} training trips "
          f"({train['date'].min()} .. {train['date'].max()})\n")

    t0 = time.perf_counter()
    matrix = travel_time.build(train)
    matrix.save()
    print(f"\nbuilt and saved in {time.perf_counter() - t0:.1f}s")
