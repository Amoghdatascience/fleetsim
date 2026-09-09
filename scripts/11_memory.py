"""Peak RSS vs (fleet size x simulated days). The spec's deliverable chart."""

from __future__ import annotations

import argparse
import gc
import resource
import sys
import tracemalloc

import pandas as pd

from fleetsim import config
from fleetsim.data.prepare import load_slice
from fleetsim.experiment import Scenario
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.sim.engine import Simulator, requests_from_days
from fleetsim.sim.fleet import FleetState
from fleetsim.sim.metrics import Metrics
from fleetsim.world.travel_time import TravelTimeMatrix
import numpy as np

FLEETS = [2000, 5000, 10000]
DAY_COUNTS = [1, 2, 4, 8]


def peak_rss_mb() -> float:
    """Process high-water mark. Never decreases, so it cannot isolate one run
    inside a multi-run process -- reported for context only. The per-run number
    that matters is the tracemalloc peak below."""
    v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v / 1e6 if sys.platform == "darwin" else v / 1e3


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="before")
    args = ap.parse_args()

    df = load_slice()
    world = TravelTimeMatrix.load()
    all_days = sorted(df["date"].unique())
    counts = df[df["split"] == "train"]["PULocationID"].value_counts()
    pickup_counts = np.array([counts.get(int(z), 1) for z in world.zone_ids])

    rows = []
    for n_days in DAY_COUNTS:
        days = all_days[:n_days]
        requests = requests_from_days(df, days, world)
        end = n_days * 86400.0
        for fleet_size in FLEETS:
            gc.collect()
            base = peak_rss_mb()
            tracemalloc.start()
            fleet = FleetState.seeded_by_demand(
                fleet_size, world.zone_ids, pickup_counts, config.SIM_SEED
            )
            m = Metrics(warmup_until=config.WARMUP_SECONDS,
                        count_until=end - config.ABANDON_AFTER_SECONDS,
                        abandon_after_s=config.ABANDON_AFTER_SECONDS)
            sim = Simulator(requests, fleet, world, BatchedAssignment(30, 0.0), m,
                            config.ABANDON_AFTER_SECONDS)
            sim.run(end)
            _, sim_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak = peak_rss_mb()
            rows.append({
                "days": n_days, "fleet": fleet_size,
                "requests": len(requests),
                "workload": fleet_size * n_days,
                "peak_rss_mb": peak,
                "sim_peak_mb": sim_peak / 1e6,
                "max_heap": sim.max_heap_size,
                "bytes_per_request": sim_peak / len(requests),
            })
            print(f"  days={n_days} fleet={fleet_size:6d} "
                  f"requests={len(requests):8,}  sim peak {sim_peak/1e6:7.1f} MB"
                  f"  heap max {sim.max_heap_size:9,}"
                  f"  {sim_peak/len(requests):5.0f} B/req", flush=True)
        del requests
        gc.collect()

    out = pd.DataFrame(rows)
    out.to_csv(config.ARTIFACTS / f"memory_{args.tag}.csv", index=False)
    print(f"\n-> memory_{args.tag}.csv")
