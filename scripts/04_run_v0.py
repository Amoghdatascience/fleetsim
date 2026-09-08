"""v0: event loop + greedy dispatch + KPI table, on one simulated day."""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from fleetsim import config
from fleetsim.data.prepare import load_slice
from fleetsim.policy.greedy import GreedyNearest
from fleetsim.sim.engine import Simulator, requests_from_frame
from fleetsim.sim.fleet import FleetState
from fleetsim.sim.metrics import Metrics
from fleetsim.world.travel_time import TravelTimeMatrix


def run_one(requests, world, pickup_counts, fleet_size, policy, seed):
    fleet = FleetState.seeded_by_demand(
        fleet_size, world.zone_ids, pickup_counts, seed
    )
    metrics = Metrics(
        warmup_until=config.WARMUP_SECONDS,
        count_until=config.SIM_END_SECONDS - config.ABANDON_AFTER_SECONDS,
    )
    sim = Simulator(
        requests, fleet, world, policy, metrics, config.ABANDON_AFTER_SECONDS
    )
    t0 = time.perf_counter()
    sim.run(config.SIM_END_SECONDS)
    return metrics.summary() | {
        "fleet": fleet_size,
        "policy": policy.name,
        "events": sim.events_processed,
        "runtime_s": time.perf_counter() - t0,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default=None, help="YYYY-MM-DD (default: first holdout day)")
    ap.add_argument("--fleets", default="1500,2000,2500,3000,4000,5000")
    args = ap.parse_args()

    df = load_slice()
    world = TravelTimeMatrix.load()

    day = pd.to_datetime(args.day).date() if args.day else sorted(
        df.loc[df["split"] == "holdout", "date"].unique()
    )[0]
    requests = requests_from_frame(df, day)

    train = df[df["split"] == "train"]
    counts = train["PULocationID"].value_counts()
    pickup_counts = np.array([counts.get(int(z), 1) for z in world.zone_ids])

    print(f"day {day}: {len(requests):,} requests, "
          f"{world.n_zones} zones, greedy nearest-vehicle")
    print(f"warm-up {config.WARMUP_SECONDS/3600:.0f}h, "
          f"abandon after {config.ABANDON_AFTER_SECONDS/60:.0f} min\n")

    rows = []
    for fleet_size in [int(x) for x in args.fleets.split(",")]:
        rows.append(
            run_one(requests, world, pickup_counts, fleet_size,
                    GreedyNearest(), config.SIM_SEED)
        )
        print(f"  fleet {fleet_size:5d} done  "
              f"({rows[-1]['runtime_s']:.1f}s, {rows[-1]['events']:,} events)")

    cols = ["fleet", "requests", "served", "unserved_pct", "wait_mean_min",
            "wait_p50_min", "wait_p90_min", "wait_p99_min",
            "deadhead_mi_per_trip", "deadhead_pct_of_miles", "utilization_pct"]
    table = pd.DataFrame(rows)[cols]
    print(f"\n{table.round(2).to_string(index=False)}")
