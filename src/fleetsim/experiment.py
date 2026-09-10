"""Layer 7: the experiment harness.

One simulation run is a single data point. The deliverable is the sweep -- the
frontier is a few hundred runs plotted against each other, and nothing below
this layer produces a result worth showing anyone.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from fleetsim import config
from fleetsim.data.prepare import load_slice
from fleetsim.sim.engine import Simulator, requests_from_frame
from fleetsim.sim.fleet import FleetState
from fleetsim.sim.metrics import Metrics
from fleetsim.world.travel_time import TravelTimeMatrix


@dataclass
class Scenario:
    """Everything held constant across a sweep. Policies are compared on
    byte-identical inputs or the comparison means nothing."""

    requests: list
    world: TravelTimeMatrix
    pickup_counts: np.ndarray
    day: object
    end_time: float = config.SIM_END_SECONDS

    @classmethod
    def load(cls, day=None, hours: float | None = None) -> "Scenario":
        df = load_slice()
        world = TravelTimeMatrix.load()
        if day is None:
            day = sorted(df.loc[df["split"] == "holdout", "date"].unique())[0]
        requests = requests_from_frame(df, day, world)
        end = config.SIM_END_SECONDS if hours is None else hours * 3600.0
        if hours is not None:
            requests = [r for r in requests if r.request_time < end]
        counts = df[df["split"] == "train"]["PULocationID"].value_counts()
        pickup_counts = np.array([counts.get(int(z), 1) for z in world.zone_ids])
        return cls(requests, world, pickup_counts, day, end)

    def observed_wait(self) -> pd.Series:
        df = load_slice()
        m = (df["date"] == self.day) & df["has_observed_wait"]
        return df.loc[m, "wait_seconds"] / 60


def run(scenario: Scenario, policy, fleet_size: int, seed: int = config.SIM_SEED,
        charging=None) -> dict:
    # A fleet that starts uniformly full spends the first simulated day with
    # charging inactive, measuring the initial condition rather than the policy.
    fleet = FleetState.seeded_by_demand(
        fleet_size, scenario.world.zone_ids, scenario.pickup_counts, seed,
        randomise_soc=charging is not None,
    )
    if charging is not None:
        charging.reset()
    metrics = Metrics(
        warmup_until=config.WARMUP_SECONDS,
        count_until=scenario.end_time - config.ABANDON_AFTER_SECONDS,
        abandon_after_s=config.ABANDON_AFTER_SECONDS,
    )
    sim = Simulator(
        scenario.requests, fleet, scenario.world, policy, metrics,
        config.ABANDON_AFTER_SECONDS, charging=charging,
    )
    t0 = time.perf_counter()
    sim.run(scenario.end_time)
    runtime = time.perf_counter() - t0

    row = metrics.summary() | {
        "policy": policy.name,
        "fleet": fleet_size,
        "seed": seed,
        "events": sim.events_processed,
        "runtime_s": runtime,
    }
    # Batched policies carry the numbers the latency budget needs.
    for attr, key in (("window_s", "window_s"), ("lam", "lam"),
                      ("solve_count", "solves")):
        if hasattr(policy, attr):
            row[key] = getattr(policy, attr)
    if getattr(policy, "shadow_samples", None):
        row["shadow_price_s"] = float(np.mean(policy.shadow_samples))
    if getattr(policy, "soc_at_charge", None):
        soc = np.array(policy.soc_at_charge)
        row["soc_at_charge_mean"] = float(soc.mean())
        row["soc_at_charge_p10"] = float(np.quantile(soc, 0.1))
        row["soc_at_charge_p90"] = float(np.quantile(soc, 0.9))
    if hasattr(policy, "max_problem_size"):
        row["max_requests_in_solve"] = policy.max_problem_size[0]
        row["max_vehicles_in_solve"] = policy.max_problem_size[1]
        if policy.solve_count:
            row["solve_ms_mean"] = (
                1000 * policy.solve_seconds_total / policy.solve_count
            )
            row["solve_ms_max"] = 1000 * policy.solve_seconds_max
            # The feasibility test for deployment: the worst solve must fit
            # inside the window it is solving for.
            row["solve_fits_window"] = (
                policy.solve_seconds_max < policy.window_s
            )
    return row
