"""Fleet-size sweep for greedy, plotted against the real operator's wait times.

Observed wait is a plausibility band, not a target. It was produced by a
production dispatcher, so greedy should sit clearly above it -- if greedy
matched it, the simulator would be wrong, not good.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fleetsim import config
from fleetsim.data.prepare import load_slice
from fleetsim.policy.greedy import GreedyNearest
from fleetsim.sim.engine import Simulator, requests_from_frame
from fleetsim.sim.fleet import FleetState
from fleetsim.sim.metrics import Metrics
from fleetsim.world.travel_time import TravelTimeMatrix

FLEETS = [1500, 2000, 2500, 3000, 3500, 4000, 5000, 6000]

if __name__ == "__main__":
    df = load_slice()
    world = TravelTimeMatrix.load()
    day = sorted(df.loc[df["split"] == "holdout", "date"].unique())[0]
    requests = requests_from_frame(df, day)
    counts = df[df["split"] == "train"]["PULocationID"].value_counts()
    pickup_counts = np.array([counts.get(int(z), 1) for z in world.zone_ids])

    obs = df[(df["date"] == day) & df["has_observed_wait"]]["wait_seconds"] / 60

    rows, hists = [], {}
    for n in FLEETS:
        fleet = FleetState.seeded_by_demand(n, world.zone_ids, pickup_counts,
                                            config.SIM_SEED)
        m = Metrics(warmup_until=config.WARMUP_SECONDS,
                    count_until=config.SIM_END_SECONDS - config.ABANDON_AFTER_SECONDS)
        Simulator(requests, fleet, world, GreedyNearest(), m,
                  config.ABANDON_AFTER_SECONDS).run(config.SIM_END_SECONDS)
        rows.append(m.summary() | {"fleet": n})
        hists[n] = m.wait.as_arrays()
        print(f"  fleet {n:5d}  wait p50 {rows[-1]['wait_p50_min']:5.2f} min  "
              f"unserved {rows[-1]['unserved_pct']:5.2f}%")

    t = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        f"v0: greedy nearest-vehicle, Manhattan {day} ({len(requests):,} requests)",
        fontsize=13,
    )

    ax = axes[0, 0]
    for q, style in [("p50", "-o"), ("p90", "-s"), ("p99", "-^")]:
        ax.plot(t["fleet"], t[f"wait_{q}_min"], style, label=f"greedy {q}", ms=4)
    ax.axhline(obs.quantile(0.5), color="#c4622d", ls="--",
               label=f"observed p50 ({obs.quantile(0.5):.1f} min)")
    ax.axhline(obs.quantile(0.9), color="#c4622d", ls=":",
               label=f"observed p90 ({obs.quantile(0.9):.1f} min)")
    ax.set_xlabel("fleet size"); ax.set_ylabel("rider wait (min)")
    ax.set_title("Rider wait vs fleet size"); ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(t["fleet"], t["unserved_pct"], "-o", color="#a33", ms=4)
    ax.set_xlabel("fleet size"); ax.set_ylabel("unserved requests (%)")
    ax.set_title("Unserved demand"); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(t["fleet"], t["utilization_pct"], "-o", label="utilization %", ms=4)
    ax2 = ax.twinx()
    ax2.plot(t["fleet"], t["deadhead_pct_of_miles"], "-s", color="#c4622d",
             label="deadhead % of miles", ms=4)
    ax.set_xlabel("fleet size"); ax.set_ylabel("utilization (%)")
    ax2.set_ylabel("deadhead (% of miles)")
    ax.set_title("Efficiency")
    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8)

    ax = axes[1, 1]
    bins = np.linspace(0, 40, 81)
    ax.hist(obs, bins=bins, density=True, alpha=0.55, color="#c4622d",
            label="observed (real dispatcher)")
    for n in (3000, 5000):
        c, w = hists[n]
        keep = c / 60 <= 40
        ax.plot(c[keep] / 60, w[keep] / (w.sum() * 5 / 60), lw=1.6,
                label=f"greedy, fleet {n}")
    ax.set_xlabel("rider wait (min)"); ax.set_ylabel("density")
    ax.set_title("Wait distribution vs the real operator"); ax.legend(fontsize=8)

    fig.tight_layout()
    out = config.FIGURES / "v0_greedy_baseline.png"
    fig.savefig(out, dpi=140)
    print(f"\nfigure -> {out}")
    print(f"\n{t[['fleet','unserved_pct','wait_p50_min','wait_p90_min','wait_p99_min','deadhead_mi_per_trip','utilization_pct']].round(2).to_string(index=False)}")
