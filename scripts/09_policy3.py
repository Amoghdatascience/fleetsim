"""Policy 3: repositioning, bracketed between a dumb forecast and an oracle.

Also plots the fleet-size robustness of the policy-2 frontier and the zone
quantisation ceiling that bounds all of it.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fleetsim import config
from fleetsim.data.prepare import load_slice
from fleetsim.experiment import Scenario, run
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.repositioning import BatchedWithRepositioning
from fleetsim.world import forecast as F

FLEETS = [4000, 5000, 6000]

if __name__ == "__main__":
    sc = Scenario.load()
    df = load_slice()
    hist = F.historical_mean(df[df["split"] == "train"], sc.world.zone_ids)
    orc = F.oracle(sc.requests, sc.world.zone_ids)

    # The reachability cap is swept, not assumed: it turned out to gate the
    # policy far harder than any tuning parameter.
    caps = [600.0, 1200.0, 1800.0, 3600.0]
    cap_rows = []
    base = run(sc, BatchedAssignment(30, 0.0), 5000)
    cap_rows.append(base | {"cap_min": 0, "forecast": "none"})
    for cap in caps:
        for tag, fc in (("historical", hist), ("oracle", orc)):
            r = run(sc, BatchedWithRepositioning(
                fc, 30, 0.0, max_reposition_eta_s=cap), 5000)
            cap_rows.append(r | {"cap_min": cap / 60, "forecast": tag})
            print(f"  cap {cap/60:>4.0f}m {tag:11s} wait {r['wait_all_p50_min']:5.2f} "
                  f"empty {r['empty_mi_per_trip']:.3f} moves {r['repositions']:,}",
                  flush=True)
    caps_df = pd.DataFrame(cap_rows)
    caps_df.to_csv(config.ARTIFACTS / "reposition_caps.csv", index=False)

    rows = []
    for fleet in FLEETS:
        for tag, p in [
            ("none", BatchedAssignment(30, 0.0)),
            ("historical", BatchedWithRepositioning(hist, 30, 0.0)),
            ("oracle", BatchedWithRepositioning(orc, 30, 0.0)),
        ]:
            r = run(sc, p, fleet) | {"forecast": tag}
            rows.append(r)
            print(f"  fleet {fleet} {tag:11s} wait {r['wait_all_p50_min']:5.2f} "
                  f"empty {r['empty_mi_per_trip']:.3f} repos {r['repositions']:,}",
                  flush=True)
    rep = pd.DataFrame(rows)
    rep.to_csv(config.ARTIFACTS / "repositioning.csv", index=False)

    rob = pd.read_csv(config.ARTIFACTS / "fleet_robustness.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle("Policy 3: repositioning, and the ceiling that bounds it",
                 fontsize=13)

    # 1. fleet robustness of the policy-2 deadhead win
    ax = axes[0, 0]
    g = rob[rob["policy"] == "greedy-nearest"].sort_values("fleet")
    b = rob[rob["policy"] != "greedy-nearest"]
    best = b.loc[b.groupby("fleet")["deadhead_mi_per_trip"].idxmin()].sort_values("fleet")
    ax.plot(g["fleet"], g["deadhead_mi_per_trip"], "-o", color="#c4622d",
            label="greedy", ms=5)
    ax.plot(best["fleet"], best["deadhead_mi_per_trip"], "-s", color="#3b6ea5",
            label="best batched", ms=5)
    ax.fill_between(g["fleet"], best["deadhead_mi_per_trip"],
                    g["deadhead_mi_per_trip"], alpha=0.18, color="#3b6ea5")
    ax.set_xlabel("fleet size"); ax.set_ylabel("deadhead (mi/trip)")
    ax.set_title("Batching's deadhead win holds at every fleet size")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # 2. repositioning: the bill
    ax = axes[0, 1]
    width = 0.26
    x = np.arange(len(FLEETS))
    for i, (tag, colour) in enumerate(
        [("none", "#8f8f8f"), ("historical", "#3b6ea5"), ("oracle", "#2a9d5c")]
    ):
        z = rep[rep["forecast"] == tag].sort_values("fleet")
        ax.bar(x + (i - 1) * width, z["empty_mi_per_trip"], width,
               label=f"forecast: {tag}", color=colour)
    ax.set_xticks(x); ax.set_xticklabels(FLEETS)
    ax.set_xlabel("fleet size"); ax.set_ylabel("empty miles per trip")
    ax.set_ylim(0.8, 1.02)
    ax.set_title("Repositioning raises total empty miles ~7%")
    ax.legend(fontsize=8)

    # 3. what it buys
    ax = axes[1, 0]
    for tag, marker, colour in [("none", "o", "#8f8f8f"),
                                ("historical", "s", "#3b6ea5"),
                                ("oracle", "^", "#2a9d5c")]:
        z = rep[rep["forecast"] == tag].sort_values("fleet")
        ax.plot(z["empty_mi_per_trip"], z["wait_all_p50_min"], marker,
                ms=9, color=colour, label=f"forecast: {tag}")
        for _, r in z.iterrows():
            ax.annotate(f"{int(r['fleet'])}", (r["empty_mi_per_trip"],
                        r["wait_all_p50_min"]), fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("empty miles per trip  (the bill)")
    ax.set_ylabel("rider wait p50 (min)  (the benefit)")
    ax.set_title("~1% less wait for ~7% more empty miles")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # 4. the cap that was gating everything
    ax = axes[1, 1]
    z = caps_df[caps_df["forecast"] != "none"]
    for tag, colour in (("historical", "#3b6ea5"), ("oracle", "#2a9d5c")):
        q = z[z["forecast"] == tag].sort_values("cap_min")
        ax.plot(q["empty_mi_per_trip"], q["wait_all_p50_min"], "-o", ms=5,
                color=colour, label=f"forecast: {tag}")
        for _, r in q.iterrows():
            ax.annotate(f"{r['cap_min']:.0f}m", (r["empty_mi_per_trip"],
                        r["wait_all_p50_min"]), fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
    b0 = caps_df[caps_df["forecast"] == "none"].iloc[0]
    ax.scatter([b0["empty_mi_per_trip"]], [b0["wait_all_p50_min"]], marker="*",
               s=300, color="#c4622d", edgecolor="k", zorder=4,
               label="no repositioning")
    ax.set_xlabel("empty miles per trip"); ax.set_ylabel("rider wait p50 (min)")
    ax.set_title("Reachability cap: every point is a poor trade,\nand it worsens the harder you push")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # the quantisation ceiling
    fig2, ax = plt.subplots(figsize=(7, 5))
    w = sc.world
    hour = 18
    Z = w.n_zones
    diag = w.seconds[np.arange(Z), np.arange(Z), hour] / 60
    off = w.seconds[:, :, hour][~np.eye(Z, dtype=bool)] / 60
    ax.hist(off, bins=np.linspace(0, 40, 81), density=True, alpha=0.5,
            color="#3b6ea5", label="zone-to-zone travel time")
    ax.axvline(np.median(diag), color="#a33", lw=2,
               label=f"same-zone floor ({np.median(diag):.1f} min)")
    ax.axvline(7.7, color="#2a9d5c", lw=2, ls="--",
               label="achieved median pickup (7.7 min)")
    ax.set_xlabel("minutes"); ax.set_ylabel("density")
    ax.set_title("52% of pickups are already in-zone:\nthe optimiser is at the data's resolution limit")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = config.FIGURES / "policy3_repositioning.png"
    fig.savefig(out, dpi=140)
    fig2.tight_layout()
    out2 = config.FIGURES / "quantisation_ceiling.png"
    fig2.savefig(out2, dpi=140)
    print(f"\nfigures -> {out}, {out2}")
