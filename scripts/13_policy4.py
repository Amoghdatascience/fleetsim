"""Policy 4: charging as a pseudo-request, against a naive SoC threshold."""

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
from fleetsim.policy.charging import JointCharging, NaiveThresholdCharging
from fleetsim.world.charging import place_chargers

FLEETS = [3500, 4000, 5000, 6000]

if __name__ == "__main__":
    sc = Scenario.load()
    df = load_slice()
    counts = df[df["split"] == "train"]["PULocationID"].value_counts()
    demand = np.array([counts.get(int(z), 1) for z in sc.world.zone_ids])
    net = place_chargers(sc.world, demand)
    print(f"{net.total_chargers} chargers at {net.n_sites} sites")

    rows, soc = [], {}
    for fleet in FLEETS:
        for tag, make in [
            ("no charging policy", lambda: BatchedAssignment(30, 0.0)),
            ("naive threshold", lambda: NaiveThresholdCharging(net, 30, 0.0)),
            ("joint min-cost", lambda: JointCharging(net, 30, 0.0)),
        ]:
            p = make()
            r = run(sc, p, fleet, charging=net) | {"variant": tag}
            rows.append(r)
            if getattr(p, "soc_at_charge", None) and fleet == 5000:
                soc[tag] = np.array(p.soc_at_charge)
            print(f"  fleet {fleet} {tag:20s} unserved {r['unserved_pct']:5.2f}%  "
                  f"empty {r['empty_mi_per_trip']:.3f}  "
                  f"charges {r['charge_sessions']:,}", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(config.ARTIFACTS / "charging.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle("Policy 4: charging as a pseudo-request in the same solve",
                 fontsize=13)
    C = {"no charging policy": "#8f8f8f", "naive threshold": "#c4622d",
         "joint min-cost": "#3b6ea5"}

    ax = axes[0, 0]
    for tag, c in C.items():
        z = t[t["variant"] == tag].sort_values("fleet")
        ax.plot(z["fleet"], z["unserved_pct"], "-o", color=c, ms=5, label=tag)
    ax.set_xlabel("fleet size"); ax.set_ylabel("unserved requests (%)")
    ax.set_title("Without a charging policy, vehicles strand")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    for tag in ("naive threshold", "joint min-cost"):
        z = t[t["variant"] == tag].sort_values("fleet")
        ax.plot(z["fleet"], z["empty_mi_per_trip"], "-o", color=C[tag], ms=5,
                label=tag)
    ax.set_xlabel("fleet size"); ax.set_ylabel("empty miles per trip")
    ax.set_title("Joint solve drives fewer empty miles")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    bins = np.linspace(0, 0.5, 51)
    for tag in ("naive threshold", "joint min-cost"):
        if tag in soc:
            ax.hist(soc[tag], bins=bins, alpha=0.6, color=C[tag], density=True,
                    label=f"{tag} (n={len(soc[tag]):,})")
    ax.axvline(config.NAIVE_CHARGE_THRESHOLD, color="#a33", ls="--", lw=1.5,
               label="naive threshold (20%)")
    ax.set_xlabel("state of charge when plugging in")
    ax.set_ylabel("density")
    ax.set_title("The rule spikes at its threshold;\nthe solve charges when it is cheap to")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    z5 = t[t["fleet"] == 5000].set_index("variant")
    labs = ["naive threshold", "joint min-cost"]
    per = [z5.loc[l, "charge_deadhead_miles"] / z5.loc[l, "charge_sessions"]
           for l in labs]
    tot = [z5.loc[l, "charge_deadhead_miles"] for l in labs]
    x = np.arange(2)
    ax.bar(x - 0.2, per, 0.4, color=[C[l] for l in labs], label="miles per session")
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, tot, 0.4, color=[C[l] for l in labs], alpha=0.45,
            hatch="//", label="total miles")
    ax.set_xticks(x); ax.set_xticklabels(["naive", "joint"])
    ax.set_ylabel("deadhead miles per charging session")
    ax2.set_ylabel("total deadhead-to-charger miles")
    ax.set_title("Charging more often, but 2.6x closer (fleet 5000)")
    for i, v in enumerate(per):
        ax.annotate(f"{v:.2f} mi", (i - 0.2, v), ha="center",
                    xytext=(0, 3), textcoords="offset points", fontsize=9)

    fig.tight_layout()
    out = config.FIGURES / "policy4_charging.png"
    fig.savefig(out, dpi=140)
    print(f"\nfigure -> {out}")
