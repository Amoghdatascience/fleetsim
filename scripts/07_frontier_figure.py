"""Headline figure: the rider-wait vs deadhead frontier."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fleetsim import config

WAIT = "wait_all_p50_min"
DEAD = "deadhead_mi_per_trip"


def pareto(df, x, y):
    """Points not dominated on (minimise x, minimise y)."""
    d = df.sort_values(x)
    keep, best = [], np.inf
    for _, r in d.iterrows():
        if r[y] < best:
            keep.append(r)
            best = r[y]
    return pd.DataFrame(keep)


if __name__ == "__main__":
    df = pd.read_csv(config.ARTIFACTS / "frontier_sweep.csv")
    g = df[df["policy"] == "greedy-nearest"].iloc[0]
    b = df[df["policy"] != "greedy-nearest"].copy()

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle(
        "Batched min-cost assignment vs greedy, Manhattan 2024-06-24, fleet 3000",
        fontsize=13,
    )

    # 1. the frontier
    ax = axes[0, 0]
    sc = ax.scatter(b[DEAD], b[WAIT], c=b["lam"], s=26 + 9 * np.log2(b["window_s"]),
                    cmap="viridis", edgecolor="k", linewidth=0.3, zorder=3)
    front = pareto(b, DEAD, WAIT)
    ax.plot(front[DEAD], front[WAIT], "-", color="#444", lw=1.2, zorder=2,
            label="Pareto front")
    ax.scatter([g[DEAD]], [g[WAIT]], marker="*", s=320, color="#c4622d",
               edgecolor="k", zorder=4, label="greedy baseline")
    ax.set_xlabel("deadhead (miles per trip)  → operational efficiency")
    ax.set_ylabel("rider wait, all requests, p50 (min)")
    ax.set_title("The frontier: point size = window, colour = $\\lambda$")
    fig.colorbar(sc, ax=ax, label="$\\lambda$ (waiting bonus)")
    ax.legend(fontsize=8, loc="upper right")

    # 2. the window dial, at lambda = 0
    ax = axes[0, 1]
    z = b[b["lam"] == 0].sort_values("window_s")
    ax.plot(z["window_s"], z[WAIT], "-o", ms=5, label="rider wait p50")
    ax.axhline(g[WAIT], color="#c4622d", ls="--", lw=1.2, label="greedy wait")
    ax.set_xscale("log")
    ax.set_xlabel("batching window (s, log)")
    ax.set_ylabel("rider wait p50 (min)", color="#1f77b4")
    ax2 = ax.twinx()
    ax2.plot(z["window_s"], z[DEAD], "-s", color="#2a9d5c", ms=5, label="deadhead")
    ax2.axhline(g[DEAD], color="#c4622d", ls=":", lw=1.2)
    ax2.set_ylabel("deadhead (mi/trip)", color="#2a9d5c")
    ax.set_title("Window dial ($\\lambda$=0): wait is U-shaped, deadhead is monotone")
    lines = ax.get_lines()[:2] + ax2.get_lines()[:1]
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="upper left")

    # 3. the lambda dial
    ax = axes[1, 0]
    for w in sorted(b["window_s"].unique()):
        z = b[b["window_s"] == w].sort_values("lam")
        ax.plot(z["unserved_pct"], z[WAIT], "-o", ms=4, label=f"W={w:g}s")
    ax.scatter([g["unserved_pct"]], [g[WAIT]], marker="*", s=280,
               color="#c4622d", edgecolor="k", zorder=4, label="greedy")
    ax.set_xlabel("unserved requests (%)")
    ax.set_ylabel("rider wait, all requests, p50 (min)")
    ax.set_title("$\\lambda$ dial: buys served riders with median wait")
    ax.legend(fontsize=7, ncol=2)

    # 4. latency budget
    ax = axes[1, 1]
    lat = b.groupby("window_s")["solve_ms_max"].max()
    ax.plot(lat.index, lat.values, "-o", ms=5, color="#8452a1",
            label="worst observed solve")
    ax.plot(lat.index, lat.index * 1000, "--", color="#a33",
            label="window budget (solve must fit)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("batching window (s, log)")
    ax.set_ylabel("milliseconds (log)")
    ax.set_title("Latency budget: ~3,500x headroom at this scale")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    out = config.FIGURES / "frontier.png"
    fig.savefig(out, dpi=140)
    print(f"figure -> {out}")

    best = b.loc[b[WAIT].idxmin()]
    print(f"\ngreedy          wait {g[WAIT]:.2f} min  deadhead {g[DEAD]:.3f}  "
          f"unserved {g['unserved_pct']:.2f}%")
    print(f"best-wait batch wait {best[WAIT]:.2f} min  deadhead {best[DEAD]:.3f}  "
          f"unserved {best['unserved_pct']:.2f}%  (W={best['window_s']:g}s, lam={best['lam']:g})")
    print(f"\nPareto front ({len(front)} points):")
    print(front[["window_s", "lam", WAIT, DEAD, "unserved_pct"]].round(3).to_string(index=False))
