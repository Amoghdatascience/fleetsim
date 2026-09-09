"""Before/after performance: the spec's deliverable chart plus the time story."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fleetsim import config

# Measured by scripts/10_profile.py; profiles/ holds the raw cProfile output.
TIME = {
    "greedy": (37.27, 2.81),
    "batched": (5.00, 3.46),
}

if __name__ == "__main__":
    before = pd.read_csv(config.ARTIFACTS / "memory_before.csv")
    after = pd.read_csv(config.ARTIFACTS / "memory_after.csv")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.suptitle("Performance: before and after", fontsize=13)

    # 1. the spec's chart: peak memory vs workload
    ax = axes[0, 0]
    for df, tag, style in ((before, "before", "-o"), (after, "after", "-s")):
        for fleet, colour in zip(sorted(df["fleet"].unique()),
                                 ("#3b6ea5", "#c4622d", "#2a9d5c")):
            z = df[df["fleet"] == fleet].sort_values("days")
            ax.plot(z["days"], z["sim_peak_mb"], style, color=colour, ms=5,
                    alpha=1.0 if tag == "before" else 0.55,
                    ls="-" if tag == "before" else "--",
                    label=f"{tag}, fleet {fleet}")
    ax.set_yscale("log")
    ax.set_xlabel("simulated days"); ax.set_ylabel("peak simulator memory (MB, log)")
    ax.set_title("Peak memory vs run length")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3, which="both")

    # 2. heap high-water mark
    ax = axes[0, 1]
    b = before[before["fleet"] == 5000].sort_values("days")
    a = after[after["fleet"] == 5000].sort_values("days")
    ax.plot(b["days"], b["max_heap"], "-o", color="#c4622d", ms=5,
            label="before: 2 entries per request, pre-loaded")
    ax.plot(a["days"], a["max_heap"], "-s", color="#3b6ea5", ms=5,
            label="after: O(in-flight)")
    ax.set_yscale("log")
    ax.set_xlabel("simulated days"); ax.set_ylabel("heap high-water mark (log)")
    ax.set_title("Event heap size (fleet 5000)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

    # 3. bytes per request
    ax = axes[1, 0]
    x = np.arange(len(b))
    ax.bar(x - 0.2, b["bytes_per_request"], 0.4, label="before", color="#c4622d")
    ax.bar(x + 0.2, a["bytes_per_request"], 0.4, label="after", color="#3b6ea5")
    ax.set_xticks(x); ax.set_xticklabels([f"{d}d" for d in b["days"]])
    ax.set_yscale("log")
    ax.set_xlabel("run length"); ax.set_ylabel("bytes per request (log)")
    ax.set_title("Memory cost per request: 287 B -> 6 B at 8 days")
    ax.legend(fontsize=8)

    # 4. runtime
    ax = axes[1, 1]
    names = list(TIME)
    x = np.arange(len(names))
    bef = [TIME[n][0] for n in names]
    aft = [TIME[n][1] for n in names]
    ax.bar(x - 0.2, bef, 0.4, label="before", color="#c4622d")
    ax.bar(x + 0.2, aft, 0.4, label="after", color="#3b6ea5")
    for i, (bv, av) in enumerate(zip(bef, aft)):
        ax.annotate(f"{bv/av:.1f}x", (i, max(bv, av) + 1.2), ha="center",
                    fontsize=10, weight="bold")
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylabel("seconds per simulated day (fleet 5000)")
    ax.set_title("Runtime: 281M zone-ID lookups removed")
    ax.legend(fontsize=8)

    fig.tight_layout()
    out = config.FIGURES / "performance.png"
    fig.savefig(out, dpi=140)
    print(f"figure -> {out}")

    m = pd.merge(before, after, on=["days", "fleet"], suffixes=("_b", "_a"))
    m["mem_x"] = m["sim_peak_mb_b"] / m["sim_peak_mb_a"]
    m["heap_x"] = m["max_heap_b"] / m["max_heap_a"]
    print(m[["days", "fleet", "sim_peak_mb_b", "sim_peak_mb_a",
             "mem_x", "heap_x"]].round(1).to_string(index=False))
