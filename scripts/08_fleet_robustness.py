"""Does the policy-2 frontier survive a change of fleet size?

The lambda story and the wait/deadhead trade were both established at fleet
3000. If the shape only holds there, the headline is an artefact of one
operating point rather than a property of the policy.
"""

from __future__ import annotations

import pandas as pd

from fleetsim import config
from fleetsim.experiment import Scenario, run
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.greedy import GreedyNearest

FLEETS = [2000, 2500, 3000, 3500, 4000, 5000]
WINDOWS = [10, 30, 60, 120, 300]

if __name__ == "__main__":
    sc = Scenario.load()
    rows = []
    for fleet in FLEETS:
        rows.append(run(sc, GreedyNearest(), fleet))
        for w in WINDOWS:
            rows.append(run(sc, BatchedAssignment(w, 0.0), fleet))
        g = rows[-len(WINDOWS) - 1]
        best = min(rows[-len(WINDOWS):], key=lambda r: r["wait_all_p50_min"])
        print(f"fleet {fleet:5d}  greedy wait {g['wait_all_p50_min']:5.2f} dh "
              f"{g['deadhead_mi_per_trip']:.3f}  |  best W={best['window_s']:>5g}s "
              f"wait {best['wait_all_p50_min']:5.2f} dh {best['deadhead_mi_per_trip']:.3f}",
              flush=True)

    df = pd.DataFrame(rows)
    out = config.ARTIFACTS / "fleet_robustness.csv"
    df.to_csv(out, index=False)
    print(f"\n{len(df)} runs -> {out}")
