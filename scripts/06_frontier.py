"""The headline sweep: batching window x waiting-penalty, against greedy.

Plotted on wait-over-all-requests, never on served-only wait: a policy that
abandons more riders would otherwise look better simply because the riders it
failed are missing from its own statistic.
"""

from __future__ import annotations

import pandas as pd

from fleetsim import config
from fleetsim.experiment import Scenario, run
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.greedy import GreedyNearest

WINDOWS = [10, 20, 30, 60, 120, 300]
LAMBDAS = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]
FLEET = 3000

if __name__ == "__main__":
    sc = Scenario.load()
    print(f"{sc.day}: {len(sc.requests):,} requests, fleet {FLEET}")
    print(f"sweeping {len(WINDOWS)} windows x {len(LAMBDAS)} lambdas\n")

    rows = [run(sc, GreedyNearest(), FLEET)]
    print(f"  greedy  ALL p50 {rows[0]['wait_all_p50_min']:.2f} min  "
          f"dh {rows[0]['deadhead_mi_per_trip']:.3f}  "
          f"unserved {rows[0]['unserved_pct']:.2f}%")

    for w in WINDOWS:
        for lam in LAMBDAS:
            r = run(sc, BatchedAssignment(w, lam), FLEET)
            rows.append(r)
        best = min(
            (r for r in rows if r.get("window_s") == w),
            key=lambda r: r["wait_all_p50_min"],
        )
        print(f"  W={w:4d}s  best ALL p50 {best['wait_all_p50_min']:5.2f} min "
              f"at lam={best['lam']:<5g} dh {best['deadhead_mi_per_trip']:.3f}  "
              f"solve max {best['solve_ms_max']:6.1f} ms")

    df = pd.DataFrame(rows)
    out = config.ARTIFACTS / "frontier_sweep.csv"
    df.to_csv(out, index=False)
    print(f"\n{len(df)} runs -> {out}")
