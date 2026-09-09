"""cProfile the simulator. Output is committed so before/after is auditable."""

from __future__ import annotations

import argparse
import cProfile
import pstats
from io import StringIO

from fleetsim import config
from fleetsim.experiment import Scenario, run
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.greedy import GreedyNearest

POLICIES = {
    "greedy": lambda: GreedyNearest(),
    "batched": lambda: BatchedAssignment(30, 0.0),
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="greedy", choices=list(POLICIES))
    ap.add_argument("--fleet", type=int, default=5000)
    ap.add_argument("--tag", default="before")
    args = ap.parse_args()

    sc = Scenario.load()
    policy = POLICIES[args.policy]()

    pr = cProfile.Profile()
    pr.enable()
    row = run(sc, policy, args.fleet)
    pr.disable()

    buf = StringIO()
    st = pstats.Stats(pr, stream=buf).sort_stats("cumulative")
    st.print_stats(28)

    out = (
        f"policy   {args.policy} (fleet {args.fleet}, {len(sc.requests):,} requests)\n"
        f"runtime  {row['runtime_s']:.2f}s over {row['events']:,} events\n"
        f"         {1e6 * row['runtime_s'] / row['events']:.1f} us/event\n\n"
        + buf.getvalue()
    )
    path = config.ROOT / "profiles" / f"{args.policy}_{args.tag}.txt"
    path.write_text(out)
    print(out[:3000])
    print(f"-> {path}")
