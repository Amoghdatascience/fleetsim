"""Regression benchmark. Fails the build when behaviour or cost changes.

What is gated, and why it is gated that way:

*Deterministic counters and KPIs* are compared exactly. Given a fixed seed and
the committed fixture these cannot vary by machine, so any change is a real
behaviour change and should be looked at, not tolerated.

*Peak memory* is gated with a band. It is far more stable than wall clock and it
is the thing that actually killed long runs, so it is the primary cost gate.

*Runtime* is reported but gated only against catastrophe. GitHub Actions runners
are shared and vary 20-30% between identical runs; a tight wall-clock threshold
produces false failures until someone disables it, and a disabled gate is worse
than a loose one. Algorithmic regressions show up in the counters regardless --
the 281M-lookup problem would have been invisible to a timing gate on a noisy
runner but obvious in `events` and memory.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import tracemalloc

from fleetsim import config, fixture
from fleetsim.experiment import run
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.charging import JointCharging, NaiveThresholdCharging
from fleetsim.policy.greedy import GreedyNearest
from fleetsim.policy.repositioning import BatchedWithRepositioning

BASELINE = config.ROOT / "benchmarks" / "baseline.json"

MEMORY_TOLERANCE = 0.15  # peak memory may drift 15% before failing
RUNTIME_TOLERANCE = 3.0  # runtime must not triple; noise makes tighter useless

# Compared exactly: deterministic given the fixture and a fixed seed.
EXACT_KEYS = [
    "events", "max_heap", "served", "unserved", "requests",
    "wait_all_p50_min", "wait_all_p90_min", "deadhead_mi_per_trip",
    "empty_mi_per_trip", "repositions", "charge_sessions", "stranded",
]


def configs(sc):
    fc = fixture.demand_forecast(sc)
    net = fixture.charging_network(sc)
    return [
        ("greedy/2000", lambda: GreedyNearest(), 2000, {}),
        ("batched/2000", lambda: BatchedAssignment(30, 0.0), 2000, {}),
        ("batched/3000", lambda: BatchedAssignment(30, 0.0), 3000, {}),
        ("batched-lam/3000", lambda: BatchedAssignment(30, 1.0), 3000, {}),
        ("batched-w300/4000", lambda: BatchedAssignment(300, 0.0), 4000, {}),
        ("reposition/4000", lambda: BatchedWithRepositioning(fc, 30, 0.0), 4000, {}),
        ("charge-naive/3000", lambda: NaiveThresholdCharging(net, 30, 0.0), 3000,
         {"charging": net, "soc_range": (0.08, 0.35)}),
        ("charge-joint/3000", lambda: JointCharging(net, 30, 0.0), 3000,
         {"charging": net, "soc_range": (0.08, 0.35)}),
    ]


def measure(sc, make, fleet, kw) -> dict:
    tracemalloc.start()
    t0 = time.perf_counter()
    row = run(sc, make(), fleet, **kw)
    runtime = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    out = {k: row.get(k, 0) for k in EXACT_KEYS}
    out = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out.items()}
    out["peak_mb"] = round(peak / 1e6, 3)
    out["runtime_s"] = round(runtime, 3)
    return out


def compare(base: dict, now: dict) -> list[str]:
    failures = []
    for name, cur in now["results"].items():
        old = base["results"].get(name)
        if old is None:
            failures.append(f"{name}: new configuration, no baseline")
            continue
        for k in EXACT_KEYS:
            if old.get(k) != cur.get(k):
                failures.append(
                    f"{name}.{k}: {old.get(k)} -> {cur.get(k)} (must be identical)"
                )
        if old["peak_mb"] and cur["peak_mb"] > old["peak_mb"] * (1 + MEMORY_TOLERANCE):
            failures.append(
                f"{name}.peak_mb: {old['peak_mb']} -> {cur['peak_mb']} MB "
                f"(+{100 * (cur['peak_mb'] / old['peak_mb'] - 1):.0f}%, "
                f"limit +{100 * MEMORY_TOLERANCE:.0f}%)"
            )
        if old["runtime_s"] and cur["runtime_s"] > old["runtime_s"] * RUNTIME_TOLERANCE:
            failures.append(
                f"{name}.runtime_s: {old['runtime_s']} -> {cur['runtime_s']} s "
                f"({cur['runtime_s'] / old['runtime_s']:.1f}x, "
                f"limit {RUNTIME_TOLERANCE:.0f}x)"
            )
    return failures


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--update", action="store_true",
                    help="write the current measurements as the new baseline")
    args = ap.parse_args()

    sc = fixture.load()
    results = {}
    for name, make, fleet, kw in configs(sc):
        results[name] = measure(sc, make, fleet, kw)
        r = results[name]
        print(f"  {name:20s} events {r['events']:>7,}  heap {r['max_heap']:>6,}  "
              f"mem {r['peak_mb']:6.2f} MB  {r['runtime_s']:6.2f}s", flush=True)

    now = {
        "fixture_requests": len(sc.requests),
        "results": results,
        # Recorded for context. Counters and KPIs are integers and floats from
        # deterministic logic, so they are identical on any platform. The memory
        # band absorbs the difference in Python allocation overhead between
        # platforms; if a first CI run trips it, re-record there with --update
        # and commit that baseline rather than widening the band.
        "recorded_on": {"python": platform.python_version(),
                        "machine": platform.machine()},
    }

    if args.update or not BASELINE.exists():
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(json.dumps(now, indent=2, sort_keys=True) + "\n")
        print(f"\nbaseline written -> {BASELINE}")
        sys.exit(0)

    base = json.loads(BASELINE.read_text())
    failures = compare(base, now)
    total_before = sum(r["runtime_s"] for r in base["results"].values())
    total_now = sum(r["runtime_s"] for r in results.values())
    print(f"\nruntime {total_before:.2f}s -> {total_now:.2f}s "
          f"({total_now / total_before:.2f}x, reported not gated)")

    if failures:
        print(f"\n{len(failures)} regression(s):")
        for f in failures:
            print(f"  FAIL  {f}")
        sys.exit(1)
    print("no regressions")
