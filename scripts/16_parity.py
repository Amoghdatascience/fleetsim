"""Sim-to-production parity: does the Go dispatcher agree with the Python one?

Captures real solve inputs from a simulation and replays each through both
implementations. Three questions, in order of what actually matters:

1. Do both find an optimal assignment? Compared by total cost, which is the
   only quantity two optimal solvers must agree on.
2. Do they pick the *same* optimal assignment? Compared pairwise. They mostly
   do not, and that is the interesting part: zone-quantised costs produce ties
   almost everywhere, so many assignments are exactly tied and the two solvers
   break them differently.
3. What does that divergence cost? Measured by running the simulator against
   each and comparing KPIs.

A parity test that only asserted "same total cost" would pass while the two
paths dispatched different vehicles all day. One that demanded identical
pairings would fail forever for no real reason. Both numbers are reported.
"""

from __future__ import annotations

import argparse
import json
import time
from http.client import HTTPConnection

import numpy as np
from scipy.optimize import linear_sum_assignment

from fleetsim import fixture
from fleetsim.experiment import run
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.remote import RemoteBatchedAssignment

FLEET = 3000
LAM = 0.0
SAMPLE_EVERY = 12


class Capturing(BatchedAssignment):
    """Records the inputs to each sampled solve, then solves normally."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.captured: list[dict] = []
        self._n = 0

    def on_tick(self, now, pending, fleet, world):
        self._n += 1
        if pending and self._n % SAMPLE_EVERY == 0:
            idle = fleet.idle_vehicles()
            if idle.size:
                reqs = list(pending.values())[: self.max_requests_per_solve]
                self.captured.append({
                    "hour": int(now // 3600) % 24,
                    "lambda": self.lam,
                    "max_pickup_eta_s": 0.0,  # compare the raw assignment
                    "requests": [
                        {"id": int(r.id), "origin": int(r.origin),
                         "elapsed_s": float(now - r.request_time)} for r in reqs
                    ],
                    "vehicles": [{"id": int(v), "zone": int(z)}
                                 for v, z in zip(idle, fleet.zone[idle])],
                })
        return super().on_tick(now, pending, fleet, world)


def solve_local(world, payload):
    reqs, vehs = payload["requests"], payload["vehicles"]
    oi = np.fromiter((r["origin"] for r in reqs), dtype=np.int64, count=len(reqs))
    vi = np.fromiter((v["zone"] for v in vehs), dtype=np.int64, count=len(vehs))
    elapsed = np.fromiter((r["elapsed_s"] for r in reqs), dtype=np.float64,
                          count=len(reqs))
    eta = world.seconds[vi[:, None], oi[None, :], payload["hour"]].T.astype(np.float64)
    cost = eta - payload["lambda"] * elapsed[:, None]
    t0 = time.perf_counter()
    rows, cols = linear_sum_assignment(cost)
    dt = time.perf_counter() - t0
    return cost, dict(zip(rows.tolist(), cols.tolist())), float(cost[rows, cols].sum()), dt


def solve_remote(conn, payload):
    body = json.dumps(payload)
    t0 = time.perf_counter()
    conn.request("POST", "/assign", body,
                 {"Content-Type": "application/json",
                  "Content-Length": str(len(body))})
    resp = conn.getresponse()
    out = json.loads(resp.read())
    rtt = time.perf_counter() - t0
    return out, rtt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    args = ap.parse_args()

    sc = fixture.load()
    cap = Capturing(30.0, LAM)
    run(sc, cap, FLEET)
    print(f"captured {len(cap.captured)} solves "
          f"(every {SAMPLE_EVERY}th tick, fleet {FLEET})\n")

    conn = HTTPConnection(args.host, args.port, timeout=60)
    idx = {v["id"]: j for v in [] for j in []}  # placeholder, rebuilt per payload

    cost_deltas, diverged, total_pairs = [], 0, 0
    go_solve, py_solve, rtts = [], [], []
    sizes = []

    for payload in cap.captured:
        cost, py_pairs, py_total, py_dt = solve_local(sc.world, payload)
        out, rtt = solve_remote(conn, payload)

        vid_to_col = {v["id"]: j for j, v in enumerate(payload["vehicles"])}
        rid_to_row = {r["id"]: i for i, r in enumerate(payload["requests"])}
        go_pairs = {rid_to_row[a["request"]]: vid_to_col[a["vehicle"]]
                    for a in out["assignments"]}

        cost_deltas.append(abs(out["total_cost"] - py_total))
        for row, col in py_pairs.items():
            total_pairs += 1
            if go_pairs.get(row) != col:
                diverged += 1
        go_solve.append(out["solve_us"] / 1e6)
        py_solve.append(py_dt)
        rtts.append(rtt)
        sizes.append((len(payload["requests"]), len(payload["vehicles"])))
    conn.close()

    cost_deltas = np.array(cost_deltas)
    print("1. OPTIMALITY -- total cost of the assignment")
    print(f"   max |go - scipy|   {cost_deltas.max():.6g}")
    print(f"   mean               {cost_deltas.mean():.6g}")
    print(f"   solves agreeing to 1e-6: {int((cost_deltas < 1e-6).sum())}/"
          f"{len(cost_deltas)}")
    print()
    print("2. AGREEMENT -- do they pick the same optimal assignment?")
    print(f"   pairs compared     {total_pairs:,}")
    print(f"   pairs differing    {diverged:,} ({100 * diverged / total_pairs:.1f}%)")
    print()
    go_solve, py_solve, rtts = map(np.array, (go_solve, py_solve, rtts))
    r, v = zip(*sizes)
    print("3. LATENCY -- per solve")
    print(f"   problem size       up to {max(r)} requests x {max(v)} vehicles")
    print(f"   scipy in-process   {1e3 * py_solve.mean():7.2f} ms  "
          f"(p90 {1e3 * np.quantile(py_solve, .9):.2f})")
    print(f"   go solve only      {1e3 * go_solve.mean():7.2f} ms  "
          f"(p90 {1e3 * np.quantile(go_solve, .9):.2f})")
    print(f"   go round trip      {1e3 * rtts.mean():7.2f} ms  "
          f"(p90 {1e3 * np.quantile(rtts, .9):.2f})")
    print(f"   JSON + HTTP tax    {1e3 * (rtts - go_solve).mean():7.2f} ms  "
          f"({100 * (rtts - go_solve).sum() / rtts.sum():.0f}% of round trip)")
    print()

    print("4. END TO END -- simulator driven by each")
    local = run(sc, BatchedAssignment(30.0, LAM), FLEET)
    rp = RemoteBatchedAssignment(host=args.host, port=args.port,
                                 window_s=30.0, lam=LAM)
    remote = run(sc, rp, FLEET)
    rp.close()
    keys = ["served", "unserved_pct", "wait_all_p50_min", "wait_all_p90_min",
            "deadhead_mi_per_trip"]
    print(f"   {'metric':24s} {'python':>12s} {'go':>12s} {'delta':>10s}")
    for k in keys:
        a, b = local[k], remote[k]
        d = (b - a) / a * 100 if a else 0.0
        print(f"   {k:24s} {a:12.4f} {b:12.4f} {d:9.2f}%")
