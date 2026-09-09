"""Policy 2: batched min-cost assignment. The headline result.

Requests accumulate over a window of W seconds. On each tick every waiting
request is matched against every idle vehicle by solving a bipartite
min-cost assignment, rather than committing each request to a vehicle the
instant it arrives.

The trade is direct: a longer window sees more of the problem and finds better
matches, but every rider in it waits longer for the solve. Sweeping W traces
that frontier, which is the point of the project.

Cost
----
    cost[i][j] = eta(vehicle j -> request i) - lam * elapsed_wait(i)

The second term is a priority bonus, not a penalty added to the objective. In a
min-cost matching with more requests than vehicles the solver chooses *which*
riders to serve, and on pickup ETA alone it will always prefer whoever is
closest -- so a rider in a supply-poor zone is passed over indefinitely and
eventually abandons. Subtracting elapsed wait makes a long-waiting rider
progressively cheaper to serve.

lam is dimensionless (both terms are seconds) and spans the two degenerate
policies: lam = 0 is pure match quality with no fairness, and large lam
approaches first-come-first-served with no regard for distance. It is swept
rather than assumed, because a single assumed value makes the published
frontier one arbitrary slice through a two-dimensional space.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from fleetsim.policy.base import Assignment, TaskKind


class BatchedAssignment:
    def __init__(
        self,
        window_s: float = 30.0,
        lam: float = 0.0,
        max_pickup_eta_s: float = 1200.0,
        max_requests_per_solve: int = 3000,
    ):
        self.window_s = window_s
        self.lam = lam
        self.max_pickup_eta_s = max_pickup_eta_s
        self.max_requests_per_solve = max_requests_per_solve
        self.tick_interval = window_s
        # Instrumentation for the latency budget: a window is only deployable
        # if the solve fits inside it.
        self.solve_count = 0
        self.max_problem_size = (0, 0)
        # Solve time only, excluding the event loop around it. A window is
        # deployable only if the solve fits inside it.
        self.solve_seconds_total = 0.0
        self.solve_seconds_max = 0.0

    @property
    def name(self) -> str:
        return f"batched(W={self.window_s:g}s,lam={self.lam:g})"

    def on_request(self, now, request, pending, fleet, world) -> list[Assignment]:
        return []  # queue only; all work happens on the tick

    def on_vehicle_idle(self, now, vehicle, pending, fleet, world) -> list[Assignment]:
        return []  # a freed vehicle waits for the next solve

    def on_tick(self, now, pending, fleet, world) -> list[Assignment]:
        if not pending:
            return []
        idle = fleet.idle_vehicles()
        if idle.size == 0:
            return []

        reqs = list(pending.values())
        if len(reqs) > self.max_requests_per_solve:
            reqs.sort(key=lambda r: r.request_time)
            reqs = reqs[: self.max_requests_per_solve]

        hour = int(now // 3600) % 24
        vi = np.fromiter(
            (world.idx(int(z)) for z in fleet.zone[idle]), dtype=np.int64,
            count=idle.size,
        )
        oi = np.fromiter(
            (world.idx(r.origin) for r in reqs), dtype=np.int64, count=len(reqs)
        )

        # (n_requests, n_vehicles)
        eta = world.seconds[vi[:, None], oi[None, :], hour].T
        elapsed = np.fromiter(
            (now - r.request_time for r in reqs), dtype=np.float64, count=len(reqs)
        )
        cost = eta - self.lam * elapsed[:, None]

        self.solve_count += 1
        self.max_problem_size = max(self.max_problem_size, (len(reqs), idle.size))

        t0 = time.perf_counter()
        rows, cols = linear_sum_assignment(cost)
        dt = time.perf_counter() - t0
        self.solve_seconds_total += dt
        self.solve_seconds_max = max(self.solve_seconds_max, dt)

        out = []
        for r, c in zip(rows, cols):
            # A long-waiting rider can otherwise pull a vehicle from across the
            # borough, which no operator would dispatch. Those riders stay
            # queued for a nearer vehicle instead.
            if eta[r, c] > self.max_pickup_eta_s:
                continue
            out.append(
                Assignment(int(idle[c]), TaskKind.TRIP, request_id=reqs[r].id)
            )
        return out
