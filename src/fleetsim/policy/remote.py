"""A dispatch policy that calls the Go service instead of solving locally.

This is the production path: the same batched min-cost assignment, but decided
by `dispatchd` over RPC rather than by scipy in-process. Running the simulator
against it is what makes the parity claim testable -- the offline numbers and
the online dispatcher are then the same policy, checked, rather than two
implementations assumed to agree.

Connections are kept alive. A fresh TCP handshake per solve would dominate the
latency measurement and would not resemble how a real dispatcher is called.
"""

from __future__ import annotations

import json
from http.client import HTTPConnection

import numpy as np

from fleetsim.policy.base import Assignment, TaskKind
from fleetsim.policy.batched import BatchedAssignment


class RemoteBatchedAssignment(BatchedAssignment):
    def __init__(self, host: str = "127.0.0.1", port: int = 8081,
                 window_s: float = 30.0, lam: float = 0.0, timeout: float = 30.0,
                 **kw):
        super().__init__(window_s=window_s, lam=lam, **kw)
        self.host, self.port, self.timeout = host, port, timeout
        self._conn: HTTPConnection | None = None
        self.rpc_seconds_total = 0.0
        self.remote_solve_seconds_total = 0.0

    @property
    def name(self) -> str:
        return f"remote-batched(W={self.window_s:g}s,lam={self.lam:g})"

    def _post(self, payload: dict) -> dict:
        body = json.dumps(payload)
        for attempt in (0, 1):
            try:
                if self._conn is None:
                    self._conn = HTTPConnection(self.host, self.port,
                                                timeout=self.timeout)
                self._conn.request(
                    "POST", "/assign", body,
                    {"Content-Type": "application/json",
                     "Content-Length": str(len(body))},
                )
                resp = self._conn.getresponse()
                data = resp.read()
                if resp.status != 200:
                    raise RuntimeError(f"dispatchd {resp.status}: {data[:200]!r}")
                return json.loads(data)
            except (OSError, RuntimeError):
                # A dropped keep-alive is normal; anything else fails loudly on
                # the retry rather than silently degrading to local solving.
                self._conn = None
                if attempt:
                    raise
        raise AssertionError("unreachable")

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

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
        payload = {
            "hour": hour,
            "lambda": self.lam,
            "max_pickup_eta_s": self.max_pickup_eta_s,
            "requests": [
                {"id": int(r.id), "origin": int(r.origin),
                 "elapsed_s": float(now - r.request_time)}
                for r in reqs
            ],
            "vehicles": [
                {"id": int(v), "zone": int(z)}
                for v, z in zip(idle, fleet.zone[idle])
            ],
        }

        import time as _time
        t0 = _time.perf_counter()
        out = self._post(payload)
        self.rpc_seconds_total += _time.perf_counter() - t0
        self.remote_solve_seconds_total += out.get("solve_us", 0) / 1e6

        self.solve_count += 1
        self.max_problem_size = max(self.max_problem_size, (len(reqs), int(idle.size)))
        return [
            Assignment(int(a["vehicle"]), TaskKind.TRIP, request_id=int(a["request"]))
            for a in out["assignments"]
        ]
