"""Layer 4: the discrete-event engine.

Pop the earliest event, advance the clock to it, apply its consequences, repeat.
The engine makes no dispatch decisions -- it only advances time. Every choice is
delegated to the policy, which is the entire reason four policies can be run
over byte-identical inputs and the difference attributed to the policy.

Heap entries are (time, seq, kind, a, b) with primitives only. The seq counter
is load-bearing: without it, equal-timestamp events fall through to comparing
payloads, which either raises or silently reorders between runs and makes the
fixed-seed golden run flake.
"""

from __future__ import annotations

import itertools
from heapq import heappop, heappush

import numpy as np

from fleetsim.policy.base import Assignment, Request, TaskKind
from fleetsim.sim.fleet import FleetState, Status
from fleetsim.sim.metrics import Metrics
from fleetsim.world.travel_time import TravelTimeMatrix

EV_REQUEST = 0
EV_PICKUP = 1
EV_DROPOFF = 2
EV_ABANDON = 3
EV_TICK = 4
EV_REPOSITION_ARRIVAL = 5


class Simulator:
    def __init__(
        self,
        requests: list[Request],
        fleet: FleetState,
        world: TravelTimeMatrix,
        policy,
        metrics: Metrics,
        abandon_after_s: float,
    ):
        self.requests = requests
        self.fleet = fleet
        self.world = world
        self.policy = policy
        self.metrics = metrics
        self.abandon_after_s = abandon_after_s

        self.pending: dict[int, Request] = {}
        self._leg: dict[int, tuple[float, float]] = {}  # vehicle -> deadhead (mi, s)
        self._heap: list[tuple] = []
        self._seq = itertools.count()
        self.now = 0.0
        self.events_processed = 0

    # -- heap ---------------------------------------------------------------

    def _push(self, t: float, kind: int, a: int = -1, b: int = -1) -> None:
        heappush(self._heap, (t, next(self._seq), kind, a, b))

    # -- assignment ---------------------------------------------------------

    def _apply(self, assignments: list[Assignment]) -> None:
        for asg in assignments:
            if asg.kind is TaskKind.REPOSITION:
                v = asg.vehicle
                if self.fleet.status[v] != Status.IDLE:
                    continue
                from_zone = int(self.fleet.zone[v])
                if from_zone == asg.target_zone:
                    continue
                hour = int(self.now // 3600) % 24
                secs = self.world.lookup(from_zone, asg.target_zone, hour)
                self.metrics.record_reposition(
                    self.now, self.world.distance(from_zone, asg.target_zone), secs
                )
                self.fleet.begin_reposition(v, asg.target_zone, self.now + secs)
                self._push(self.now + secs, EV_REPOSITION_ARRIVAL, v)
                continue
            if asg.kind is not TaskKind.TRIP:
                raise NotImplementedError(f"task {asg.kind!r} not supported")
            req = self.pending.get(asg.request_id)
            if req is None:
                continue  # already served or abandoned
            v = asg.vehicle
            if self.fleet.status[v] != Status.IDLE:
                continue  # stale assignment; the policy saw an older state

            from_zone = int(self.fleet.zone[v])
            hour = int(self.now // 3600) % 24
            deadhead_s = self.world.lookup(from_zone, req.origin, hour)
            deadhead_mi = self.world.distance(from_zone, req.origin)

            del self.pending[asg.request_id]
            self._leg[v] = (deadhead_mi, deadhead_s)
            self.fleet.dispatch(v, req.id, req.origin, self.now + deadhead_s)
            self._push(self.now + deadhead_s, EV_PICKUP, v, req.id)

    # -- main loop ----------------------------------------------------------

    def run(self, end_time: float) -> Metrics:
        for r in self.requests:
            self._push(r.request_time, EV_REQUEST, r.id)
            self._push(r.request_time + self.abandon_after_s, EV_ABANDON, r.id)

        if self.policy.tick_interval:
            t = self.requests[0].request_time if self.requests else 0.0
            while t <= end_time:
                self._push(t, EV_TICK)
                t += self.policy.tick_interval

        # The heap is drained rather than truncated at end_time. Cutting it off
        # would leave trips that were dispatched before midnight but land after
        # it neither served nor abandoned, making the denominator depend on
        # fleet size. The measurement window is controlled by the metrics'
        # warm-up and cooldown, not by where the loop stops.
        while self._heap:
            t, _, kind, a, b = heappop(self._heap)
            self.now = t
            self.events_processed += 1

            if kind == EV_REQUEST:
                req = self.requests[a]
                self.pending[req.id] = req
                self._apply(
                    self.policy.on_request(
                        t, req, self.pending, self.fleet, self.world
                    )
                )

            elif kind == EV_ABANDON:
                req = self.pending.pop(a, None)
                if req is not None:
                    self.metrics.record_abandon(req.request_time)

            elif kind == EV_PICKUP:
                req = self.requests[b]
                deadhead_mi, deadhead_s = self._leg.pop(a, (0.0, 0.0))
                self.metrics.record_pickup(
                    req.request_time, t - req.request_time, deadhead_mi, deadhead_s
                )
                hour = int(t // 3600) % 24
                trip_s = self.world.lookup(req.origin, req.dest, hour)
                self.fleet.begin_trip(a, req.dest, t + trip_s)
                self._push(t + trip_s, EV_DROPOFF, a, req.id)

            elif kind == EV_DROPOFF:
                req = self.requests[b]
                hour = int(t // 3600) % 24
                self.metrics.record_dropoff(
                    req.request_time,
                    self.world.distance(req.origin, req.dest),
                    self.world.lookup(req.origin, req.dest, hour),
                )
                self.fleet.release(a, t)
                self._apply(
                    self.policy.on_vehicle_idle(
                        t, a, self.pending, self.fleet, self.world
                    )
                )

            elif kind == EV_REPOSITION_ARRIVAL:
                self.fleet.release(a, t)
                self._apply(
                    self.policy.on_vehicle_idle(
                        t, a, self.pending, self.fleet, self.world
                    )
                )

            elif kind == EV_TICK:
                self._apply(
                    self.policy.on_tick(t, self.pending, self.fleet, self.world)
                )

        counted_s = max(0.0, end_time - self.metrics.warmup_until)
        self.metrics.set_fleet_exposure(self.fleet.n, counted_s)
        return self.metrics


def requests_from_frame(df, day) -> list[Request]:
    """One simulated day's demand, as seconds since midnight."""
    d = df[df["date"] == day].sort_values("request_datetime")
    midnight = np.datetime64(str(day)) 
    secs = (
        (d["request_datetime"].to_numpy().astype("datetime64[s]") - midnight)
        .astype("timedelta64[s]")
        .astype(float)
    )
    origins = d["PULocationID"].to_numpy()
    dests = d["DOLocationID"].to_numpy()
    return [
        Request(i, float(t), int(o), int(dd))
        for i, (t, o, dd) in enumerate(zip(secs, origins, dests))
    ]
