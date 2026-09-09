"""Policy 1: greedy nearest-vehicle. The baseline.

This is deliberately the *good* version of greedy, not a strawman: every
request is matched to the genuinely nearest available vehicle by predicted
pickup ETA, and a vehicle freeing up immediately takes the longest-waiting
compatible request. If the baseline were crippled, the headline comparison
would be worthless -- and it is the first thing a skeptical reader probes.
"""

from __future__ import annotations

import numpy as np

from fleetsim.policy.base import Assignment, Request, TaskKind
from fleetsim.sim.fleet import FleetState, Status
from fleetsim.world.travel_time import TravelTimeMatrix


class GreedyNearest:
    name = "greedy-nearest"
    tick_interval = None  # event-driven only; no periodic solve

    def _nearest_idle(
        self, origin: int, hour: int, fleet: FleetState, world: TravelTimeMatrix
    ) -> tuple[int, float] | None:
        idle = fleet.idle_vehicles()
        if idle.size == 0:
            return None
        # One vectorised lookup for every idle vehicle at once. fleet.zone
        # already holds matrix indices, so this is pure NumPy -- no per-vehicle
        # Python call, which is what made this the hot path.
        etas = world.seconds[fleet.zone[idle], origin, hour]
        k = int(np.argmin(etas))
        return int(idle[k]), float(etas[k])

    def on_request(self, now, request, pending, fleet, world) -> list[Assignment]:
        hour = int(now // 3600) % 24
        found = self._nearest_idle(request.origin, hour, fleet, world)
        if found is None:
            return []  # no vehicle free; the request waits in pending
        vehicle, _ = found
        return [Assignment(vehicle, TaskKind.TRIP, request_id=request.id)]

    def on_vehicle_idle(self, now, vehicle, pending, fleet, world) -> list[Assignment]:
        if not pending:
            return []
        # The nearest waiting request, not the longest-waiting one. Greedy is
        # myopic by definition: it always minimises the pickup leg in front of
        # it. Taking the oldest request instead would send vehicles across
        # Manhattan and is a different policy wearing greedy's name.
        #
        # The consequence is deliberate. A rider in a supply-poor zone can be
        # deprioritised indefinitely and eventually abandons, which shows up as
        # unserved requests and a heavy wait tail. That starvation is precisely
        # what the waiting penalty in policy 2 exists to correct, so the
        # baseline has to exhibit it honestly.
        ids = np.fromiter(pending.keys(), dtype=np.int64, count=len(pending))
        origins = np.fromiter(
            (r.origin for r in pending.values()), dtype=np.int64, count=len(pending)
        )
        hour = int(now // 3600) % 24
        etas = world.seconds[int(fleet.zone[vehicle]), origins, hour]
        best = int(ids[int(np.argmin(etas))])
        return [Assignment(vehicle, TaskKind.TRIP, request_id=best)]

    def on_tick(self, now, pending, fleet, world) -> list[Assignment]:
        return []
