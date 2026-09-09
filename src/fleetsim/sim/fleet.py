"""Layer 3: fleet state.

Vehicles do not move continuously. A vehicle in transit is a record saying
"will be in zone Z at time T" -- there is no position in between, and nothing
ever needs to ask for one. That is what event-driven means in practice.

State lives in parallel NumPy arrays rather than one object per vehicle. All
access goes through this class, so the representation can change without
touching call sites, and vectorised queries ("travel time from every idle
vehicle to zone Z") come for free.
"""

from __future__ import annotations

from enum import IntEnum

import numpy as np


class Status(IntEnum):
    IDLE = 0
    EN_ROUTE = 1  # dispatched, driving empty to the rider (deadhead)
    ON_TRIP = 2  # rider on board
    REPOSITIONING = 3  # driving empty to where demand is expected


class FleetState:
    __slots__ = ("zone", "status", "free_at", "assigned_request", "n", "_zone_ids")

    def __init__(self, n: int, zone_ids: np.ndarray, initial_zones: np.ndarray):
        self.n = n
        self._zone_ids = zone_ids
        # zone is a *matrix index*, not a zone ID: the vehicle's current zone
        # when idle, or its destination while moving. There is no meaningful
        # position mid-leg. Storing indices keeps the hot loop out of Python.
        self.zone = initial_zones.astype(np.int32)
        self.status = np.zeros(n, dtype=np.uint8)
        self.free_at = np.zeros(n, dtype=np.float64)
        self.assigned_request = np.full(n, -1, dtype=np.int64)

    @classmethod
    def seeded_by_demand(
        cls, n: int, zone_ids: np.ndarray, pickup_counts: np.ndarray, seed: int
    ) -> "FleetState":
        """Place vehicles in proportion to historical pickup demand.

        Uniform placement would spend the first simulated hour correcting an
        obviously wrong distribution, which shows up as a warm-up transient in
        every KPI. Seeding from demand shortens that, and the warm-up window
        discards what is left.
        """
        rng = np.random.default_rng(seed)
        p = pickup_counts.astype(np.float64)
        p = p / p.sum()
        return cls(n, zone_ids, rng.choice(len(zone_ids), size=n, p=p))

    def idle_vehicles(self) -> np.ndarray:
        return np.flatnonzero(self.status == Status.IDLE)

    def n_idle(self) -> int:
        return int((self.status == Status.IDLE).sum())

    def dispatch(self, vehicle: int, request_id: int, pickup_zone: int,
                 arrives_at: float) -> None:
        self.status[vehicle] = Status.EN_ROUTE
        self.zone[vehicle] = pickup_zone
        self.free_at[vehicle] = arrives_at
        self.assigned_request[vehicle] = request_id

    def begin_trip(self, vehicle: int, dest_zone: int, arrives_at: float) -> None:
        self.status[vehicle] = Status.ON_TRIP
        self.zone[vehicle] = dest_zone
        self.free_at[vehicle] = arrives_at

    def begin_reposition(self, vehicle: int, target_zone: int,
                         arrives_at: float) -> None:
        """A repositioning vehicle is not interruptible in this model: it
        completes the move even if a request appears next to it en route. That
        makes repositioning look slightly worse than it could, which is the
        safe direction for a policy being argued for."""
        self.status[vehicle] = Status.REPOSITIONING
        self.zone[vehicle] = target_zone
        self.free_at[vehicle] = arrives_at

    def release(self, vehicle: int, now: float) -> None:
        self.status[vehicle] = Status.IDLE
        self.free_at[vehicle] = now
        self.assigned_request[vehicle] = -1
