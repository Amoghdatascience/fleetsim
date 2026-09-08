"""Layer 5: the dispatch policy interface.

Deliberately shaped for the last rung of the ladder, not the first. Policies 3
and 4 add repositioning and charging as *tasks competing for the same vehicles*,
so an interface built around policy 1's needs would be rewritten twice -- and
those rewrites would land exactly when conditions need to be held constant for
comparison.

Rungs 2-4 are structurally identical: build a cost matrix, solve it, return
assignments. Only the rows and columns change. That is why one interface holds.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from fleetsim.sim.fleet import FleetState
    from fleetsim.world.travel_time import TravelTimeMatrix


class TaskKind(IntEnum):
    TRIP = 0
    REPOSITION = 1  # policy 3
    CHARGE = 2  # policy 4


@dataclass(slots=True)
class Assignment:
    vehicle: int
    kind: TaskKind
    request_id: int = -1  # TRIP
    target_zone: int = -1  # REPOSITION / CHARGE


@dataclass(slots=True)
class Request:
    id: int
    request_time: float
    origin: int
    dest: int


class DispatchPolicy(Protocol):
    """Three hooks, because that is what the four rungs actually need.

    Greedy acts on arrival and on a vehicle freeing up, and never ticks.
    Batched queues on arrival and does all its work on the tick. Repositioning
    and charging also belong on the tick.
    """

    name: str
    tick_interval: float | None  # seconds between on_tick calls, None for never

    def on_request(
        self, now: float, request: Request, pending: dict[int, Request],
        fleet: "FleetState", world: "TravelTimeMatrix",
    ) -> list[Assignment]: ...

    def on_vehicle_idle(
        self, now: float, vehicle: int, pending: dict[int, Request],
        fleet: "FleetState", world: "TravelTimeMatrix",
    ) -> list[Assignment]: ...

    def on_tick(
        self, now: float, pending: dict[int, Request],
        fleet: "FleetState", world: "TravelTimeMatrix",
    ) -> list[Assignment]: ...
