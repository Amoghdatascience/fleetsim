"""TLC LocationID <-> travel-time matrix index.

The simulator stores zones as matrix indices (0..66 in `world.zone_ids`
order); the forecaster is trained on LocationIDs. Every forecast handed to the
simulator goes through this mapping, and nowhere else.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fleetsim.world.travel_time import TravelTimeMatrix


@dataclass(frozen=True)
class ZoneMap:
    zone_ids: tuple[int, ...]  # matrix order

    @classmethod
    def from_world(cls, world: TravelTimeMatrix | None = None) -> "ZoneMap":
        world = world if world is not None else TravelTimeMatrix.load()
        return cls(tuple(int(z) for z in world.zone_ids))

    @property
    def n(self) -> int:
        return len(self.zone_ids)

    def index(self, location_id: int) -> int:
        return self.zone_ids.index(int(location_id))

    def location_id(self, index: int) -> int:
        return self.zone_ids[int(index)]

    def to_index_array(self, location_ids) -> np.ndarray:
        lut = {z: i for i, z in enumerate(self.zone_ids)}
        return np.array([lut[int(z)] for z in location_ids], dtype=np.int64)
