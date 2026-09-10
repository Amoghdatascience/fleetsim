"""Charging infrastructure: where the chargers are, and how many are free.

Siting is itself an optimisation. Chargers are placed by greedy k-median over
the travel-time matrix, weighted by demand, so each site minimises the
demand-weighted time for a vehicle to reach its nearest charger. Hand-picking
the busiest zones would put chargers exactly where vehicles are most valuable
and quietly flatter the charging policy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fleetsim import config


@dataclass
class ChargingNetwork:
    zones: np.ndarray  # matrix indices of zones with chargers
    capacity: np.ndarray  # chargers per site
    occupied: np.ndarray  # currently plugged in, per site

    @property
    def n_sites(self) -> int:
        return len(self.zones)

    @property
    def total_chargers(self) -> int:
        return int(self.capacity.sum())

    def free_sites(self) -> np.ndarray:
        """Site indices with at least one charger available."""
        return np.flatnonzero(self.occupied < self.capacity)

    def free_slots(self) -> int:
        return int((self.capacity - self.occupied).sum())

    def site_of_zone(self, zone_idx: int) -> int:
        hits = np.flatnonzero(self.zones == zone_idx)
        return int(hits[0]) if hits.size else -1

    def occupy(self, site: int) -> None:
        self.occupied[site] += 1

    def release(self, site: int) -> None:
        self.occupied[site] = max(0, self.occupied[site] - 1)

    def reset(self) -> None:
        self.occupied[:] = 0


def place_chargers(
    world,
    demand_by_zone: np.ndarray,
    n_sites: int = config.N_CHARGING_ZONES,
    per_site: int = config.CHARGERS_PER_ZONE,
    hour: int = 12,
) -> ChargingNetwork:
    """Greedy k-median: repeatedly add the site that most reduces the
    demand-weighted travel time from every zone to its nearest charger."""
    times = world.seconds[:, :, hour]  # (Z, Z) zone -> zone
    weights = demand_by_zone.astype(np.float64)
    weights = weights / weights.sum()

    # Zones whose travel times are mostly global fallback have no real trip
    # data -- Governors/Ellis/Liberty Island is Manhattan borough with no road
    # access. The fallback gives them plausible-looking average times, which
    # makes them look central to a k-median. They cannot host a charger.
    from fleetsim.world.travel_time import LEVEL_GLOBAL

    fallback_share = (world.level[:, :, hour] == LEVEL_GLOBAL).mean(axis=1)
    eligible = np.flatnonzero(fallback_share < 0.5)
    if len(eligible) < n_sites:
        eligible = np.arange(world.n_zones)

    chosen: list[int] = []
    best_to_site = np.full(world.n_zones, np.inf)
    for _ in range(n_sites):
        best_gain, best_site = -np.inf, -1
        for cand in eligible:
            if cand in chosen:
                continue
            improved = np.minimum(best_to_site, times[:, cand])
            gain = float((weights * (best_to_site - improved)).sum()) \
                if np.isfinite(best_to_site).any() \
                else -float((weights * improved).sum())
            if gain > best_gain:
                best_gain, best_site = gain, cand
        chosen.append(int(best_site))
        best_to_site = np.minimum(best_to_site, times[:, best_site])

    zones = np.array(sorted(chosen), dtype=np.int64)
    return ChargingNetwork(
        zones=zones,
        capacity=np.full(len(zones), per_site, dtype=np.int64),
        occupied=np.zeros(len(zones), dtype=np.int64),
    )
