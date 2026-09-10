"""Policy 4: charging.

Two ways to decide when a vehicle plugs in.

`NaiveThresholdCharging` is the baseline every operator starts with: below 20%
state of charge, go to the nearest free charger. It is a rule about the
vehicle alone -- it cannot know whether that vehicle is the only one near a
cluster of waiting riders.

`JointCharging` is the spec's idea: a charging slot becomes another row in the
same min-cost matrix as the rider requests, so a vehicle is assigned to a
charger or to a rider by one optimisation rather than by two rules that do not
talk to each other.

Pricing
-------
The urgency term below only says how much a *particular vehicle* wants to
charge, as a function of how depleted it is. It says nothing about whether the
fleet can spare it -- and it does not have to. That is the point of the joint
solve: if a vehicle is the only one near waiting riders, sending it to a
charger forces those riders onto worse vehicles, which raises the objective,
and the solver declines. The opportunity cost is priced by the optimisation
itself, not by a hand-tuned constant.

The measured shadow price -- the objective delta from allowing charging at all
-- is sampled and reported as a diagnostic, so the mechanism is visible rather
than asserted.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from fleetsim import config
from fleetsim.policy.base import Assignment, TaskKind
from fleetsim.policy.batched import BatchedAssignment

# Large enough to dominate any pickup ETA, so a nearly-empty vehicle always
# takes a charger when one is reachable.
URGENCY_MAX_S = 3600.0
# Fraction of usable range below which urgency starts to bite.
URGENCY_ONSET = 0.35
# Cost added to a rider row for a vehicle below the dispatch reserve, which
# makes it effectively unassignable to a rider without excluding it from the
# charging rows in the same matrix.
UNDISPATCHABLE_PENALTY = 1e7


def _usable(range_mi: np.ndarray) -> np.ndarray:
    span = config.BATTERY_RANGE_MILES - config.MIN_DISPATCH_RANGE_MILES
    return np.clip((range_mi - config.MIN_DISPATCH_RANGE_MILES) / span, 0.0, 1.0)


def charge_urgency(range_mi: np.ndarray) -> np.ndarray:
    """Seconds of ETA a vehicle will 'pay' to reach a charger. Zero when full,
    URGENCY_MAX_S at the reserve, rising quadratically in between."""
    shortfall = np.clip(1.0 - _usable(range_mi) / URGENCY_ONSET, 0.0, 1.0)
    return URGENCY_MAX_S * shortfall**2


class ChargingMixin:
    """Shared plumbing: the network, and where each vehicle's nearest charger is."""

    def attach(self, network) -> None:
        self.network = network

    def _charge_targets(self, world) -> np.ndarray:
        return self.network.zones


class NaiveThresholdCharging(BatchedAssignment, ChargingMixin):
    """Baseline: charge below a fixed state of charge, nearest free site."""

    def __init__(self, network, window_s: float = 30.0, lam: float = 0.0,
                 threshold: float = config.NAIVE_CHARGE_THRESHOLD, **kw):
        super().__init__(window_s=window_s, lam=lam, **kw)
        self.network = network
        self.threshold = threshold
        self.soc_at_charge: list[float] = []

    @property
    def name(self) -> str:
        return f"naive-charge({self.threshold:.0%},W={self.window_s:g}s)"

    def on_tick(self, now, pending, fleet, world) -> list[Assignment]:
        out = super().on_tick(now, pending, fleet, world)
        committed = {a.vehicle for a in out}

        limit = config.BATTERY_RANGE_MILES * self.threshold
        idle = fleet.idle_vehicles()
        low = [v for v in idle if int(v) not in committed and fleet.range_mi[v] <= limit]
        if not low:
            return out

        hour = int(now // 3600) % 24
        free = self.network.free_sites()
        if free.size == 0:
            return out
        remaining = {int(s): int(self.network.capacity[s] - self.network.occupied[s])
                     for s in free}

        for v in low:
            sites = [s for s, n in remaining.items() if n > 0]
            if not sites:
                break
            zones = self.network.zones[sites]
            etas = world.seconds[int(fleet.zone[v]), zones, hour]
            k = int(np.argmin(etas))
            site = sites[k]
            remaining[site] -= 1
            self.soc_at_charge.append(
                float(fleet.range_mi[v]) / config.BATTERY_RANGE_MILES
            )
            out.append(
                Assignment(int(v), TaskKind.CHARGE, target_zone=int(zones[k]))
            )
        return out


class JointCharging(BatchedAssignment, ChargingMixin):
    """Charging slots as extra rows in the rider assignment matrix."""

    def __init__(self, network, window_s: float = 30.0, lam: float = 0.0,
                 measure_shadow_every: int = 50, **kw):
        super().__init__(window_s=window_s, lam=lam, **kw)
        self.network = network
        self.measure_shadow_every = measure_shadow_every
        self._solves = 0
        self.shadow_samples: list[float] = []
        self.soc_at_charge: list[float] = []

    @property
    def name(self) -> str:
        return f"joint-charge(W={self.window_s:g}s,lam={self.lam:g})"

    def on_tick(self, now, pending, fleet, world) -> list[Assignment]:
        idle = fleet.idle_vehicles()
        if idle.size == 0:
            return []

        free = self.network.free_sites()
        slots: list[int] = []
        for s in free:
            n = int(self.network.capacity[s] - self.network.occupied[s])
            slots.extend([int(s)] * n)
        if not pending and not slots:
            return []

        reqs = list(pending.values())
        if len(reqs) > self.max_requests_per_solve:
            reqs.sort(key=lambda r: r.request_time)
            reqs = reqs[: self.max_requests_per_solve]

        hour = int(now // 3600) % 24
        vi = fleet.zone[idle]
        rng_mi = fleet.range_mi[idle]

        blocks = []
        # Rider rows. A vehicle below the reserve is priced out rather than
        # removed, so it stays available to the charging rows in this matrix.
        if reqs:
            oi = np.fromiter((r.origin for r in reqs), dtype=np.int64, count=len(reqs))
            eta = world.seconds[vi[:, None], oi[None, :], hour].T
            elapsed = np.fromiter(
                (now - r.request_time for r in reqs), dtype=np.float64, count=len(reqs)
            )
            rider = eta - self.lam * elapsed[:, None]
            rider = rider + UNDISPATCHABLE_PENALTY * (
                rng_mi <= config.MIN_DISPATCH_RANGE_MILES
            )[None, :]
            blocks.append(rider)

        # Charging rows: reaching the charger, discounted by how badly this
        # vehicle needs it. Scarcity is priced by the solve, not here.
        if slots:
            site_zones = self.network.zones[np.array(slots, dtype=np.int64)]
            charge_eta = world.seconds[vi[:, None], site_zones[None, :], hour].T
            blocks.append(charge_eta - charge_urgency(rng_mi)[None, :])

        cost = np.vstack(blocks)
        n_rider = len(reqs) if reqs else 0

        self.solve_count += 1
        self._solves += 1
        rows, cols = linear_sum_assignment(cost)

        # Diagnostic: what does allowing charging actually cost the rider side?
        if (
            slots and n_rider
            and self.measure_shadow_every
            and self._solves % self.measure_shadow_every == 0
        ):
            r2, c2 = linear_sum_assignment(cost[:n_rider])
            rider_only = cost[:n_rider][r2, c2].sum()
            joint_rider = sum(
                cost[r, c] for r, c in zip(rows, cols) if r < n_rider
            )
            n_charging = sum(1 for r in rows if r >= n_rider)
            if n_charging:
                self.shadow_samples.append(
                    float(joint_rider - rider_only) / n_charging
                )

        out = []
        for r, c in zip(rows, cols):
            v = int(idle[c])
            if r < n_rider:
                if cost[r, c] >= UNDISPATCHABLE_PENALTY:
                    continue
                if world.seconds[vi[c], reqs[r].origin, hour] > self.max_pickup_eta_s:
                    continue
                out.append(Assignment(v, TaskKind.TRIP, request_id=reqs[r].id))
            else:
                # Staying idle is always available at cost 0, so a charging row
                # is only worth taking when its cost is negative -- when the
                # vehicle's urgency exceeds the trip to reach the charger.
                #
                # Without this test the urgency term is inert in exactly the way
                # lambda was: linear_sum_assignment matches min(rows, cols), so
                # with more idle vehicles than rows every charger is filled every
                # tick and urgency only chooses *which* vehicle goes, never
                # whether anyone should. Modelling the idle option as explicit
                # zero-cost rows would be equivalent but makes the matrix
                # (requests + slots + vehicles) x vehicles, which is far too
                # large to solve at this cadence.
                if cost[r, c] >= 0.0:
                    continue
                site = slots[r - n_rider]
                self.soc_at_charge.append(
                    float(fleet.range_mi[v]) / config.BATTERY_RANGE_MILES
                )
                out.append(
                    Assignment(v, TaskKind.CHARGE,
                               target_zone=int(self.network.zones[site]))
                )
        return out
