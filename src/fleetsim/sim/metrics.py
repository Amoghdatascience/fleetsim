"""Layer 6: streaming KPI aggregation.

Nothing here retains per-event history. Wait times go into a fixed-width
histogram, everything else into running counters, so memory is constant in the
number of simulated events rather than linear. History accumulation is what
kills long runs, and the fix has to be in place before runs get long.

Wait is reported as a distribution, not just a mean: batching improves the mean
by making a few riders wait much longer, so a mean alone hides the exact
failure mode the headline technique introduces.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class StreamingHistogram:
    """Fixed-bin histogram. Constant memory, ~bin_width percentile resolution."""

    __slots__ = ("bin_width", "bins", "count", "total", "max_seen")

    def __init__(self, bin_width: float = 5.0, max_value: float = 7200.0):
        self.bin_width = bin_width
        self.bins = np.zeros(int(max_value / bin_width) + 2, dtype=np.int64)
        self.count = 0
        self.total = 0.0
        self.max_seen = 0.0

    def add(self, value: float) -> None:
        i = min(int(value / self.bin_width), len(self.bins) - 1)
        self.bins[i] += 1
        self.count += 1
        self.total += value
        if value > self.max_seen:
            self.max_seen = value

    @property
    def mean(self) -> float:
        return self.total / self.count if self.count else float("nan")

    def as_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """Bin centres and counts, for plotting without retaining raw values."""
        centres = (np.arange(len(self.bins)) + 0.5) * self.bin_width
        return centres, self.bins.copy()

    def percentile(self, q: float) -> float:
        if not self.count:
            return float("nan")
        target = q * self.count
        cum = np.cumsum(self.bins)
        i = int(np.searchsorted(cum, target))
        return (i + 0.5) * self.bin_width


@dataclass
class Metrics:
    """Counters are recorded only after warm-up; the simulation still runs
    before it, so vehicles are already in a plausible state when counting starts."""

    warmup_until: float = 0.0
    # Requests arriving after this are simulated but not counted: they may not
    # have time to resolve before the run ends, which would otherwise leave the
    # denominator dependent on fleet size and make configurations
    # non-comparable. Symmetric with warm-up at the other end.
    count_until: float = float("inf")

    served: int = 0
    abandoned: int = 0
    wait: StreamingHistogram = field(default_factory=StreamingHistogram)

    # Wait over ALL requests, with an abandoned rider contributing the wait at
    # which they gave up. Comparing served-only wait across policies is
    # survivor bias: a policy that abandons more riders looks better because
    # the riders it failed are absent from its own statistic. Every frontier
    # is plotted on this metric, not on `wait`.
    wait_all: StreamingHistogram = field(default_factory=StreamingHistogram)
    abandon_after_s: float = 900.0

    deadhead_miles: float = 0.0
    revenue_miles: float = 0.0
    deadhead_seconds: float = 0.0
    revenue_seconds: float = 0.0
    # Repositioning miles are empty miles too. Reporting only pickup deadhead
    # would make repositioning look free; it is not, it buys wait with fuel.
    reposition_miles: float = 0.0
    reposition_seconds: float = 0.0
    repositions: int = 0
    # Charging takes a vehicle offline. The miles driven to reach a charger are
    # empty miles like any other; the time plugged in is capacity withdrawn
    # from the fleet, which is the cost the pseudo-request has to price.
    charge_sessions: int = 0
    charge_seconds: float = 0.0
    charge_deadhead_miles: float = 0.0
    stranded: int = 0

    _vehicle_seconds: float = 0.0

    def counting(self, t: float) -> bool:
        return self.warmup_until <= t < self.count_until

    def record_pickup(self, request_time: float, wait_s: float,
                      deadhead_mi: float, deadhead_s: float) -> None:
        if not self.counting(request_time):
            return
        self.served += 1
        self.wait.add(wait_s)
        self.wait_all.add(wait_s)
        self.deadhead_miles += deadhead_mi
        self.deadhead_seconds += deadhead_s

    def record_dropoff(self, request_time: float, miles: float, seconds: float) -> None:
        if not self.counting(request_time):
            return
        self.revenue_miles += miles
        self.revenue_seconds += seconds

    def record_abandon(self, request_time: float) -> None:
        if not self.counting(request_time):
            return
        self.abandoned += 1
        self.wait_all.add(self.abandon_after_s)

    def record_reposition(self, now: float, miles: float, seconds: float) -> None:
        if not self.counting(now):
            return
        self.repositions += 1
        self.reposition_miles += miles
        self.reposition_seconds += seconds

    def record_charge(self, now: float, seconds: float, deadhead_mi: float) -> None:
        if not self.counting(now):
            return
        self.charge_sessions += 1
        self.charge_seconds += seconds
        self.charge_deadhead_miles += deadhead_mi

    def record_stranded(self, now: float) -> None:
        """A vehicle that ran out of range mid-leg. Should be zero; if it is
        not, the reserve is too small or the policy is charging too late."""
        if not self.counting(now):
            return
        self.stranded += 1

    def set_fleet_exposure(self, n_vehicles: int, seconds: float) -> None:
        self._vehicle_seconds = n_vehicles * seconds

    def summary(self) -> dict:
        requests = self.served + self.abandoned
        empty_mi = (
            self.deadhead_miles + self.reposition_miles + self.charge_deadhead_miles
        )
        total_mi = empty_mi + self.revenue_miles
        return {
            "requests": requests,
            "served": self.served,
            "unserved": self.abandoned,
            "unserved_pct": 100 * self.abandoned / requests if requests else 0.0,
            "wait_mean_min": self.wait.mean / 60,
            "wait_p50_min": self.wait.percentile(0.50) / 60,
            "wait_p90_min": self.wait.percentile(0.90) / 60,
            "wait_p99_min": self.wait.percentile(0.99) / 60,
            "wait_max_min": self.wait.max_seen / 60,
            "wait_all_mean_min": self.wait_all.mean / 60,
            "wait_all_p50_min": self.wait_all.percentile(0.50) / 60,
            "wait_all_p90_min": self.wait_all.percentile(0.90) / 60,
            "wait_all_p99_min": self.wait_all.percentile(0.99) / 60,
            "deadhead_miles": self.deadhead_miles,
            "revenue_miles": self.revenue_miles,
            "deadhead_pct_of_miles": 100 * self.deadhead_miles / total_mi
            if total_mi
            else 0.0,
            "reposition_miles": self.reposition_miles,
            "repositions": self.repositions,
            "empty_miles": empty_mi,
            "empty_pct_of_miles": 100 * empty_mi / total_mi if total_mi else 0.0,
            "empty_mi_per_trip": empty_mi / self.served if self.served else 0.0,
            "charge_sessions": self.charge_sessions,
            "charge_deadhead_miles": self.charge_deadhead_miles,
            "charging_pct": 100 * self.charge_seconds / self._vehicle_seconds
            if self._vehicle_seconds
            else 0.0,
            "stranded": self.stranded,
            "deadhead_mi_per_trip": self.deadhead_miles / self.served
            if self.served
            else 0.0,
            "utilization_pct": 100 * self.revenue_seconds / self._vehicle_seconds
            if self._vehicle_seconds
            else 0.0,
        }
