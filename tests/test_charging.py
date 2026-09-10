"""Policy 4, including the structural bug that made charging urgency inert."""

from __future__ import annotations

import numpy as np
import pytest

from fleetsim import config
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.charging import JointCharging, NaiveThresholdCharging

from conftest import BALANCED_FLEET

FAST_FLEET = BALANCED_FLEET
SLOW_FLEET = 5000


def test_chargers_are_not_sited_in_zones_without_road_access(world, net):
    """Governors/Ellis/Liberty Island is Manhattan borough with no road access.
    Its travel times are all global fallback, which makes it look central to a
    k-median -- the same way the fallback once produced a 78-minute same-zone
    trip in Battery Park."""
    from fleetsim.world.travel_time import LEVEL_GLOBAL

    for z in net.zones:
        share = (world.level[z, :, 12] == LEVEL_GLOBAL).mean()
        assert share < 0.5, f"zone index {z} has no real trip data"


def test_joint_solve_charges_closer_than_the_threshold(peak, sim, net, depleted_soc):
    """The mechanism. A fixed threshold fires wherever the vehicle happens to
    be; the joint solve takes a charger while one is near, so it drives a
    fraction of the distance to do it."""
    n, _ = sim(peak, NaiveThresholdCharging(net, 30, 0.0), FAST_FLEET,
               charging=net, soc_range=depleted_soc)
    j, _ = sim(peak, JointCharging(net, 30, 0.0), FAST_FLEET,
               charging=net, soc_range=depleted_soc)
    per_naive = n["charge_deadhead_miles"] / n["charge_sessions"]
    per_joint = j["charge_deadhead_miles"] / j["charge_sessions"]
    assert per_joint < per_naive / 2


def test_charging_is_declined_when_it_is_not_worth_the_trip(peak, sim, net):
    """Regression guard for a real structural bug.

    linear_sum_assignment matches min(rows, cols). With more idle vehicles than
    rows, every charging slot is filled on every tick no matter its cost, and
    the urgency term only chooses *which* vehicle goes -- never whether anyone
    should. Staying idle costs nothing, so a charging row is worth taking only
    when its cost is negative. Before that test existed the policy opened 13,679
    sessions in a day instead of 2,969.
    """
    r, policy = sim(peak, JointCharging(net, 30, 0.0), FAST_FLEET, charging=net)
    assert r["charge_sessions"] < net.total_chargers * 6
    assert max(policy.soc_at_charge) < 0.6, "something plugged in while nearly full"


def test_charger_capacity_is_respected(peak, sim, net, depleted_soc):
    sim(peak, JointCharging(net, 30, 0.0), FAST_FLEET, charging=net,
        soc_range=depleted_soc)
    assert (net.occupied <= net.capacity).all()
    assert (net.occupied >= 0).all()


def test_no_vehicle_runs_flat_with_a_charging_policy(peak, sim, net, depleted_soc):
    r, _ = sim(peak, JointCharging(net, 30, 0.0), FAST_FLEET, charging=net,
               soc_range=depleted_soc)
    assert r["stranded"] == 0


@pytest.mark.slow
def test_without_a_charging_policy_vehicles_strand(full_day, sim, real_net):
    """The control. Batteries deplete, vehicles fall below the dispatch
    reserve, and demand goes unserved even at a fleet size that otherwise
    serves everything. Needs a full day: over three hours a normally-charged
    fleet barely depletes."""
    plain, _ = sim(full_day, BatchedAssignment(30, 0.0), SLOW_FLEET, charging=real_net)
    charged, _ = sim(full_day, NaiveThresholdCharging(real_net, 30, 0.0), SLOW_FLEET,
                     charging=real_net)
    assert plain["unserved_pct"] > 4.0
    assert charged["unserved_pct"] < 0.5


@pytest.mark.slow
def test_joint_solve_drives_fewer_empty_miles_than_the_threshold(full_day, sim, real_net):
    """The README's headline comparison. Only holds in the steady state a full
    day produces: seeded from a depleted fleet, both policies charge everything
    at once and the ordering does not hold."""
    naive, _ = sim(full_day, NaiveThresholdCharging(real_net, 30, 0.0), SLOW_FLEET,
                   charging=real_net)
    joint, _ = sim(full_day, JointCharging(real_net, 30, 0.0), SLOW_FLEET, charging=real_net)
    assert joint["empty_mi_per_trip"] < naive["empty_mi_per_trip"]
    assert joint["unserved_pct"] <= naive["unserved_pct"] + 0.01


@pytest.mark.slow
def test_joint_solve_charges_earlier_but_closer(full_day, sim, real_net):
    naive_r, naive = sim(full_day, NaiveThresholdCharging(real_net, 30, 0.0),
                         SLOW_FLEET, charging=real_net)
    joint_r, joint = sim(full_day, JointCharging(real_net, 30, 0.0), SLOW_FLEET,
                         charging=real_net)
    assert np.mean(joint.soc_at_charge) > np.mean(naive.soc_at_charge)
    assert joint_r["charge_sessions"] > naive_r["charge_sessions"]
    assert joint_r["charge_deadhead_miles"] < naive_r["charge_deadhead_miles"]
