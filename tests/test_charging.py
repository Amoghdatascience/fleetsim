"""Policy 4 behaviour, including the structural bug that made urgency inert."""

from __future__ import annotations

import numpy as np
import pytest

from fleetsim import config
from fleetsim.data.prepare import load_slice
from fleetsim.experiment import Scenario, run
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.charging import JointCharging, NaiveThresholdCharging
from fleetsim.world.charging import place_chargers

FLEET = 5000


@pytest.fixture(scope="module")
def sc():
    return Scenario.load()


@pytest.fixture(scope="module")
def net(sc):
    df = load_slice()
    counts = df[df["split"] == "train"]["PULocationID"].value_counts()
    demand = np.array([counts.get(int(z), 1) for z in sc.world.zone_ids])
    return place_chargers(sc.world, demand)


def test_chargers_are_not_sited_in_zones_without_road_access(sc, net):
    """Governors/Ellis/Liberty Island is Manhattan borough with no road access.
    Its travel times are all global fallback, which makes it look central to a
    k-median -- the same way the fallback once produced a 78-minute same-zone
    trip in Battery Park."""
    from fleetsim.world.travel_time import LEVEL_GLOBAL

    for z in net.zones:
        share = (sc.world.level[z, :, 12] == LEVEL_GLOBAL).mean()
        assert share < 0.5, f"zone index {z} has no real trip data"


def test_without_a_charging_policy_vehicles_strand(sc, net):
    """The control. Batteries deplete, vehicles fall below the dispatch
    reserve, and demand goes unserved even at a fleet size that otherwise
    serves everything."""
    plain = run(sc, BatchedAssignment(30, 0.0), FLEET, charging=net)
    charged = run(sc, NaiveThresholdCharging(net, 30, 0.0), FLEET, charging=net)
    assert plain["unserved_pct"] > 4.0
    assert charged["unserved_pct"] < 0.5


def test_joint_solve_drives_fewer_empty_miles_than_the_threshold(sc, net):
    naive = run(sc, NaiveThresholdCharging(net, 30, 0.0), FLEET, charging=net)
    joint = run(sc, JointCharging(net, 30, 0.0), FLEET, charging=net)
    assert joint["empty_mi_per_trip"] < naive["empty_mi_per_trip"]
    assert joint["unserved_pct"] <= naive["unserved_pct"] + 0.01


def test_joint_solve_charges_earlier_but_closer(sc, net):
    """The mechanism. A fixed threshold fires wherever the vehicle happens to
    be; the joint solve takes a charger while one is near, so it plugs in at a
    higher state of charge and drives a fraction of the distance to do it."""
    naive = NaiveThresholdCharging(net, 30, 0.0)
    joint = JointCharging(net, 30, 0.0)
    n = run(sc, naive, FLEET, charging=net)
    j = run(sc, joint, FLEET, charging=net)

    assert np.mean(joint.soc_at_charge) > np.mean(naive.soc_at_charge)
    per_naive = n["charge_deadhead_miles"] / n["charge_sessions"]
    per_joint = j["charge_deadhead_miles"] / j["charge_sessions"]
    assert per_joint < per_naive / 2
    assert j["charge_sessions"] > n["charge_sessions"]
    assert j["charge_deadhead_miles"] < n["charge_deadhead_miles"]


def test_charging_is_declined_when_it_is_not_worth_the_trip(sc, net):
    """Regression guard for a real structural bug.

    linear_sum_assignment matches min(rows, cols). With more idle vehicles than
    rows, every charging slot is filled on every tick no matter its cost, and
    the urgency term only chooses *which* vehicle goes -- never whether anyone
    should. Staying idle costs nothing, so a charging row is worth taking only
    when its cost is negative. Before that test existed the joint policy opened
    13,679 sessions in a day instead of 2,969.
    """
    joint = JointCharging(net, 30, 0.0)
    r = run(sc, joint, FLEET, charging=net)
    assert r["charge_sessions"] < 2 * net.total_chargers * 24
    # Nothing should plug in while nearly full.
    assert max(joint.soc_at_charge) < 0.6


def test_charger_capacity_is_respected(sc, net):
    joint = JointCharging(net, 30, 0.0)
    run(sc, joint, FLEET, charging=net)
    assert (net.occupied <= net.capacity).all()
    assert (net.occupied >= 0).all()


def test_no_vehicle_runs_flat_with_a_charging_policy(sc, net):
    r = run(sc, JointCharging(net, 30, 0.0), FLEET, charging=net)
    assert r["stranded"] == 0
