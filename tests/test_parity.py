"""Python/Go dispatch parity.

The two implementations must agree on the *objective*, because both claim to
solve the same optimisation. They are not required to agree on individual
dispatches, and they do not: zone-quantised costs tie constantly, roughly a
fifth of pairings differ, and both are optimal. A parity test asserting
identical assignments would fail forever for no real reason; one asserting only
equal cost would pass while the two paths dispatched different vehicles all day.
Both properties are pinned, with the divergence bounded rather than forbidden.

Skipped unless the Go binary is built: `cd dispatchd && go build -o dispatchd .`
"""

from __future__ import annotations

import json
import socket
import subprocess
import time
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from conftest import BALANCED_FLEET
from fleetsim import config
from fleetsim.experiment import run
from fleetsim.policy.batched import BatchedAssignment
from fleetsim.policy.remote import RemoteBatchedAssignment
from fleetsim.world import export

BINARY = config.ROOT / "dispatchd" / "dispatchd"
MAX_PAIR_DIVERGENCE = 0.40  # observed ~20%; this bounds it, it does not bless it


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def dispatchd(peak):
    if not BINARY.exists():
        pytest.skip(f"{BINARY} not built (cd dispatchd && go build -o dispatchd .)")
    matrix_path = export.write(peak.world)
    port = _free_port()
    proc = subprocess.Popen(
        [str(BINARY), "--matrix", str(matrix_path), "--addr", f"127.0.0.1:{port}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    for _ in range(100):
        try:
            c = HTTPConnection("127.0.0.1", port, timeout=1)
            c.request("GET", "/healthz")
            if c.getresponse().status == 200:
                c.close()
                break
            c.close()
        except OSError:
            time.sleep(0.05)
    else:
        proc.kill()
        pytest.fail("dispatchd did not become healthy")
    yield port
    proc.terminate()
    proc.wait(timeout=10)


def _payload(peak, hour=8, lam=0.0, n_req=40, n_veh=120):
    rng = np.random.default_rng(3)
    Z = peak.world.n_zones
    return {
        "hour": hour, "lambda": lam, "max_pickup_eta_s": 0.0,
        "requests": [{"id": i, "origin": int(rng.integers(Z)),
                      "elapsed_s": float(rng.uniform(0, 600))}
                     for i in range(n_req)],
        "vehicles": [{"id": 1000 + j, "zone": int(rng.integers(Z))}
                     for j in range(n_veh)],
    }


def _local(world, payload):
    reqs, vehs = payload["requests"], payload["vehicles"]
    oi = np.array([r["origin"] for r in reqs])
    vi = np.array([v["zone"] for v in vehs])
    el = np.array([r["elapsed_s"] for r in reqs])
    cost = (world.seconds[vi[:, None], oi[None, :], payload["hour"]].T.astype(float)
            - payload["lambda"] * el[:, None])
    rows, cols = linear_sum_assignment(cost)
    return cost, dict(zip(rows.tolist(), cols.tolist())), float(cost[rows, cols].sum())


def _remote(port, payload):
    body = json.dumps(payload)
    c = HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("POST", "/assign", body,
              {"Content-Type": "application/json", "Content-Length": str(len(body))})
    out = json.loads(c.getresponse().read())
    c.close()
    return out


def test_service_is_healthy(dispatchd, peak):
    c = HTTPConnection("127.0.0.1", dispatchd, timeout=5)
    c.request("GET", "/healthz")
    resp = c.getresponse()
    body = resp.read().decode()
    c.close()
    assert resp.status == 200
    assert str(peak.world.n_zones) in body


def test_both_solvers_reach_the_same_objective(dispatchd, peak):
    """The property that actually matters. Both claim optimality, so total cost
    must agree -- across 30 real solves it agreed to the last bit."""
    for hour in (3, 8, 12, 18):
        for lam in (0.0, 0.5):
            payload = _payload(peak, hour=hour, lam=lam)
            _, _, py_total = _local(peak.world, payload)
            out = _remote(dispatchd, payload)
            assert out["total_cost"] == pytest.approx(py_total, abs=1e-6), \
                f"hour={hour} lam={lam}"


def test_assignments_diverge_but_stay_bounded(dispatchd, peak):
    """They pick different optimal assignments, because zone-quantised costs tie
    constantly. Documented and bounded, not forbidden."""
    payload = _payload(peak)
    _, py_pairs, _ = _local(peak.world, payload)
    out = _remote(dispatchd, payload)
    v_col = {v["id"]: j for j, v in enumerate(payload["vehicles"])}
    r_row = {r["id"]: i for i, r in enumerate(payload["requests"])}
    go_pairs = {r_row[a["request"]]: v_col[a["vehicle"]] for a in out["assignments"]}

    assert len(go_pairs) == len(py_pairs)
    differing = sum(1 for row, col in py_pairs.items() if go_pairs.get(row) != col)
    assert differing / len(py_pairs) <= MAX_PAIR_DIVERGENCE


def test_simulator_kpis_agree_within_a_band(dispatchd, peak):
    """End to end: the divergence above moves fleet KPIs by a few percent, not
    by an amount that would change any conclusion."""
    local = run(peak, BatchedAssignment(30.0, 0.0), BALANCED_FLEET)
    policy = RemoteBatchedAssignment(port=dispatchd, window_s=30.0, lam=0.0)
    remote = run(peak, policy, BALANCED_FLEET)
    policy.close()

    assert remote["wait_all_p50_min"] == pytest.approx(
        local["wait_all_p50_min"], rel=0.02)
    assert remote["deadhead_mi_per_trip"] == pytest.approx(
        local["deadhead_mi_per_trip"], rel=0.02)
    assert remote["unserved_pct"] == pytest.approx(local["unserved_pct"], abs=0.5)


def test_service_rejects_out_of_range_zones(dispatchd, peak):
    payload = _payload(peak)
    payload["requests"][0]["origin"] = peak.world.n_zones + 5
    c = HTTPConnection("127.0.0.1", dispatchd, timeout=5)
    body = json.dumps(payload)
    c.request("POST", "/assign", body,
              {"Content-Type": "application/json", "Content-Length": str(len(body))})
    resp = c.getresponse()
    c.close()
    assert resp.status == 400
