"""Checks of the robot model, the scenario generator, the planner and the stored results."""
import itertools
import pickle

import numpy as np
import pandas as pd
import pytest

import sim
from experiments import run_open, test_scene as make_scene
from diffplan import Planner

J = [f"J{i}" for i in range(1, 7)]


def dh_tool(q):
    """tool position from the kinematic parameters of Table 2; joint 2 is measured from the vertical"""
    par = [(0.050, -90, 0.330), (0.330, 0, 0), (0.035, -90, 0), (0, 90, 0.335), (0, -90, 0), (0, 0, 0.200)]
    T = np.eye(4)
    for i, (a, al, d) in enumerate(par):
        t, al = q[i] - (np.pi / 2 if i == 1 else 0), np.radians(al)
        c, s, ca, sa = np.cos(t), np.sin(t), np.cos(al), np.sin(al)
        T = T @ np.array([[c, -s * ca, s * sa, a * c], [s, c * ca, -c * sa, a * s], [0, sa, ca, d], [0, 0, 0, 1]])
    return T[:3, 3]


def test_kinematics_agree_with_the_parameter_table():
    rng = np.random.default_rng(0)
    for _ in range(200):
        q = rng.uniform(-1, 1, 6) * np.array([2.9, 1.7, 1.3, 3.2, 2.0, 3.2])
        assert np.allclose(sim.fkp(q)[4], dh_tool(q), atol=1e-9)


def test_spline_basis_is_a_partition_of_unity():
    assert np.allclose(sim.B.sum(1), 1) and (sim.B >= -1e-12).all()


def test_scenarios_regenerate_from_the_seed():
    t = pd.read_csv("data/scenarios/scenarios.csv").query("set == 'test'").set_index("scene")
    for i in (0, 25):
        sc = make_scene(i)
        assert np.allclose(sc["qs"], t.loc[i, [f"start_{j}_rad" for j in J]].astype(float), atol=1e-6)
        assert np.allclose(sc["qg"], t.loc[i, [f"goal_{j}_rad" for j in J]].astype(float), atol=1e-6)


def test_stored_plans_give_the_stored_outcomes():
    p = pd.read_csv("data/trajectories/rgddpm_control_points.csv")
    d = pd.read_csv("data/raw/trials_main.csv").query("planner == 'DDPM-G'").set_index("scene")
    r = np.random.default_rng(20261217)
    for i in range(60):
        sc = sim.gen(r)
        P = p[p.scene == i][[f"{j}_rad" for j in J]].values
        e = sim.evaluate(sc, P=P.ravel() if len(P) else None)
        assert e["status"] == d.status[i]
        assert len(P) == 0 or abs(e["clear"] - d.clear[i]) < 1e-5


def test_planner_repeats_stored_outcomes():
    r = np.random.default_rng(20261217)
    now, _ = run_open([sim.gen(r) for _ in range(12)], ["CHOMP-MS+R", "DDPM-G"], Planner("models/ddpm_s1.pkl"), prof=False)
    m = now.merge(pd.read_csv("data/raw/trials_main.csv"), on=["scene", "planner"])
    assert len(m) == 24 and (m.status_x == m.status_y).mean() >= 0.95  # rounding differs slightly between processors


@pytest.mark.parametrize("planner,success,collision", [("DDPM-G", 1064, 63), ("CHOMP-MS+R", 1054, 76), ("MPC", 1000, 128), ("RRT*", 891, 222)])
def test_headline_counts(planner, success, collision):
    d = pd.read_csv("data/raw/trials_main.csv").query("planner == @planner")
    assert (len(d), (d.status == 1).sum(), (d.status == 2).sum()) == (1200, success, collision)


def test_trial_tables_are_complete():
    for f, n in dict(trials_main=9, trials_ablation=10, trials_closed=3).items():
        d = pd.read_csv(f"data/raw/{f}.csv")
        assert not d.duplicated(["scene", "planner"]).any() and len(d) == 1200 * n
        assert d.loc[d.status == 1, "clear"].gt(0).all() and d.loc[d.status == 2, "clear"].le(0).all()


def test_network_size():
    def size(x):
        return sum(map(size, x.values() if isinstance(x, dict) else x)) if isinstance(x, (dict, list, tuple)) else np.size(x)

    assert size(pickle.load(open("models/ddpm_s1.pkl", "rb"))["p"]) == 359834


def test_gradient_of_the_planning_cost():
    sc = make_scene(0)
    s, _, _ = sim.pred_scene(sc)
    P = (sim.min_jerk(sc["qs"], sc["qg"]) + np.pad(np.random.default_rng(1).normal(0, 0.1, (12, 6)), ((2, 2), (0, 0)))).copy()

    def f(X, G=None):
        G = np.zeros(96) if G is None else G
        c = np.zeros(1)
        # obstacle and limit part of the cost; the smoothness weight is zero
        sim.L.costgrad_batch(sim.C.byref(s), sim.ptr(X), 1, sim.D(0.08), 1, sim.D(0.0), sim.D(1.0), sim.ptr(G), sim.ptr(c))
        return c[0]

    g = np.zeros(96)
    assert f(P, g) > 0
    for k, j in itertools.product((3, 7, 11), (0, 2, 4)):
        A, B = P.copy(), P.copy()
        A[k, j] += 1e-6
        B[k, j] -= 1e-6
        assert (f(A) - f(B)) / 2e-6 == pytest.approx(g.reshape(16, 6)[k, j], rel=1e-3, abs=1e-3)
