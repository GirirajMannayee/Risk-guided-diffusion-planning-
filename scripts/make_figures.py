"""Draw all figures of the manuscript from data/raw and the stored models into reproduced/figures (600 dpi)."""
import _path  # noqa: F401
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import experiments as X  # noqa: E402
import fig_graphical as G  # noqa: E402
import fig_results as F  # noqa: E402
import figstyle  # noqa: E402
import sim  # noqa: E402
from analysis import paired  # noqa: E402
from stats_all import calib  # noqa: E402

NUMBER = {  # name used in the code -> number in the manuscript
    "Fig01_robot_model": 1, "Fig02_workflow": 2, "Fig03_denoiser": 3, "Fig04_scenarios": 4, "Fig05_training": 5,
    "Fig06_denoising": 6, "Fig07_prediction": 7, "Fig09_outcomes": 8, "Fig08_execution": 9, "Fig10_paired_differences": 10,
    "Fig11_clearance": 11, "Fig13_joint_profiles": 12, "Fig14_prior_value": 13, "Fig15_sampling_budget": 14, "Fig16_ablation": 15,
    "Fig17_speed_density": 16, "Fig18_failure_surface": 17, "Fig19_stress_radar": 18, "Fig20_calibration": 19,
    "Fig21_receding_horizon": 20, "Fig22_failure_causes": 21, "Fig12_latency": 22, "Fig23_tradeoff": 23, "Fig24_export_resolution": 24,
}


def failure_causes(d):
    r = []
    for p in ("CHOMP-MS+R", "MPC", "DDPM-G"):
        f = d[d.planner == p]
        c = f[f.status == 2]
        r += [
            (p, "Manoeuvring obstacle scene", ((c.cls == 0) & (c.turn == 1)).sum()), (p, "Straight-motion scene", ((c.cls == 0) & (c.turn == 0)).sum()),
            (p, "Fixture contact", (c.cls == 1).sum()), (p, "No feasible candidate", (f.status == 0).sum()), (p, "Goal not reached", (f.status == 3).sum()),
        ]
    return pd.DataFrame(r, columns=["planner", "cause", "n"])


def main():
    T = X.make_sets()["test"]
    pl = X.Planner("models/ddpm_s1.pkl")
    d, cl = F.rd("trials_main"), F.rd("trials_closed")
    tr = {}
    for i, names in ((8, ["DDPM-G"]), (3, ["RRT*", "CHOMP-MS", "DDPM-G"])):
        for n in names:  # same seeds as the benchmark
            s, m, sd = sim.pred_scene(T[i])
            sim.L.seed(sim.C.c_ulonglong(i * 7 + 3))
            fut = sim.futures(T[i]["hist"], T[i]["sigma"], rng=np.random.default_rng(i + 10**6))
            qs, qg, c = T[i]["qs"], T[i]["qg"], X.C0
            if n == "RRT*":
                tr[(i, n)] = sim.plan_rrt(s, qs, qg, c["rrt"])
            elif n == "CHOMP-MS":
                tr[(i, n)] = sim.B @ sim.plan_ms(s, qs, qg, c["M"], c["it_ms"], c["sig"]).reshape(16, 6)
            else:
                P = pl.plan(s, qs, qg, X.feats(T[i], m, sd), c["M"], c["steps"], c["guide"], c["refine"], rng=np.random.default_rng(i), fut=fut)
                tr[(i, n)] = sim.B @ P.reshape(16, 6)
    F.fig01(), F.fig02(), F.fig03()
    F.f_scen(T), F.f_train(), F.f_denoise(T[8], pl, 8, sim, X), F.f_pred(), F.f_strip(T[8], tr[(8, "DDPM-G")], sim)
    F.f_outcome(), F.f_forest(paired(d, "DDPM-G", F.PL[:-1])), F.f_ridge(), F.f_ecdf(), F.f_profiles(T[3], tr, 3, sim)
    F.f_prior(), F.f_contour(), F.f_ablation(), F.f_heat(), F.f_surface(), F.f_radar()
    yt, o, _, _, _ = calib("DDPM-G")
    F.f_calib(o["cal"][0], yt, None, o["raw"][0]), F.f_slope(), F.f_alluvial(failure_causes(d)), F.f_pareto(), F.f_export()
    i, sc = 33, T[33]
    s, m, sd = sim.pred_scene(sc)
    fut = sim.futures(sc["hist"], sc["sigma"], rng=np.random.default_rng(i + 10**6))
    b, P, _, f = pl.plan(s, sc["qs"], sc["qg"], X.feats(sc, m, sd), 32, 5, 1.0, 10, rng=np.random.default_rng(i), fut=fut, ret=True)
    Q = [sim.B @ b.reshape(16, 6)] + [sim.B @ p.reshape(16, 6) for p, ok in zip(P, f) if ok][:18]
    r = lambda q, p, k: (q[q.planner == p].status == k).mean() * 100
    bars = [(n, r(q, p, 1), r(q, p, 2), c) for n, q, p, c in (
        ("CHOMP", d, "CHOMP", F.COL["CHOMP"]), ("ST-RRT*", d, "RRT*", F.COL["RRT*"]), ("MPC", d, "MPC", F.COL["MPC"]),
        ("RG-DDPM", d, "DDPM-G", "#D9666A"), ("RG-DDPM,\nreplanned", cl, "DDPM-G", "#C1272D"))]
    G.graphical(sc, Q, fut, bars, sim)
    for name, n in NUMBER.items():
        os.replace(f"{figstyle.OUT}/{name}.jpg", f"{figstyle.OUT}/Fig_{n:02d}.jpg")
    print("figures written to", figstyle.OUT)


if __name__ == "__main__":
    main()
