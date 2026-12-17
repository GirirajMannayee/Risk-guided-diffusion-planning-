"""Run the experiments again and write the trial tables to reproduced/raw.

python scripts/run_experiments.py --part main --limit 50
Parts: main, validation, ablation, stress, closed, seeds, seeds_stress, gru, prior, predictors, train_gru,
sweeps, latency, checks, all. --limit uses only the first N scenarios of each set.
"""
import _path  # noqa: F401
import argparse
import os
import pickle
import time

import numpy as np
import pandas as pd

import predict
import sim
from experiments import (
    C0, RK, ablate, closed, descend, evaluate, feas, feats, futures, make_sets, metrics, mk, pred_scene, prior_value,
    rates, risk_mc, row, run_open, B,
)
from diffplan import Planner
from extras import export, replan_all, resolution

PL = ["Direct", "RRT*", "CHOMP", "CHOMP-MS", "CHOMP-MS+R", "MPC", "DDPM", "DDPM-G", "Oracle"]
STRESS = ("fast", "dense", "reversal", "noisy", "occl", "delay")
PARTS = ["main", "validation", "ablation", "stress", "closed", "seeds", "seeds_stress", "gru", "prior", "predictors", "sweeps", "latency", "checks"]

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument("--part", default="main", choices=PARTS + ["train_gru", "all"])
a.add_argument("--limit", type=int, default=None)
a.add_argument("--out", default="reproduced/raw")
k = a.parse_args()
os.makedirs(k.out, exist_ok=True)
t0 = time.time()
S = make_sets()
if k.limit:
    S = {n: v[: k.limit] for n, v in S.items()}
test, val = S["test"], S["val"]
pl = Planner("models/ddpm_s1.pkl")


def save(d, name):
    d.to_csv(f"{k.out}/{name}.csv", index=False)
    print(f"{name}: {len(d)} rows, {time.time() - t0:.0f} s", flush=True)


def stress(planners, names):
    r = []
    for seed, p in planners:
        for s in STRESS:
            d, _ = run_open(S[s], names, p, set_=s, prof=False)
            d["set"] = s
            if seed:
                d["seed"] = seed
            r.append(d)
    return pd.concat(r)


def part_main():
    d, _ = run_open(test, PL, pl)
    print(rates(d).to_string())
    save(d, "trials_main")


def part_validation():
    save(run_open(val, ["CHOMP-MS+R", "DDPM-G"], pl)[0], "trials_val")


def part_ablation():
    ps = Planner("models/ddpm_static.pkl")
    d = ablate(test, pl, ps)
    r = []
    for i, sc in enumerate(test):  # no motion information anywhere: static forecast and no risk ranking
        t = time.perf_counter()
        s, m, sd = pred_scene(sc, static=True)
        P = ps.plan(s, sc["qs"], sc["qg"], feats(sc, m, sd, False), 32, 5, 1.0, 10, rng=np.random.default_rng(i))
        r.append(row(sc, i, "Static, no risk ranking", evaluate(sc, P=P), time.perf_counter() - t))
    d = pd.concat([d, pd.DataFrame(r)])
    print(rates(d).to_string())
    save(d, "trials_ablation")


def part_stress():
    save(stress([(None, pl)], PL[1:8]), "trials_stress")


def part_closed():
    d, _ = closed(test, pl)
    print(rates(d).to_string())
    save(d, "trials_closed")


def part_seeds():
    r = []
    for seed in (1, 2, 3):
        d, _ = run_open(test, ["DDPM-G"], Planner(f"models/ddpm_s{seed}.pkl"))
        d["seed"] = seed
        r.append(d)
    save(pd.concat(r), "trials_seeds")


def part_seeds_stress():
    save(stress([(i, Planner(f"models/ddpm_s{i}.pkl")) for i in (2, 3)], ["DDPM-G"]), "trials_seeds_stress")


def part_gru():
    g = pickle.load(open("models/gru.pkl", "rb"))
    r = []
    for i, sc in enumerate(test):
        m, sd = predict.gru_scene(g, sc)
        s = mk(sc["stat"], sc["rad"], m, np.minimum(sd, 0.05))
        fut = futures(sc["hist"], sc["sigma"], rng=np.random.default_rng(i + 10**6))
        P = pl.plan(s, sc["qs"], sc["qg"], feats(sc, m, sd), 32, 5, 1.0, 10, rng=np.random.default_rng(i), fut=fut)
        r.append(row(sc, i, "GRU forecast", evaluate(sc, P=P), 0.0))
    save(pd.DataFrame(r), "trials_gru")


def part_prior():
    # recorded with a random-start spread of 0.8 rad, as in the stored table
    save(prior_value(val[:400], pl), "prior_value")


def part_train_gru():
    os.makedirs("reproduced/models", exist_ok=True)
    pickle.dump(predict.train_gru(), open("reproduced/models/gru.pkl", "wb"))


def part_predictors():
    g = pickle.load(open("models/gru.pkl", "rb"))
    h, y, s, kind, _, _ = predict.tracks(np.random.default_rng(909), 6000)
    groups = (("all", np.ones(6000, bool)), ("constant velocity", kind == 0), ("weave", kind == 1), ("turn", kind == 2))
    fn = {"Static hold": predict.static, "CV fit": predict.cvfit, "Kalman": predict.kalman, "GRU": lambda a_, b: predict.gru(g, a_, b)}
    rows = []
    for name, f in fn.items():
        m, sd = f(h, s)
        for group, mask in groups:
            for j, hz in enumerate(predict.HZ):
                e = (m - y)[mask, j]
                n = np.linalg.norm(e, axis=1)
                r = dict(pred=name, group=group, h=hz, n=int(mask.sum()), rmse=np.sqrt((n**2).mean()), mae=n.mean(), p95=np.percentile(n, 95))
                b = np.sqrt((n**2)[np.random.default_rng(1).integers(0, len(n), (1000, len(n)))].mean(1))
                r["lo"], r["hi"] = np.percentile(b, [2.5, 97.5])
                if sd is not None:
                    r["cov95"] = (np.abs(e) < 1.96 * sd[mask, j][:, None]).mean()
                    r["sd"] = sd[mask, j].mean()
                rows.append(r)
    save(pd.DataFrame(rows), "predictors")


def part_sweeps():
    """the sampling-budget, risk-weight and ranking sweeps with the final settings of all other parameters"""
    v = val[:300]
    one = lambda n, **c: rates(run_open(v, [n], pl, cfg=c, prof=False)[0]).iloc[0]
    save(pd.DataFrame([dict(M=M, steps=s, **one("DDPM-G", M=M, steps=s)) for M in (1, 2, 4, 8, 16, 32, 64) for s in (2, 3, 5, 10, 20)]), "sweep_val")
    r, w0 = [], sim.WP[0]
    for w in (0.0, 2.0, 5.0, 10.0, 30.0):
        sim.WP[0] = w
        r += [dict(wp=w, M=32, pl=n, **one(n)) for n in RK]
    sim.WP[0] = w0
    r += [dict(wp=w0, M=M, pl=n, **one(n, M=M)) for M in (8, 16, 64) for n in RK]
    save(pd.DataFrame(r), "sweep_risk")
    r = [("CHOMP-MS", dict(it_ms=i)) for i in (20, 40, 80, 160, 300)] + [("CHOMP-MS", dict(it_ms=80, sig=s)) for s in (0.5, 1.2)]
    r += [("CHOMP", dict(it_ch=i)) for i in (50, 100, 300, 600)] + [("RRT*", dict(rrt=i)) for i in (1000, 3000, 5500)]
    save(pd.DataFrame([dict(pl=n, cfg=str(c), **one(n, **c)) for n, c in r]), "sweep_base")


def part_latency():
    """run without other load on the machine"""
    w = test[:200]
    run_open(w[:10], PL[1:8], pl, prof=False)
    save(run_open(w, PL[1:8], pl, prof=False)[0], "latency")
    rows, clock = [], time.perf_counter
    for i, sc in enumerate(w):
        r = {}
        t = clock(); s, m, sd = pred_scene(sc); r["Kalman forecast"] = clock() - t
        t = clock(); ft = feats(sc, m, sd); r["Feature assembly"] = clock() - t
        t = clock(); P = pl.sample(s, sc["qs"], sc["qg"], ft, 32, 5, 1.0, rng=np.random.default_rng(i)); t1 = clock() - t
        t = clock(); pl.sample(s, sc["qs"], sc["qg"], ft, 32, 5, 0.0, rng=np.random.default_rng(i)); t2 = clock() - t
        r["Denoising network"], r["Risk guidance"] = t2, max(0, t1 - t2)
        t = clock(); P = descend(s, P, 10); r["Refinement"] = clock() - t
        t = clock(); fut = futures(sc["hist"], sc["sigma"]); feas(metrics(s, P)); risk_mc(P, fut, sc["rad"]); r["Filter, sampling and ranking"] = clock() - t
        rows.append(r)
    save(pd.DataFrame(rows) * 1e3, "latency_parts")
    save(closed(test[:400], pl, names=("DDPM-G",))[0], "latency_closed")


def part_checks():
    P = replan_all(test, pl)
    save(resolution(test, P), "resolution")
    save(export(test[:300], P[:300], d="reproduced/robot_programs"), "export")


print("settings", C0, "grid", B.shape)
for p in PARTS if k.part == "all" else [k.part]:
    globals()["part_" + p]()
