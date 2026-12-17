"""Scenario sets and the benchmark loops: open loop, ablation, prior value, receding horizon."""

import numpy as np
import pandas as pd
import time
from bench import *
import predict

RK = ("CHOMP-MS+R", "DDPM-G")
C0 = dict(
    M=32,
    steps=5,
    guide=1.0,
    refine=10,
    sig=0.5,
    it_ms=80,
    it_ch=100,
    rrt=3000,
    mpc_it=60,
    mpc_w=5.0,
    period=0.5,
)


def make_sets(n=1200, nv=600, ns=300):
    g = lambda seed, n, **k: (lambda r: [gen(r, **k) for _ in range(n)])(np.random.default_rng(seed))
    return dict(
        test=g(20261217, n),
        val=g(77, nv),
        fast=g(401, ns, speed=(0.6, 0.9)),
        dense=g(402, ns, nd=6),
        reversal=g(403, ns, kinds=((3,), (1.0,))),
        noisy=g(404, ns, noise=(0.03, 0.06)),
        occl=g(405, ns),
        delay=g(406, ns),
    )


def test_scene(i, seed=20261217):
    """scenario i of the test set, regenerated without building the complete set"""
    r = np.random.default_rng(seed)
    for _ in range(i + 1):
        sc = gen(r)
    return sc


OCC = np.array([True] * 11 + [False] * 10)


def kwp(name):
    return dict(valid=OCC) if name == "occl" else {}


def lagged(sc, d=0.2):
    """history as seen through a sensor with latency d (uncompensated): the newest sample is d old but is treated as current"""
    s = dict(sc)
    k = int(round(d / 0.05))
    s["hist"] = np.concatenate([np.repeat(sc["hist"][:, :1], k, 1), sc["hist"][:, :-k]], 1)
    return s


def row(sc, i, pl, r, lat, s=None, sd=None, Q=None):
    d = dict(
        scene=i,
        planner=pl,
        lat=lat * 1e3,
        **{k: r[k] for k in DKEY},
        count=len(sc["rad"]),
        posts=len(sc["stat"]),
        speed=sc["speed"].max(),
        noise=sc["sigma"],
        turn=int((sc["kind"] > 0).any()),
        direct=sc["direct"]
    )
    if Q is not None and s is not None:
        d.update(risk(s, Q, sd))
        d["perr"] = float(
            np.linalg.norm(np.ctypeslib.as_array(s.p)[: s.nd] - sc["true"][:, ::4], axis=-1).max()
        )
    return d


def run_open(S, names, pl, set_="test", cfg=None, prof=True, save=None, first=0):
    c = dict(C0, **(cfg or {}))
    R = []
    TR = {}
    for i, sc0 in enumerate(S, first):
        sc = lagged(sc0) if set_ == "delay" else sc0
        kv = kwp(set_)
        for nm in names:
            L.seed(C.c_ulonglong(i * 7 + 3))
            rng = np.random.default_rng(i)
            t0 = time.perf_counter()
            Q = P = None
            s, m, sd = pred_scene(sc, **kv)
            ft_ = (
                futures(sc["hist"], sc["sigma"], rng=np.random.default_rng(i + 10**6), valid=kv.get("valid"))
                if nm in RK and c.get("risk", True)
                else None
            )
            if nm == "Direct":
                P = min_jerk(sc["qs"], sc["qg"]).ravel()
            elif nm == "RRT*":
                Q = plan_rrt(s, sc["qs"], sc["qg"], c["rrt"])
            elif nm == "CHOMP":
                P = plan_chomp(s, sc["qs"], sc["qg"], c["it_ch"])
            elif nm.startswith("CHOMP-MS"):
                P = plan_ms(s, sc["qs"], sc["qg"], c["M"], c["it_ms"], c["sig"], fut=ft_)
            elif nm == "MPC":
                Q, _, ml = run_mpc(
                    sc0,
                    lag=0.2 if set_ == "delay" else 0.0,
                    iters=c["mpc_it"],
                    wcol=c["mpc_w"],
                    valid=kv.get("valid"),
                )
            elif nm.startswith("DDPM"):
                P = pl.plan(
                    s,
                    sc["qs"],
                    sc["qg"],
                    feats(sc, m, sd, pl.future),
                    c["M"],
                    c["steps"],
                    0.0 if nm == "DDPM" else c["guide"],
                    0 if nm == "DDPM" else c["refine"],
                    rng=rng,
                    fut=ft_,
                )
            elif nm == "Oracle":
                P = plan_ms(true_scene(sc0), sc["qs"], sc["qg"], 64, 300, 0.8)
            lat = time.perf_counter() - t0
            if nm == "MPC":
                lat = ml.mean()
            r = evaluate(sc0, Q=Q, P=P)
            Qw = Q if Q is not None else (B @ P.reshape(16, 6) if P is not None else None)
            d_ = row(sc0, i, nm, r, lat, s, sd, Qw if prof and nm != "MPC" else None)
            if ft_ is not None and P is not None:
                d_["pmc"], d_["psoft"] = [
                    x[0]
                    for x in risk_mc(
                        P,
                        futures(
                            sc["hist"],
                            sc["sigma"],
                            K=256,
                            rng=np.random.default_rng(i + 2 * 10**6),
                            valid=kv.get("valid"),
                        ),
                        sc["rad"],
                    )
                ]
            R.append(d_)
            if save and i in save:
                TR[(i, nm)] = Qw
    return pd.DataFrame(R), TR


def ablate(S, pl, pls, cfg=None):
    """re-executed ablations on the same scenes"""
    c = dict(C0, **(cfg or {}))
    R = []
    V = [
        "Full",
        "Static snapshot",
        "No guidance",
        "No refinement",
        "No guidance, no refinement",
        "No uncertainty margin",
        "No risk ranking",
        "No feasibility filter",
        "Single candidate",
    ]
    for i, sc in enumerate(S):
        for v in V:
            p = pls if v == "Static snapshot" else pl
            rng = np.random.default_rng(i)
            t0 = time.perf_counter()
            s, m, sd = pred_scene(
                sc, static=v == "Static snapshot", kap=0.0 if v == "No uncertainty margin" else 1.0
            )
            P = p.plan(
                s,
                sc["qs"],
                sc["qg"],
                feats(sc, m, sd, p.future),
                1 if v == "Single candidate" else c["M"],
                c["steps"],
                0.0 if "No guidance" in v else c["guide"],
                0 if "refinement" in v else c["refine"],
                filt=v != "No feasibility filter",
                rng=rng,
                fut=(
                    None
                    if v == "No risk ranking"
                    else futures(sc["hist"], sc["sigma"], rng=np.random.default_rng(i + 10**6))
                ),
            )
            lat = time.perf_counter() - t0
            r = evaluate(sc, P=P)
            R.append(row(sc, i, v, r, lat))
    return pd.DataFrame(R)


def prior_value(S, pl, its=(0, 5, 10, 20, 40, 80, 160, 300), M=32):
    """share of feasible candidates and success against refinement iterations for three initialisers"""
    R = []
    for i, sc in enumerate(S):
        s, m, sd = pred_scene(sc)
        L.seed(C.c_ulonglong(i + 1))
        rng = np.random.default_rng(i)
        ft = feats(sc, m, sd)
        I = {
            "Random restarts": rinit(sc["qs"], sc["qg"], M, 0.8),
            "Diffusion prior": pl.sample(s, sc["qs"], sc["qg"], ft, M, 10, 0.0, rng=rng),
            "Risk-guided diffusion": pl.sample(s, sc["qs"], sc["qg"], ft, M, 10, 1.0, rng=rng),
        }
        for k, P0 in I.items():
            for it in its:
                P = descend(s, P0, it) if it else P0
                j, Mx, f = select(s, P)
                st = evaluate(sc, P=None if j is None else P[j])["status"]
                R.append(
                    dict(
                        scene=i,
                        init=k,
                        it=it,
                        feas=f.mean(),
                        found=int(f.any()),
                        status=st,
                        cost=rank_cost(Mx)[j] if j is not None else np.nan,
                    )
                )
    return pd.DataFrame(R)


def closed(S, pl, names=("CHOMP", "CHOMP-MS+R", "DDPM-G"), cfg=None, trace=None, cv=None):
    c = dict(C0, **(cfg or {}))
    R = []
    TR = {}
    for i, sc in enumerate(S):
        s0, m0, sd0 = pred_scene(sc)
        f0_ = futures(sc["hist"], sc["sigma"], rng=np.random.default_rng(i + 10**6))
        for nm in names:
            L.seed(C.c_ulonglong(i * 7 + 3))
            rng = np.random.default_rng(i)
            qs, qg = sc["qs"], sc["qg"]
            b0 = min_jerk(qs, qg)[2:14]
            if nm == "CHOMP":
                P = plan_chomp(s0, qs, qg, c["it_ch"])
                fn = lambda s, tn, fk, cur, m, sd: descend(s, cur[None], 150, f0=fk)
            elif nm == "CHOMP-MS+R":
                P = plan_ms(s0, qs, qg, c["M"], c["it_ms"], c["sig"], fut=f0_)

                def fn(s, tn, fk, cur, m, sd):
                    Z = rinit(qs, qg, c["M"], 0.5) - rinit(qs, qg, 1, 0.5)
                    Y = cur[None] + Z
                    Y = Y.reshape(-1, 16, 6)
                    Y[:, : 2 + fk] = cur.reshape(16, 6)[: 2 + fk]
                    Y[0] = cur.reshape(16, 6)
                    return descend(s, Y.reshape(-1, 96), 150, f0=fk)

            else:
                P = pl.plan(
                    s0,
                    qs,
                    qg,
                    feats(sc, m0, sd0),
                    c["M"],
                    c["steps"],
                    c["guide"],
                    c["refine"],
                    rng=rng,
                    fut=f0_,
                )

                def fn(s, tn, fk, cur, m, sd):
                    m2 = m.copy()
                    k0 = int(np.argmax(TW >= tn - 1e-9))
                    m2[:, :k0] = m[:, k0 : k0 + 1]
                    ft = feats(sc, m2, sd)
                    kn = (cur.reshape(16, 6)[2:14] - b0) / XS_
                    A = pl.sample(
                        s,
                        qs,
                        qg,
                        ft,
                        8,
                        5,
                        c["guide"],
                        rng=rng,
                        x0=kn[None].astype(np.float32),
                        start=0.4,
                        known=kn.astype(np.float32),
                        fk=fk,
                    )
                    D_ = pl.sample(
                        s,
                        qs,
                        qg,
                        ft,
                        c["M"] - 9,
                        c["steps"],
                        c["guide"],
                        rng=rng,
                        known=kn.astype(np.float32),
                        fk=fk,
                    )
                    return descend(s, np.vstack([cur[None], A, D_]), c["refine"], f0=fk)

            P1, lat, ts = rh(sc, fn, P, c["period"])
            r = eval_rh(sc, P1, ts)
            d = row(sc, i, nm, r, np.mean(lat) if lat else np.nan)
            d["nrep"] = len(lat)
            d["latmax"] = max(lat) * 1e3 if lat else np.nan
            R.append(d)
            if trace and i in trace:
                TR[(i, nm)] = (P, P1)
    return pd.DataFrame(R), TR


from ddpm import XS as XS_


def rates(df, by="planner"):
    g = df.groupby(by, sort=False)
    return pd.DataFrame(
        dict(
            n=g.size(),
            succ=g.status.apply(lambda x: (x == 1).mean() * 100),
            coll=g.status.apply(lambda x: (x == 2).mean() * 100),
            noplan=g.status.apply(lambda x: (x == 0).mean() * 100),
            goal=g.status.apply(lambda x: (x == 3).mean() * 100),
            stop=g.status.apply(lambda x: (x == 4).mean() * 100),
            clear=g.clear.median() * 1e3,
            path=g.path.mean(),
            acc=g.acc.mean(),
            lat=g.lat.median(),
        )
    ).round(2)
