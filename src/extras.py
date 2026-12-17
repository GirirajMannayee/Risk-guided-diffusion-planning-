"""Checks on collision-grid resolution and on exported teach-pendant programs."""

import numpy as np
import pandas as pd
import os
import tempfile
from experiments import *
from scipy.optimize import minimize
from scipy.interpolate import interp1d


def replan_all(S, pl, n=None):
    out = []
    for i, sc in enumerate(S[:n]):
        s, m, sd = pred_scene(sc)
        out.append(
            pl.plan(
                s,
                sc["qs"],
                sc["qg"],
                feats(sc, m, sd),
                C0["M"],
                C0["steps"],
                C0["guide"],
                C0["refine"],
                rng=np.random.default_rng(i),
                fut=futures(sc["hist"], sc["sigma"], rng=np.random.default_rng(i + 10**6)),
            )
        )
    return out


def resolution(S, Ps, ns=(9, 17, 33, 65, 129, 257, 513, 1025)):
    R = []
    for i, (sc, P) in enumerate(zip(S, Ps)):
        if P is None:
            continue
        for n in ns:
            u = np.linspace(0, 1, n)
            Q = basis(u) @ P.reshape(16, 6)
            pos = np.stack(
                [np.stack([np.interp(u * TH, TD, o[:, d]) for d in range(3)], 1) for o in sc["true"]]
            )
            t0 = time.perf_counter()
            m, _ = dense(Q, sc["stat"], sc["rad"], pos)
            R.append(dict(scene=i, n=n, clear=m, us=(time.perf_counter() - t0) * 1e6))
    return pd.DataFrame(R)


def write_ls(path, Q, dt, name):
    D = np.degrees(Q)
    L = [f"/PROG  {name}", "/ATTR", 'COMMENT\t\t= "RG-DDPM export";', "/APPL", "/MN"]
    for k in range(len(Q)):
        L.append(
            f"{k+1:4d}:J P[{k+1}] {max(1, int(round(dt*1000)))}msec CNT100    ;"
            if 0 < k < len(Q) - 1
            else f"{k+1:4d}:J P[{k+1}] {max(1, int(round(dt*1000)))}msec FINE    ;"
        )
    L.append("/POS")
    for k in range(len(Q)):
        L += (
            [f"P[{k+1}]{{", "   GP1:", "\tUF : 0, UT : 1,"]
            + [
                "\t" + ",\t".join(f"J{j+1}= {D[k, j]:9.3f} deg" for j in r) + ("," if r[-1] < 5 else "")
                for r in ((0, 1, 2), (3, 4, 5))
            ]
            + ["};"]
        )
    L.append("/END")
    open(path, "w").write("\n".join(L) + "\n")


def read_ls(path):
    import re

    t = open(path).read().split("/POS")[1]
    v = np.array([float(x) for x in re.findall(r"J\d= *(-?[\d.]+) deg", t)])
    return np.radians(v.reshape(-1, 6))


def export(S, Ps, ns=(9, 17, 33, 65), d="data/tp"):
    os.makedirs(d, exist_ok=True)
    R = []
    for i, (sc, P) in enumerate(zip(S, Ps)):
        if P is None:
            continue
        Q = BD @ P.reshape(16, 6)
        T0 = np.array([fkp(q)[4] for q in Q])
        c0, _ = dense(Q, sc["stat"], sc["rad"], sc["true"])
        for n in ns:
            u = np.linspace(0, 1, n)
            W = basis(u) @ P.reshape(16, 6)
            f = f"{d}/RGD{i:04d}_{n}.LS" if i < 5 else os.path.join(tempfile.gettempdir(), "rgd_check.LS")
            write_ls(f, W, TH / (n - 1), f"RGD{i:04d}")
            W2 = read_ls(f)
            Qi = interp1d(u, W2, axis=0)(np.linspace(0, 1, ND))
            T1 = np.array([fkp(q)[4] for q in Qi])
            c1, _ = dense(Qi, sc["stat"], sc["rad"], sc["true"])
            R.append(
                dict(
                    scene=i,
                    n=n,
                    tcp=np.linalg.norm(T1 - T0, axis=1).max() * 1e3,
                    rnd=np.degrees(np.abs(W2 - W).max()),
                    dclear=(c1 - c0) * 1e3,
                    flip=int((c1 > 0) != (c0 > 0)),
                )
            )
    return pd.DataFrame(R)


def fit_platt(x, y):
    f = lambda w: -np.mean(
        y * -np.log1p(np.exp(-(w[0] + w[1] * x))) + (1 - y) * -np.log1p(np.exp(w[0] + w[1] * x))
    )
    return minimize(f, [0, 0], method="BFGS").x


def ece(p, y, k=8):
    q = np.quantile(p, np.linspace(0, 1, k + 1))
    b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, k - 1)
    return (
        sum((b == j).mean() * abs(p[b == j].mean() - y[b == j].mean()) for j in range(k) if (b == j).any()),
        b,
    )


def auc(p, y):
    r = pd.Series(p).rank().values
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
