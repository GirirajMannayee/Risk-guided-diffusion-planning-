"""Generates training trajectories with multi-start covariant optimisation."""

import numpy as np
import sim
from sim import PR, gen, pred_scene, rinit, descend, metrics, feas, rank_cost


def work(a):
    seed, n = a
    rng = np.random.default_rng(seed)
    sim.L.seed(sim.C.c_ulonglong(seed + 1))
    R = []
    tried = 0
    while len(R) < n:
        sc = gen(rng)
        tried += 1
        s, m, sd = pred_scene(sc)
        P = descend(s, rinit(sc["qs"], sc["qg"], 12, 0.8), 180)
        M = metrics(s, P)
        f = feas(M, 0.02)
        if f.sum() == 0:
            continue
        idx = np.where(f)[0]
        idx = idx[np.argsort(rank_cost(M)[idx])]
        keep = []
        for i in idx:
            if all(np.abs(P[i] - P[j]).max() > 0.25 for j in keep):
                keep.append(i)
            if len(keep) == 4:
                break
        R.append(
            dict(
                qs=sc["qs"],
                qg=sc["qg"],
                stat=sc["stat"],
                rad=sc["rad"],
                mean=m.astype(np.float32),
                infl=np.minimum(sd, 0.05).astype(np.float32),
                P=P[keep].reshape(-1, 16, 6).astype(np.float32),
            )
        )
    return R, tried
