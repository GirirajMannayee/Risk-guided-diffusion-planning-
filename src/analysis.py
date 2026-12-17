"""Score intervals, Holm's correction and paired comparisons of planners."""

import numpy as np
import pandas as pd
from scipy import stats

P = ["RRT*", "CHOMP", "CHOMP-MS", "MPC", "DDPM", "DDPM-G"]


def wil(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / 2 / n) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return 100 * (c - h), 100 * (c + h)


def holm(p):
    p = np.array(p, float)
    o = np.argsort(p)
    a = np.empty(len(p))
    m = 0.0
    for i, j in enumerate(o):
        m = max(m, min(1, (len(p) - i) * p[j]))
        a[j] = m
    return a


def paired(d, ref, comp, key="planner", B=10000, seed=1):
    W = (
        d.assign(ok=(d.status == 1), co=(d.status == 2))
        .pivot(index="scene", columns=key, values=["ok", "co"])
        .astype(float)
    )
    rng = np.random.default_rng(seed)
    n = len(W)
    ix = rng.integers(0, n, (B, n))
    R = []
    for c in comp:
        x = (W["ok"][ref] - W["ok"][c]).values
        b = int((x > 0).sum())
        a = int((x < 0).sum())
        bs = x[ix].mean(1) * 100
        y = (W["co"][ref] - W["co"][c]).values
        cb = int((y < 0).sum())
        ca = int((y > 0).sum())
        by = y[ix].mean(1) * 100
        R.append(
            dict(
                comp=c,
                diff=x.mean() * 100,
                lo=np.percentile(bs, 2.5),
                hi=np.percentile(bs, 97.5),
                wins=b,
                losses=a,
                p=stats.binomtest(b, a + b).pvalue if a + b else 1.0,
                cdiff=y.mean() * 100,
                clo=np.percentile(by, 2.5),
                chi=np.percentile(by, 97.5),
                cp=stats.binomtest(cb, ca + cb).pvalue if ca + cb else 1.0,
                cb=cb,
                ca=ca,
            )
        )
    R = pd.DataFrame(R)
    R["ph"] = holm(R.p)
    R["cph"] = holm(R.cp)
    return R
