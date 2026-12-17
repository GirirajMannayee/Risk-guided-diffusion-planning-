"""Risk indices, receding-horizon execution and its evaluation."""

import numpy as np
import time
from math import erf
from sim import *
from diffplan import Planner, feats

DKEY = ("status", "clear", "cls", "tcol", "path", "tcp", "acc", "jerk", "vr", "ar", "gerr")


def wp_profile(s, Qw, stat_rad):
    """dynamic-obstacle clearance at every waypoint, per obstacle"""
    n = s.nd
    D_ = np.empty((n, NW))
    s.nd
    for o in range(n):
        so = Scene()
        so.ns = 0
        so.nd = 1
        np.ctypeslib.as_array(so.rad)[0] = s.rad[o]
        np.ctypeslib.as_array(so.p)[0] = np.ctypeslib.as_array(s.p)[o]
        for k in range(NW):
            D_[o, k] = wpc(so, Qw[k], k)[1][0]
    return D_


def risk(s, Qw, sd, a=60.0, b=10.0, dsafe=0.06):
    d = wp_profile(s, Qw, None)
    z = d / np.maximum(sd, 1e-4)
    dm = d.min(0)
    u = sd[np.argmin(d, 0), np.arange(NW)]
    R = float(np.mean(1 / (1 + np.exp(-(a * (dsafe - dm) + b * u)))))
    zk = z.min()
    p = 0.5 * (1 - erf(zk / np.sqrt(2)))
    return dict(R=R, zmin=float(zk), pmax=float(p), dmin=float(dm.min()))


PAST = np.array([9.0, 9.0, 9.0])


def scene_at(sc, tn, kap=1.0, cap=0.05, valid=None, delay=0.0, static=False, pred=None):
    """scene predicted from measurements available at time tn; waypoints already executed see no obstacle"""
    h = obs_window(sc, max(tn - delay, -1) if delay else tn)
    m, sd, _ = kf(h, sc["sigma"], np.maximum(TW - tn, 0) + delay, valid=valid)
    if static:
        m = np.repeat(m[:, :1], NW, 1)
        sd = np.repeat(sd[:, :1], NW, 1)
    m = m.copy()
    m[:, TW < tn - 1e-9] = PAST
    return mk(sc["stat"], sc["rad"], m, np.minimum(kap * sd, cap)), m, sd


SPAN = TH / 13


def frozen(t):
    return min(12, int(t / SPAN) + 2)


def rh(sc, gen_fn, first, period=0.5, tcomp=0.1, hard=0.0, kap=1.0, risk=True, rng=None):
    """receding-horizon execution. first: initial control points. gen_fn(scene,tn,fk,cur)->candidates"""
    if first is None:
        return None, [], None
    cur = first.copy()
    lat = []
    n = 0
    for tn in np.arange(period, TH - SPAN, period):
        fk = frozen(tn + tcomp)
        if fk >= 12:
            break
        s, m, sd = scene_at(sc, tn, kap)
        t0 = time.perf_counter()
        P = np.vstack([cur[None], gen_fn(s, tn, fk, cur, m, sd)])
        i, M, f = select(
            s, P, 0.005, futures(obs_window(sc, tn), sc["sigma"], tn, rng=rng) if risk else None, tn
        )
        lat.append(time.perf_counter() - t0)
        if i is None:
            g = M[:, :4].min(1) - 100 * ((M[:, 4] > 0) | (M[:, 5] > 1) | (M[:, 6] > 1))
            i = int(g.argmax())  # least-unsafe continuation, re-examined at the next cycle
            near = TW < tn + 0.6
            Q = B @ P[i].reshape(16, 6)
            dn = min(wpc(s, Q[k], int(k))[0] for k in np.where(near & (TW >= tn))[0])
            if dn < 0:
                return cur, lat, tn  # protective stop
        if i > 0 and not np.allclose(P[i], cur):
            n += 1
        cur = P[i].copy()
    return cur, lat, None


def eval_rh(sc, P, tstop):
    if P is None:
        return evaluate(sc)
    r = evaluate(sc, P=P)
    if tstop is not None:
        if r["status"] == 2 and r["tcol"] <= tstop:
            return r
        r["status"] = 4
        r["clear"] = np.nan
    return r
