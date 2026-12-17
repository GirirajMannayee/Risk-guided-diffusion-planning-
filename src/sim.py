"""Robot, obstacles, scenario generator, Kalman forecast, baseline planners and evaluation. Wraps arm6.c."""

import numpy as np
import ctypes as C
import os

HERE = os.path.dirname(os.path.abspath(__file__))
_LIB = os.path.join(HERE, "libarm6.so")


def build_library():
    """compile arm6.c with the local C compiler; set CC or CFLAGS to change the compiler or its options"""
    import shlex
    import subprocess

    cmd = (
        [os.environ.get("CC", "gcc")]
        + shlex.split(os.environ.get("CFLAGS", "-O3 -march=native -ffast-math"))
        + ["-shared", "-fPIC", "-o", _LIB, os.path.join(HERE, "arm6.c"), "-lm"]
    )
    subprocess.run(cmd, check=True)


if not os.path.exists(_LIB) or os.path.getmtime(_LIB) < os.path.getmtime(os.path.join(HERE, "arm6.c")):
    build_library()
L = C.CDLL(_LIB)
NW, NC, NF, TH = 65, 16, 12, 4.0
D = C.c_double
DP = C.POINTER(D)


class Scene(C.Structure):
    _fields_ = [
        ("ns", C.c_int),
        ("nd", C.c_int),
        ("st", D * 4 * 4),
        ("rad", D * 8),
        ("p", D * 3 * NW * 8),
        ("infl", D * NW * 8),
    ]


for f in ("wp_clear", "costgrad", "dense", "mpc"):
    getattr(L, f).restype = D
L.init()
assert L.scene_size() == C.sizeof(Scene)


def ptr(a):
    return a.ctypes.data_as(DP)


B = np.zeros((NW, NC))
AI = np.zeros((NF, NF))
LCH = np.zeros((NF, NF))
L.get_mats(ptr(B), ptr(AI), ptr(LCH))


def basis(x):
    out = np.zeros((len(x), NC))
    for i, v in enumerate(x):
        r = np.zeros(NC)
        L.basis_row(D(v), ptr(r))
        out[i] = r
    return out


ND = 257
BD = basis(np.linspace(0, 1, ND))
TD = np.linspace(0, TH, ND)
TW = np.linspace(0, TH, NW)
QMIN = np.array([-2.96, -1.75, -1.30, -3.30, -2.10, -3.30])
QMAX = np.array([2.96, 2.20, 2.60, 3.30, 2.10, 3.30])
VMAX = np.array([2.6, 2.6, 2.6, 4, 4, 4.5])
AMAX = np.array([12, 12, 12, 20, 20, 25.0])


def mk(stat, rad, pos, infl=None):
    s = Scene()
    s.ns = len(stat)
    s.nd = len(rad)
    if s.ns:
        np.ctypeslib.as_array(s.st)[: s.ns] = stat
    if s.nd:
        np.ctypeslib.as_array(s.rad)[: s.nd] = rad
        np.ctypeslib.as_array(s.p)[: s.nd] = pos
        np.ctypeslib.as_array(s.infl)[: s.nd] = 0 if infl is None else infl
    return s


def fkp(q):
    o = np.zeros(15)
    L.fk_points(ptr(np.ascontiguousarray(q, float)), ptr(o))
    return o.reshape(5, 3)


def wpc(s, q, k=0):
    cl = np.zeros(4)
    L.wp_clear.restype = D
    m = L.wp_clear(C.byref(s), ptr(np.ascontiguousarray(q, float)), k, ptr(cl))
    return m, cl


def metrics(s, P):
    P = np.ascontiguousarray(P, float).reshape(-1, 96)
    o = np.zeros((len(P), 13))
    L.metrics(C.byref(s), ptr(P), len(P), ptr(o))
    return o


def metrics_traj(s, Q):
    o = np.zeros(13)
    L.metrics_traj(C.byref(s), ptr(np.ascontiguousarray(Q, float)), ptr(o))
    return o


def dense(Qd, stat, rad, pos):
    s = mk(stat, [], None)
    o = np.zeros(5)
    Qd = np.ascontiguousarray(Qd, float)
    pos = np.ascontiguousarray(pos, float)
    r = np.ascontiguousarray(rad, float)
    m = L.dense(ptr(Qd), len(Qd), C.byref(s), len(r), ptr(r), ptr(pos), ptr(o))
    return m, o


# ---------- obstacle motion
HT = np.arange(-20, 1) * 0.05  # 21 observations over 1 s


def motion(kind, rng, p_c, t_c, v, ts):
    """position at times ts of an obstacle that passes p_c at t_c with base speed v"""
    a = rng.uniform(0, 2 * np.pi)
    el = rng.normal(0, 0.25)
    d = np.array([np.cos(a) * np.cos(el), np.sin(a) * np.cos(el), np.sin(el)])
    lin = lambda t: p_c + np.outer(t - t_c, d * v)
    if kind == 0:
        return lin(ts)
    if kind == 1:
        n = np.cross(d, [0, 0, 1])
        n /= np.linalg.norm(n)
        A = rng.uniform(0.03, 0.09)
        w = rng.uniform(1.0, 2.4)
        ph = rng.uniform(0, 2 * np.pi)
        return lin(ts) + np.outer(A * (np.sin(w * ts + ph) - np.sin(w * t_c + ph)), n)
    tb = rng.uniform(0.4, 2.6)
    if kind == 2:
        b = rng.uniform(0.5, 1.4) * rng.choice([-1, 1])
        d2 = np.array(
            [d[0] * np.cos(b) - d[1] * np.sin(b), d[0] * np.sin(b) + d[1] * np.cos(b), d[2]]
        )  # turn
    else:
        d2 = -d  # 3: reversal (held out)
    f = lambda t: np.where((t < tb)[:, None], np.outer(t - tb, d * v), np.outer(t - tb, d2 * v))
    return p_c + f(ts) - f(np.array([t_c]))


def min_jerk(qs, qg):
    g = np.arange(NC) + 1 - 3
    KN = np.clip((np.arange(NC + 4) - 3) / (NC - 3), 0, 1)
    x = np.array([KN[i + 1 : i + 4].mean() for i in range(NC)])
    u = x**3 * (10 - 15 * x + 6 * x * x)
    u[:2] = 0
    u[-2:] = 1
    return qs + (qg - qs) * u[:, None]


TA = np.concatenate([HT, TD[1:]])


def valid_q(rng):
    for _ in range(1000):
        q = np.array(
            [
                rng.uniform(-2.4, 2.4),
                rng.uniform(-0.5, 1.5),
                rng.uniform(-0.6, 1.9),
                rng.uniform(-1.8, 1.8),
                rng.uniform(-1.7, 1.7),
                rng.uniform(-2.5, 2.5),
            ]
        )
        p = fkp(q)
        tcp = p[4]
        if 0.08 < tcp[2] < 0.75 and np.hypot(*tcp[:2]) > 0.28 and wpc(mk([], [], None), q)[0] > 0.03:
            return q


def gen(
    rng,
    nd=None,
    ns=None,
    speed=(0.05, 0.60),
    kinds=((0, 1, 2), (0.5, 0.25, 0.25)),
    noise=(0.002, 0.030),
    conflict=None,
    keep_bad=0,
):
    """one scene; conflict=True keeps only scenes whose direct motion collides with the true obstacles"""
    while True:
        nD = nd if nd is not None else rng.choice([1, 2, 3, 4], p=[0.2, 0.3, 0.3, 0.2])
        nS = ns if ns is not None else rng.integers(0, 5)
        qs = valid_q(rng)
        for _ in range(200):
            qg = valid_q(rng)
            if 0.7 < np.linalg.norm((qg - qs)[:3]) < 2.6 and np.all(
                np.abs(qg - qs) * 1.875 / TH < 0.8 * VMAX
            ):
                break
        else:
            continue
        P0 = min_jerk(qs, qg)
        Q0 = BD @ P0
        stat = []
        for _ in range(80):
            if len(stat) == nS:
                break
            k = rng.integers(60, 200)
            p = fkp(Q0[k])[rng.integers(3, 5)] + rng.normal(0, 0.08, 3)
            r = np.hypot(p[0], p[1])
            st = [p[0], p[1], rng.uniform(0.25, 0.90), rng.uniform(0.03, 0.07)]
            if not 0.26 < r < 0.85:
                continue
            s = mk([st], [], None)
            if wpc(s, qs)[1][1] > 0.05 and wpc(s, qg)[1][1] > 0.05:
                stat.append(st)
        if len(stat) < nS:
            continue
        obs = []
        v_ = []
        k_ = []
        rad = []
        for _ in range(150):
            if len(obs) == nD:
                break
            tc = rng.uniform(0.9, 3.1)
            p = fkp(BD[int(tc / TH * 256)] @ P0)
            w = rng.integers(2, 5)
            pc = p[w] + (p[min(w + 1, 4)] - p[w]) * rng.uniform() + rng.normal(0, 0.07, 3)
            kd = rng.choice(kinds[0], p=kinds[1])
            v = rng.uniform(*speed)
            r = rng.uniform(0.04, 0.09)
            X = motion(kd, rng, pc, tc, v, TA)
            if (
                X[:, 2].min() < r
                or np.hypot(X[:, 0], X[:, 1])[np.minimum(X[:, 2], 99) < 1.2].min(initial=9) < 0.17 + r
            ):
                continue
            h0 = len(HT) - 1
            s = mk([], [r], np.repeat(X[h0 : h0 + 1], NW, 0)[None])
            ok = True
            for q, idx in ((qs, range(h0, h0 + 45, 6)), (qg, range(h0 + 256 - 32, h0 + 257, 6))):
                p3 = fkp(q)
                for i in idx:
                    s = mk([], [r], np.repeat(X[i : i + 1], NW, 0)[None])
                    if wpc(s, q)[1][0] < (0.10 if q is qs else 0.06):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                obs.append(X)
                v_.append(v)
                k_.append(kd)
                rad.append(r)
        if len(obs) < nD:
            continue
        X = np.array(obs)
        h0 = len(HT) - 1
        true = X[:, h0:]
        m, _ = dense(Q0, stat, rad, true)
        if conflict is True and m > 0:
            continue
        if conflict is False and m <= 0:
            continue
        sg = rng.uniform(*noise)
        hist = X[:, : h0 + 1] + rng.normal(0, sg, (nD, h0 + 1, 3))
        future_noise = rng.normal(0, sg, (nD, 80, 3))
        return dict(
            qs=qs,
            qg=qg,
            stat=np.array(stat).reshape(-1, 4),
            rad=np.array(rad),
            true=true,
            past=X[:, : h0 + 1],
            hist=hist,
            fn=future_noise,
            sigma=sg,
            speed=np.array(v_),
            kind=np.array(k_),
            direct=m,
        )


# ---------- constant-velocity Kalman predictor (white-acceleration process noise)
QA = 0.05


def kf(hist, sg, ts, qa=QA, dt=0.05, valid=None):
    """hist [n,H,3] -> mean [n,T,3], std [n,T] at horizons ts after last sample"""
    n, H, _ = hist.shape
    R = sg**2 + 1e-8
    F = np.array([[1, dt], [0, 1]])
    Qm = qa**2 * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    x = np.zeros((n, 2, 3))
    x[:, 0] = hist[:, 0]
    Pm = np.diag([R, 0.35**2])
    for k in range(1, H):
        x = np.einsum("ij,njd->nid", F, x)
        Pm = F @ Pm @ F.T + Qm
        if valid is not None and not valid[k]:
            continue
        S = Pm[0, 0] + R
        K = Pm[:, 0] / S
        x = x + K[None, :, None] * (hist[:, k] - x[:, 0])[:, None]
        Pm = Pm - np.outer(K, Pm[0])
    ts = np.asarray(ts)
    mean = x[:, 0][:, None] + ts[None, :, None] * x[:, 1][:, None]
    var = Pm[0, 0] + 2 * ts * Pm[0, 1] + ts**2 * Pm[1, 1] + qa**2 * ts**3 / 3
    return mean, np.repeat(np.sqrt(var)[None], n, 0), x[:, 1]


KAP, CAP = 1.0, 0.05


def pred_scene(sc, kap=KAP, cap=CAP, static=False, valid=None, delay=0.0):
    m, sd, v = kf(sc["hist"], sc["sigma"], TW + delay, valid=valid)
    if static:
        m = np.repeat(m[:, :1], NW, 1)
        sd = np.repeat(sd[:, :1], NW, 1)
    return mk(sc["stat"], sc["rad"], m, np.minimum(kap * sd, cap)), m, sd


def true_scene(sc):
    return mk(sc["stat"], sc["rad"], sc["true"][:, ::4])


# ---------- manoeuvre-aware collision risk: sampled obstacle futures
TR_ = TW[::2]


def futures(hist, sg, tn=0.0, K=64, rng=None, valid=None, mix=(0.5, 0.25, 0.25)):
    """K joint futures [K,n,33,3] at absolute times TR_: filtered state + {straight, weave, turn} drawn with the training frequencies"""
    rng = rng or np.random.default_rng(0)
    n = len(hist)
    tau = np.maximum(TR_ - tn, 0.0)
    m, s0, v = kf(hist, sg, [0.0], valid=valid)
    _, s1, _ = kf(hist, sg, [1.0], valid=valid)
    sv = np.sqrt(np.maximum(s1[:, 0] ** 2 - s0[:, 0] ** 2, 1e-8))
    p = m[:, 0][None] + rng.normal(size=(K, n, 3)) * s0[:, 0][None, :, None]
    u = v[None] + rng.normal(size=(K, n, 3)) * sv[None, :, None]
    X = p[:, :, None] + u[:, :, None] * tau[None, None, :, None]
    k = rng.choice(3, (K, n), p=mix)
    nn = np.stack([u[..., 1], -u[..., 0], np.zeros((K, n))], -1)
    nn /= np.linalg.norm(nn, axis=-1, keepdims=True) + 1e-9
    A = rng.uniform(0.03, 0.09, (K, n, 1))
    w = rng.uniform(1.0, 2.4, (K, n, 1))
    ph = rng.uniform(0, 2 * np.pi, (K, n, 1))
    dv = A * (np.sin(w * tau + ph) - np.sin(ph) - w * tau * np.cos(ph))
    X += np.where((k == 1)[:, :, None], dv, 0.0)[..., None] * nn[:, :, None]
    tb = rng.uniform(0.4, 2.6, (K, n, 1))
    b = rng.uniform(0.5, 1.4, (K, n)) * rng.choice([-1, 1], (K, n))
    cb, sb = np.cos(b), np.sin(b)
    du = np.stack([u[..., 0] * (cb - 1) - u[..., 1] * sb, u[..., 0] * sb + u[..., 1] * (cb - 1), 0 * cb], -1)
    late = np.maximum(TR_ - np.maximum(tb, tn), 0.0) * (tb > tn)
    X += np.where((k == 2)[:, :, None], late, 0.0)[..., None] * du[:, :, None]
    return X.astype(np.float32)


def risk_mc(P, S, rad, tn=0.0):
    P = np.ascontiguousarray(P, float).reshape(-1, 96)
    p = np.zeros(len(P))
    q = np.zeros(len(P))
    S = np.ascontiguousarray(S, np.float32)
    r = np.ascontiguousarray(rad, float)
    L.risk_mc(
        ptr(P),
        len(P),
        S.shape[0],
        S.shape[1],
        ptr(r),
        S.ctypes.data_as(C.POINTER(C.c_float)),
        int(np.searchsorted(TR_, tn - 1e-9)),
        ptr(p),
        ptr(q),
    )
    return p, q


WP = [10.0]
# ---------- planners: each returns Q on the 65-point grid (or None) , control points (or None)
PR = dict(eps=0.06, ws=0.002, wc=1.0, eta=0.6, hard=0.01)


def rinit(qs, qg, n, sig):
    P = np.zeros((n, 96))
    L.rinit(ptr(np.ascontiguousarray(qs)), ptr(np.ascontiguousarray(qg)), n, D(sig), ptr(P))
    return P


def descend(s, P, iters, eps=None, f0=0, dstop=0.03, ws=None):
    P = np.ascontiguousarray(P, float).reshape(-1, 96).copy()
    L.chomp_batch(
        C.byref(s),
        ptr(P),
        len(P),
        int(iters),
        D(eps or PR["eps"]),
        D(PR["ws"] if ws is None else ws),
        D(PR["wc"]),
        D(PR["eta"]),
        int(f0),
        D(dstop),
        None,
    )
    return P


def feas(M, hard=None):
    h = PR["hard"] if hard is None else hard
    return (M[:, :2].min(1) > h) & (M[:, 2:4].min(1) > 0.0) & (M[:, 4] == 0) & (M[:, 5] <= 1) & (M[:, 6] <= 1)


def rank_cost(M, dref=0.12):
    """lower is better: inflated dynamic clearance and static clearance shortfall + path + smoothness"""
    c = np.minimum(M[:, 11], M[:, 1])
    return 30 * np.maximum(0, dref - c) + 0.25 * M[:, 7] + 0.05 * M[:, 9]


def select(s, P, hard=None, fut=None, tn=0.0):
    """hard filter, then ranking; with fut given, the sampled collision risk enters the ranking cost"""
    M = metrics(s, P)
    f = feas(M, hard)
    if not f.any():
        return None, M, f
    r = rank_cost(M)
    if fut is not None:
        r = r + WP[0] * risk_mc(P, fut, np.ctypeslib.as_array(s.rad)[: s.nd], tn)[1]
    r[~f] = 1e9
    return int(r.argmin()), M, f


def plan_chomp(s, qs, qg, iters=300):
    P = descend(s, min_jerk(qs, qg)[None], iters)
    i, M, f = select(s, P)
    return None if i is None else P[0]


def plan_ms(s, qs, qg, n=32, iters=300, sig=0.8, fut=None):
    P = descend(s, rinit(qs, qg, n, sig), iters)
    i, M, f = select(s, P, fut=fut)
    return None if i is None else P[i]


def plan_rrt(s, qs, qg, iters=3000, hard=(0.03, 0.01)):
    Q = np.zeros((NW, 6))
    nn = C.c_int()
    for h in hard:
        if L.rrtstar(
            C.byref(s),
            ptr(np.ascontiguousarray(qs)),
            ptr(np.ascontiguousarray(qg)),
            int(iters),
            D(h),
            int(h == hard[0]),
            ptr(Q),
            C.byref(nn),
        ):
            return Q
    return None


def run_mpc(sc, step=4, iters=25, eps=0.08, wcol=60.0, valid=None, delay=0.0, kap=1.0, cap=0.05, lag=0.0):
    """closed loop: replans every step waypoints with measurements taken up to the current instant"""
    import time

    q = np.array(sc["qs"], float)
    v = np.zeros(6)
    U = np.zeros((10, 6))
    out = np.zeros((NW, 6))
    vo = np.zeros((NW, 6))
    out[0] = q
    k = 0
    lat = []
    while k < NW - 1:
        tn = k * TH / (NW - 1)
        h = obs_window(sc, tn - delay - lag)
        t0 = time.perf_counter()
        m, sd, _ = kf(h, sc["sigma"], np.maximum(TW - tn, 0) + delay)
        s = mk(sc["stat"], sc["rad"], m, np.minimum(kap * sd, cap))
        Qn = np.zeros((21, 12))
        L.mpc(
            C.byref(s),
            ptr(np.ascontiguousarray(q)),
            ptr(np.ascontiguousarray(v)),
            k,
            ptr(np.ascontiguousarray(sc["qg"])),
            iters,
            D(eps),
            D(wcol),
            ptr(U),
            ptr(Qn),
        )
        lat.append(time.perf_counter() - t0)
        n = min(step, NW - 1 - k)
        out[k + 1 : k + n + 1] = Qn[1 : n + 1, :6]
        vo[k + 1 : k + n + 1] = Qn[1 : n + 1, 6:]
        q = Qn[n, :6].copy()
        v = Qn[n, 6:].copy()
        U = np.vstack([U[n // 2 :], np.repeat(U[-1:] * 0, n // 2, 0)])
        U = np.ascontiguousarray(U)
        k += n
    return out, vo, np.array(lat)


def obs_window(sc, tn):
    """21 most recent noisy samples (20 Hz) up to time tn"""
    k = int(np.floor(tn / 0.05 + 1e-6))
    tt = np.arange(1, k + 1) * 0.05
    if k <= 0:
        if k == 0:
            return sc["hist"]
        return np.concatenate([np.repeat(sc["hist"][:, :1], -k, 1), sc["hist"][:, :k]], 1)
    idx = tt / TH * 256
    i0 = np.floor(idx).astype(int)
    i1 = np.minimum(i0 + 1, 256)
    w = (idx - i0)[None, :, None]
    new = sc["true"][:, i0] * (1 - w) + sc["true"][:, i1] * w + sc["fn"][:, :k]
    return np.concatenate([sc["hist"], new], 1)[:, -21:]


def upsample(Q):
    out = np.empty((ND, Q.shape[1]))
    for j in range(Q.shape[1]):
        out[:, j] = np.interp(TD, TW, Q[:, j])
    return out


def evaluate(sc, Q=None, P=None):
    """execute against true motion (257 samples); returns dict"""
    if Q is None and P is None:
        return dict(
            status=0,
            clear=np.nan,
            cls=-1,
            tcol=np.nan,
            path=np.nan,
            tcp=np.nan,
            acc=np.nan,
            jerk=np.nan,
            vr=np.nan,
            ar=np.nan,
            gerr=np.nan,
        )
    if P is not None:
        P = np.asarray(P).reshape(16, 6)
        Qd = BD @ P
        Qw = B @ P
    else:
        Qd = upsample(Q)
        Qw = Q
    m, o = dense(Qd, sc["stat"], sc["rad"], sc["true"])
    M = metrics_traj(true_scene(sc), Qw)
    ge = np.abs(Qw[-1] - sc["qg"]).max()
    st = 2 if m <= 0 else (3 if (ge > 0.05) else 1)  # 1 success, 2 collision, 3 goal missed, 0 no plan
    return dict(
        status=st,
        clear=m,
        cls=int(np.argmin(o[:4])),
        tcol=(o[4] / 256 * TH if o[4] >= 0 else np.nan),
        path=M[7],
        tcp=M[8],
        acc=M[9],
        jerk=M[10],
        vr=M[5],
        ar=M[6],
        gerr=ge,
    )
