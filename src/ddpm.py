"""Conditional denoising network: features, layers, loss. Arrays are laid out token-first for speed."""

import numpy as np
import jax
import jax.numpy as jnp
from sim import *

T = 100
_s = np.linspace(0, 1, T + 1)
_f = np.cos((_s + 0.008) / 1.008 * np.pi / 2) ** 2
AB = np.clip(_f[1:] / _f[0], 1e-4, 0.9999)
KN = np.clip((np.arange(NC + 4) - 3) / (NC - 3), 0, 1)
GV = np.array(
    [KN[i + 1 : i + 4].mean() for i in range(2, 14)]
)  # Greville abscissae of the free control points
GK = np.rint(GV * (NW - 1)).astype(int)
XS = 0.45  # residual scale


def features(qs, qg, stat, rad, mean, infl, future=True):
    """conditioning: per-token baseline pose + key points, obstacle sets (dyn padded to 6, static padded to 4)"""
    P0 = min_jerk(qs, qg)[2:14]
    Q0 = min_jerk_at(qs, qg)
    kp = np.array([fkp(q)[[1, 3, 4]].ravel() for q in Q0])
    base = np.concatenate(
        [Q0, kp, GV[:, None], np.repeat(np.concatenate([qs, qg])[None], 12, 0)], 1
    )  # 12 x 28
    dyn = np.zeros((6, 12, 9))
    dm = np.zeros(6)
    for o in range(min(len(rad), 6)):
        m = mean[o] if future else np.repeat(mean[o][:1], NW, 0)
        p = m[GK]
        vel = (m[-1] - m[0]) / TH
        dyn[o] = np.concatenate([p, p - kp[:, 6:9], np.repeat(vel[None], 12, 0)], 1)
        dm[o] = 1
    r = np.zeros((6, 12, 2))
    for o in range(min(len(rad), 6)):
        r[o, :, 0] = rad[o] * 10
        r[o, :, 1] = (infl[o][GK] if future else infl[o][0]) * 20
    st = np.zeros((4, 12, 7))
    sm = np.zeros(4)
    for o in range(len(stat)):
        st[o, :, :4] = stat[o] * np.array([1, 1, 1, 10])
        st[o, :, 4:6] = stat[o][:2] - kp[:, 6:8]
        st[o, :, 6] = stat[o][2] - kp[:, 8]
        sm[o] = 1
    return [a.astype(np.float32) for a in (base, np.concatenate([dyn, r], 2), dm, st, sm)]


_tw = np.array(GV)


def min_jerk_at(qs, qg):
    x = _tw
    u = x**3 * (10 - 15 * x + 6 * x * x)
    return qs + (qg - qs) * u[:, None]


def init(key, ch=96, nb=5):
    ks = iter(jax.random.split(key, 200))
    d = lambda i, o, s=1.0: dict(w=jax.random.normal(next(ks), (i, o)) * s / np.sqrt(i), b=jnp.zeros(o))
    p = dict(
        inp=d(34, ch),
        do1=d(11, 64),
        do2=d(64, ch),
        so1=d(7, 64),
        so2=d(64, ch),
        t1=d(32, ch),
        t2=d(ch, ch),
        out=d(ch, 6, 1e-3),
        pos=jax.random.normal(next(ks), (12, ch)) * 0.02,
        blk=[],
    )
    for _ in range(nb):
        p["blk"].append(
            dict(
                tm=d(12, 24),
                tn=d(24, 12, 0.1),
                c1=d(ch, 2 * ch),
                c2=d(2 * ch, ch, 0.1),
                f=d(ch, 2 * ch, 1e-2),
                cd=d(ch, ch, 0.3),
            )
        )
    return p


@jax.custom_vjp
def lin(x, w):
    return (x.reshape(-1, x.shape[-1]) @ w).reshape(x.shape[:-1] + (w.shape[1],))


def _lf(x, w):
    return lin(x, w), (x, w)


def _lb(r, g):
    x, w = r
    X = x.reshape(-1, x.shape[-1])
    G = g.reshape(-1, g.shape[-1])
    return (G @ w.T).reshape(x.shape), X.T @ G


lin.defvjp(_lf, _lb)
L_ = lambda p, x: lin(x, p["w"]) + p["b"]


def tmix(b, g):  # token mixing with the token axis first
    a = jax.nn.silu(b["tm"]["w"].T @ g.reshape(12, -1) + b["tm"]["b"][:, None])
    return (b["tn"]["w"].T @ a + b["tn"]["b"][:, None]).reshape(g.shape)


def ln(x):
    return (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5)


def cond(p, base, dyn, dm, st, sm):
    a = L_(p["do2"], jax.nn.silu(L_(p["do1"], dyn)))
    a = (a * dm[:, :, None, None]).sum(1)
    b = L_(p["so2"], jax.nn.silu(L_(p["so1"], st)))
    b = (b * sm[:, :, None, None]).sum(1)
    return a + b


def net(p, x, t, base, c):
    w = jnp.exp(-jnp.arange(16) * 0.6)
    te = jnp.concatenate([jnp.sin(t[:, None] * w), jnp.cos(t[:, None] * w)], -1)
    te = L_(p["t2"], jax.nn.silu(L_(p["t1"], te)))
    h = (L_(p["inp"], jnp.concatenate([x, base], -1)) + p["pos"] + c).swapaxes(0, 1)
    ct = c.swapaxes(0, 1)  # (token, batch, channel)
    for b in p["blk"]:
        s = L_(b["f"], jax.nn.silu(te))[None]
        sc, sh = jnp.split(s, 2, -1)
        g = ln(h) * (1 + sc) + sh + L_(b["cd"], ct)
        h = h + tmix(b, g)
        h = h + L_(b["c2"], jax.nn.silu(L_(b["c1"], ln(h) * (1 + sc) + sh)))
    return L_(p["out"], ln(h)).swapaxes(0, 1)


def loss(p, x0, key, feat):
    k1, k2 = jax.random.split(key)
    t = jax.random.randint(k1, (x0.shape[0],), 0, T)
    e = jax.random.normal(k2, x0.shape)
    ab = jnp.asarray(AB)[t][:, None, None]
    base, dyn, dm, st, sm = feat
    return jnp.mean(
        (net(p, jnp.sqrt(ab) * x0 + jnp.sqrt(1 - ab) * e, t.astype(jnp.float32), base, cond(p, *feat)) - e)
        ** 2
    )
