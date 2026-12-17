"""obstacle predictors: static hold, constant-velocity fit, Kalman, GRU with Gaussian output"""

import numpy as np
import jax
import jax.numpy as jnp
from sim import motion, HT, TW, kf

HZ = np.array([0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
HZF = np.concatenate([[0.0], HZ])


def tracks(rng, n, kinds=((0, 1, 2), (0.5, 0.25, 0.25)), speed=(0.05, 0.6), noise=(0.002, 0.03)):
    ts = np.concatenate([HT, HZ])
    X = np.empty((n, len(ts), 3))
    s = rng.uniform(*noise, n)
    k = np.empty(n, int)
    v = rng.uniform(*speed, n)
    for i in range(n):
        k[i] = rng.choice(kinds[0], p=kinds[1])
        X[i] = motion(k[i], rng, np.zeros(3), rng.uniform(0.9, 3.1), v[i], ts)
    h = X[:, :21] + rng.normal(size=(n, 21, 3)) * s[:, None, None]
    return h, X[:, 21:], s, k, v, X[:, 20]


def static(h, s):
    return np.repeat(h[:, -1:], 8, 1), None


def cvfit(h, s, n=21):
    t = HT[-n:]
    A = np.stack([np.ones(n), t], 1)
    c = np.einsum("ij,njd->nid", np.linalg.pinv(A), h[:, -n:])
    C = np.linalg.inv(A.T @ A)
    m = c[:, 0][:, None] + HZ[None, :, None] * c[:, 1][:, None]
    return m, s[:, None] * np.sqrt(C[0, 0] + 2 * HZ * C[0, 1] + HZ**2 * C[1, 1])[None]


def kalman(h, s, qa=0.05):
    m = np.empty((len(h), 8, 3))
    sd = np.empty((len(h), 8))
    for i in range(len(h)):
        a, b, _ = kf(h[i : i + 1], s[i], HZ, qa=qa)
        m[i] = a[0]
        sd[i] = b[0]
    return m, sd


def ginit(key, H=96):
    ks = iter(jax.random.split(key, 20))
    d = lambda i, o, s=1.0: dict(w=jax.random.normal(next(ks), (i, o)) * s / np.sqrt(i), b=jnp.zeros(o))
    return dict(z=d(H + 7, H), r=d(H + 7, H), h=d(H + 7, H), o1=d(H + 1, 128), o2=d(128, 32, 0.01))


def gnet(p, h, s):
    N = h.shape[0]
    x = (h - h[:, -1:]) / 0.1
    dx = jnp.concatenate([jnp.zeros((N, 1, 3)), jnp.diff(h, axis=1)], 1) / 0.02
    u = jnp.concatenate([x, dx, jnp.repeat((s * 30)[:, None, None], 21, 1)], -1)
    f = lambda q, a: a @ q["w"] + q["b"]

    def st(H, xt):
        a = jnp.concatenate([H, xt], -1)
        z = jax.nn.sigmoid(f(p["z"], a))
        r = jax.nn.sigmoid(f(p["r"], a))
        g = jnp.tanh(f(p["h"], jnp.concatenate([r * H, xt], -1)))
        H = (1 - z) * H + z * g
        return H, None

    H, _ = jax.lax.scan(st, jnp.zeros((N, p["z"]["b"].shape[0])), u.swapaxes(0, 1))
    o = f(p["o2"], jax.nn.silu(f(p["o1"], jnp.concatenate([H, s[:, None] * 30], -1)))).reshape(N, 8, 4)
    return o


def gloss(p, h, y, s, cv, sc0):
    o = gnet(p, h, s)
    m = cv + o[..., :3] * sc0[None, :, None]
    ls = jnp.log(sc0)[None] + o[..., 3]
    return jnp.mean(3 * ls + 0.5 * ((y - m) ** 2).sum(-1) * jnp.exp(-2 * ls))


SC0 = 0.02 + 0.05 * HZ


def train_gru(steps=6000, bs=256, seed=5):
    rng = np.random.default_rng(seed)
    h, y, s, k, v, _ = tracks(rng, 60000)
    cv, _ = cvfit(h, s)
    p = ginit(jax.random.PRNGKey(0))
    tm = jax.tree_util.tree_map
    m = tm(jnp.zeros_like, p)
    w = m
    e = p

    @jax.jit
    def step(p, m, w, e, i, h, y, s, cv):
        l, g = jax.value_and_grad(gloss)(p, h, y, s, cv, jnp.asarray(SC0))
        m = tm(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        w = tm(lambda a, b: 0.999 * a + 0.001 * b * b, w, g)
        eta = 2e-3 * 0.5 * (1 + jnp.cos(jnp.pi * i / steps)) + 1e-5
        p = tm(
            lambda a, b, c: a
            - eta * jnp.clip((b / (1 - 0.9**i)) / (jnp.sqrt(c / (1 - 0.999**i)) + 1e-8), -5, 5),
            p,
            m,
            w,
        )
        return p, m, w, tm(lambda a, b: 0.995 * a + 0.005 * b, e, p), l

    for i in range(1, steps + 1):
        b = rng.integers(0, len(h), bs)
        p, m, w, e, l = step(
            p,
            m,
            w,
            e,
            float(i),
            h[b].astype(np.float32),
            y[b].astype(np.float32),
            s[b].astype(np.float32),
            cv[b].astype(np.float32),
        )
    return tm(np.asarray, e)


def gru(p, h, s):
    cv, _ = cvfit(h, s)
    o = np.asarray(jax.jit(gnet)(p, jnp.asarray(h, jnp.float32), jnp.asarray(s, jnp.float32)))
    return cv + o[..., :3] * SC0[None, :, None], SC0[None] * np.exp(o[..., 3])


def gru_scene(p, sc, ts=TW):
    """interpolate GRU output to the 65 waypoints"""
    n = len(sc["rad"])
    s = np.full(n, sc["sigma"])
    m, sd = gru(p, sc["hist"], s)
    k, ks, _ = kf(sc["hist"], sc["sigma"], [0.0])
    M = np.concatenate([k, m], 1)
    S = np.concatenate([ks, sd], 1)
    return np.stack([[np.interp(ts, HZF, M[o, :, d]) for d in range(3)] for o in range(n)]).transpose(
        0, 2, 1
    ), np.stack([np.interp(ts, HZF, S[o]) for o in range(n)])
