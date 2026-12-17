"""Trains the denoiser. Usage: python src/train.py SEED FUTURE(0|1) STEPS CACHE_DIR OUT_FILE"""

import sys
import os
import time
import pickle
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax
import jax.numpy as jnp
import ddpm
from ddpm import *


def build(D, future):
    F = [features(d["qs"], d["qg"], d["stat"], d["rad"], d["mean"], d["infl"], future) for d in D]
    return [np.stack([f[i] for f in F]) for i in range(5)]


def main(seed, future, steps, cache, out, bs=256, lr=1.2e-3):
    D = pickle.load(open(cache + "/data.pkl", "rb"))
    nv = min(2000, len(D) // 10)
    X = np.zeros((len(D), 4, 12, 6), np.float32)
    n = np.array([len(d["P"]) for d in D])
    for i, d in enumerate(D):
        X[i, : n[i]] = (d["P"][:, 2:14] - min_jerk(d["qs"], d["qg"])[2:14]) / XS
    F = build(D, future)
    rng = np.random.default_rng(seed)
    tr = np.arange(nv, len(D))
    p = ddpm.init(jax.random.PRNGKey(seed))
    tm = jax.tree_util
    print("params", sum(a.size for a in tm.tree_leaves(p)), flush=True)
    m = tm.tree_map(jnp.zeros_like, p)
    v = m
    ema = p

    @jax.jit
    def step(p, m, v, ema, i, key, x, f):
        l, g = jax.value_and_grad(loss)(p, x, key, f)
        gn = jnp.sqrt(sum((a**2).sum() for a in tm.tree_leaves(g)))
        g = tm.tree_map(lambda a: a * jnp.minimum(1, 1 / (gn + 1e-9)), g)
        eta = lr * jnp.minimum(i / 300, 1) * (0.02 + 0.98 * 0.5 * (1 + jnp.cos(jnp.pi * i / steps)))
        m = tm.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = tm.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        p = tm.tree_map(
            lambda a, b, c: a - eta * ((b / (1 - 0.9**i)) / (jnp.sqrt(c / (1 - 0.999**i)) + 1e-8) + 1e-4 * a),
            p,
            m,
            v,
        )
        d = jnp.minimum(0.999, (1 + i) / (10 + i))
        ema = tm.tree_map(lambda a, b: d * a + (1 - d) * b, ema, p)
        return p, m, v, ema, l

    vl = jax.jit(loss)
    vi = np.arange(nv)
    vf = [jnp.asarray(a[vi]) for a in F]
    vx = jnp.asarray(X[vi, 0])
    H = []
    t0 = time.time()
    acc = 0.0
    for i in range(1, steps + 1):
        b = rng.choice(tr, bs)
        k = (rng.random(bs) * n[b]).astype(int)
        p, m, v, ema, l = step(
            p, m, v, ema, float(i), jax.random.PRNGKey(seed * 10**7 + i), X[b, k], [a[b] for a in F]
        )
        acc += float(l)
        if i % 200 == 0:
            va = float(np.mean([float(vl(ema, vx, jax.random.PRNGKey(j), vf)) for j in range(2)]))
            H.append((i, acc / 200, va, time.time() - t0))
            acc = 0.0
            if i % 400 == 0:
                print(i, H[-1], flush=True)
    pickle.dump(
        dict(p=tm.tree_map(np.asarray, ema), hist=np.array(H), seed=seed, future=future, steps=steps),
        open(out, "wb"),
    )


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2] == "1", int(sys.argv[3]), sys.argv[4], sys.argv[5])
