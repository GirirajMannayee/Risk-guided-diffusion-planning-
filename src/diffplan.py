"""Risk-guided DDIM sampler and the RG-DDPM planner (sampling, guidance, refinement, filter, ranking)."""

import pickle
import numpy as np
import jax
import jax.numpy as jnp
import ddpm
from ddpm import *


@jax.jit
def _cond(p, base, dyn, dm, st, sm):
    return cond(p, base, dyn, dm, st, sm)


@jax.jit
def _eps(p, x, t, base, c):
    M = x.shape[0]
    return net(p, x, jnp.full((M,), t), jnp.repeat(base, M, 0), jnp.repeat(c, M, 0))


class Planner:
    def __init__(s, path):
        d = pickle.load(open(path, "rb"))
        s.p = jax.tree_util.tree_map(jnp.asarray, d["p"])
        s.future = d["future"]
        s.hist = d["hist"]

    def sample(
        s,
        sc,
        qs,
        qg,
        feat,
        M=32,
        steps=10,
        guide=1.0,
        eps=0.06,
        rng=None,
        x0=None,
        start=1.0,
        known=None,
        fk=0,
        wsm=0.002,
        trace=None,
    ):
        """DDIM sampling with optional clipped risk gradient on the clean estimate.
        x0/start: warm start from a partially noised plan; known/fk: first fk free control points are fixed (inpainting).
        """
        rng = rng or np.random.default_rng(0)
        f = [jnp.asarray(a)[None] for a in feat]
        c = _cond(s.p, *f)
        base0 = min_jerk(qs, qg)
        ts = np.unique(np.linspace(0, start * (T - 1), steps).round().astype(int))[::-1]
        x = rng.normal(size=(M, 12, 6)).astype(np.float32)
        if x0 is not None:
            ab = AB[ts[0]]
            x = np.sqrt(ab) * x0 + np.sqrt(1 - ab) * x
        x = np.asarray(x, np.float32)
        full = np.repeat(base0[None], M, 0)
        for i, t in enumerate(ts):
            ab = AB[t]
            an = AB[ts[i + 1]] if i + 1 < len(ts) else 1.0
            if fk:
                x[:, :fk] = np.sqrt(ab) * known[:fk] + np.sqrt(1 - ab) * rng.normal(size=(M, fk, 6))
            e = np.asarray(_eps(s.p, jnp.asarray(x), float(t), f[0], c))
            xh = np.clip((x - np.sqrt(1 - ab) * e) / np.sqrt(ab), -5, 5)
            if guide > 0 and t < 0.8 * T:
                P = full.copy()
                P[:, 2:14] += xh * XS
                P = np.ascontiguousarray(P.reshape(M, 96))
                G = np.zeros((M, 96))
                J = np.zeros(M)
                L.costgrad_batch(C.byref(sc), ptr(P), M, D(eps), 1, D(wsm), D(1.0), ptr(G), ptr(J))
                g = np.einsum("ij,mjk->mik", AI, G.reshape(M, 16, 6)[:, 2:14])
                g = guide * 0.6 * g
                mx = np.abs(g).max((1, 2), keepdims=True)
                g *= np.minimum(1, 0.15 / np.maximum(mx, 1e-9))
                xh = xh - g / XS
            if fk:
                xh[:, :fk] = known[:fk]
            if trace is not None:
                Z_ = full.copy()
                Z_[:, 2:14] += xh * XS
                trace.append(Z_.reshape(M, 96).copy())
            e = (x - np.sqrt(ab) * xh) / np.sqrt(1 - ab)
            x = (np.sqrt(an) * xh + np.sqrt(1 - an) * e).astype(np.float32)
        P = full.copy()
        P[:, 2:14] += xh * XS
        if fk:
            P[:, 2 : 2 + fk] = full[:, 2 : 2 + fk] + known[:fk] * XS
        return P.reshape(M, 96)

    def plan(
        s,
        scn,
        qs,
        qg,
        feat,
        M=32,
        steps=10,
        guide=1.0,
        refine=40,
        filt=True,
        rng=None,
        eps=0.06,
        ret=False,
        fut=None,
        **k
    ):
        P = s.sample(scn, qs, qg, feat, M, steps, guide, eps, rng, **k)
        if refine:
            P = descend(scn, P, refine, eps=eps, f0=k.get("fk", 0))
        if not filt:
            return P[0]
        i, Mx, f = select(scn, P, fut=fut)
        r = None if i is None else P[i]
        return (r, P, Mx, f) if ret else r


def feats(sc, m, sd, future=True, cap=0.05):
    return features(sc["qs"], sc["qg"], sc["stat"], sc["rad"], m, np.minimum(sd, cap), future)
