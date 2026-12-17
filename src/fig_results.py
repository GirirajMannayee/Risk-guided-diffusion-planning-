"""Data figures of the manuscript. Every plotted value is read from data/raw or recomputed from the stored models."""

import sys
from figstyle import *
import pandas as pd
import pickle
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle
from matplotlib.lines import Line2D
from matplotlib.path import Path as MP
from matplotlib.patches import PathPatch
import matplotlib.gridspec as gs
from scipy import stats
from fig_schematic import cyl, sph, arm, ax3, CS, box, arr, fig01, fig02, fig03

COL["CHOMP-MS+R"] = "#4B2E83"
COL["CHOMP-MS"] = "#A98BC9"
MK["CHOMP-MS+R"] = "P"
NAME["CHOMP-MS+R"] = SN["CHOMP-MS+R"] = "CHOMP-MS+R"
PL = ["RRT*", "CHOMP", "CHOMP-MS", "CHOMP-MS+R", "MPC", "DDPM", "DDPM-G"]
D = "data/raw/"
from decimal import Decimal, ROUND_HALF_UP


def h1(x):
    return str(Decimal(repr(round(float(x), 6))).quantize(Decimal("0.1"), ROUND_HALF_UP))


def rd(n):
    return pd.read_csv(D + n + ".csv")


def f_scen(T):
    sp = np.concatenate([s["speed"] for s in T])
    cnt = np.array([len(s["rad"]) for s in T])
    mx = np.array([s["speed"].max() for s in T])
    dm = np.array([s["direct"] for s in T]) * 1e3
    fig = plt.figure(figsize=(W2 * 0.80, 4.3))
    g = gs.GridSpec(2, 2, width_ratios=[4, 1.1], height_ratios=[1.1, 4], wspace=0.05, hspace=0.06)
    a = fig.add_subplot(g[1, 0])
    t = fig.add_subplot(g[0, 0], sharex=a)
    r = fig.add_subplot(g[1, 1], sharey=a)
    cc = ["#9CC3E6", "#4F93CE", "#E08A2E", "#B3261E"]
    mm = ["o", "s", "^", "D"]
    for k in range(4):
        m = cnt == k + 1
        a.scatter(
            mx[m],
            dm[m],
            s=13,
            c=cc[k],
            marker=mm[k],
            alpha=0.75,
            lw=0.25,
            edgecolor="k",
            label=f"{k+1} ({m.sum()})",
        )
    a.axhline(0, color="k", lw=1.2, ls="--")
    a.text(0.035, 4, "contact", fontsize=8, va="bottom")
    a.set_xlabel("Highest obstacle speed (m/s)")
    a.set_ylabel("Clearance of direct motion (mm)")
    a.legend(
        title="Moving obstacles (scenarios)",
        loc="lower left",
        ncol=2,
        handletextpad=0.2,
        columnspacing=0.8,
        title_fontsize=8,
        frameon=True,
        framealpha=0.9,
        edgecolor="#AAA",
    )
    a.set_ylim(-178, 78)
    a.set_xlim(0.02, 0.625)
    minor(a)
    t.hist([mx[cnt == k + 1] for k in range(4)], bins=24, stacked=True, color=cc, edgecolor="k", lw=0.4)
    t.set_ylabel("Scenarios", fontsize=8.5)
    t.tick_params(labelbottom=False)
    r.hist(
        [dm[cnt == k + 1] for k in range(4)],
        bins=28,
        stacked=True,
        color=cc,
        edgecolor="k",
        lw=0.4,
        orientation="horizontal",
    )
    r.set_xlabel("Scenarios", fontsize=8.5)
    r.tick_params(labelleft=False)
    return save(fig, "Fig04_scenarios")


def f_train():
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.75), gridspec_kw=dict(wspace=0.30))
    L = [
        ("ddpm_s1", "Seed 1", "#C1272D", "-"),
        ("ddpm_s2", "Seed 2", "#3B66B0", "--"),
        ("ddpm_s3", "Seed 3", "#2E9E83", "-."),
        ("ddpm_static", "Static conditioning", "#7A7A7A", ":"),
    ]
    for f, n, c, ls in L:
        h = pickle.load(open(f"models/{f}.pkl", "rb"))["hist"]
        ax[0].plot(h[:, 0] / 1e3, h[:, 1], c=c, ls=ls, label=n)
        ax[1].plot(h[:, 0] / 1e3, h[:, 2], c=c, ls=ls, label=n)
    for a, y, s in zip(ax, ("Training loss", "Validation loss"), "ab"):
        a.set_xlabel("Training iteration (×10³)")
        a.set_ylabel(y)
        a.set_xlim(0, 12.2)
        minor(a)
        lab(a, f"({s})", -0.2)
    ax[0].legend()
    ax[0].set_ylim(top=0.33)
    return save(fig, "Fig05_training")


def f_denoise(sc, pl, i, sim, X):
    s, m, sd = sim.pred_scene(sc)
    P0 = sim.min_jerk(sc["qs"], sc["qg"])
    tr = []
    P = pl.sample(
        s, sc["qs"], sc["qg"], X.feats(sc, m, sd), 32, 5, 1.0, rng=np.random.default_rng(i), trace=tr
    )
    R = sim.descend(s, P, 10)
    S = tr + [R]
    ttl = [f"Sampling step {k+1}" for k in range(len(tr))] + ["After refinement"]
    fig, ax = plt.subplots(
        2, 3, figsize=(W2, 4.95), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.06, hspace=0.14)
    )
    ax = ax.ravel()
    tc = lambda p: np.array([sim.fkp(q)[4] for q in sim.B @ p.reshape(16, 6)])
    Z = [np.array([tc(p) for p in PP]) for PP in S]
    for a, z, PP, tt, l in zip(ax, Z, S, ttl, "abcdef"):
        M = sim.metrics(s, PP)
        f = sim.feas(M)
        for o in range(len(sc["rad"])):
            for k, al in ((16, 0.10), (32, 0.18), (48, 0.28)):
                a.add_patch(Circle(m[o, k, :2], sc["rad"][o], fc="#7E57A8", alpha=al, ec="none"))
            a.plot(*m[o, 8:56, :2].T, color="#7E57A8", lw=1, ls=":")
        for p in sc["stat"]:
            a.add_patch(Circle(p[:2], p[3], fc="#888", ec="k", lw=0.8))
        for zz, ff in zip(z, f):
            a.plot(
                zz[:, 0],
                zz[:, 1],
                color="#2E7D9E" if ff else "#E9A23B",
                lw=0.9,
                alpha=0.75,
                ls="-" if ff else (0, (3, 1.5)),
            )
        a.plot(*z[0][0, :2], "ko", ms=6)
        a.plot(*z[0][-1, :2], marker="*", color="k", ms=10, ls="none")
        a.text(0.03, 0.955, f"({l}) {tt}", transform=a.transAxes, fontsize=8.5, fontweight="bold", va="top")
        a.text(0.97, 0.04, f"{f.sum()} of 32 feasible", transform=a.transAxes, ha="right", fontsize=8)
        minor(a)
        a.set_aspect("equal", adjustable="box")
    al = np.concatenate([z[:, :, :2].reshape(-1, 2) for z in Z])
    c = (al.min(0) + al.max(0)) / 2
    h = (al.max(0) - al.min(0)) / 2 + 0.1
    h = np.maximum(h, h.max() * 0.86)
    ax[0].set_xlim(c[0] - h[0], c[0] + h[0])
    ax[0].set_ylim(c[1] - h[1], c[1] + h[1] * 1.12)
    for a in ax[3:]:
        a.set_xlabel("x (m)")
    for a in ax[::3]:
        a.set_ylabel("y (m)")
    fig.legend(
        [
            Line2D([], [], color="#2E7D9E"),
            Line2D([], [], color="#E9A23B", ls="--"),
            Line2D([], [], color="k", marker="o", ls="none"),
            Line2D([], [], color="k", marker="*", ls="none", ms=9),
            Rectangle((0, 0), 1, 1, fc="#7E57A8", alpha=0.3),
            Rectangle((0, 0), 1, 1, fc="#888", ec="k"),
        ],
        ["Feasible", "Infeasible", "Start", "Goal", "Forecast obstacle", "Post"],
        loc="lower center",
        ncol=6,
        bbox_to_anchor=(0.5, -0.02),
        columnspacing=1.2,
        handlelength=1.6,
    )
    return save(fig, "Fig06_denoising"), [int(sim.feas(sim.metrics(s, PP)).sum()) for PP in S]


def f_pred():
    d = rd("predictors")
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.95), gridspec_kw=dict(wspace=0.3))
    a, b = ax
    st = {
        "Static hold": ("#7A7A7A", "o"),
        "CV fit": ("#E08A2E", "^"),
        "Kalman": ("#3B66B0", "s"),
        "GRU": ("#C1272D", "D"),
    }
    for n, (c, m) in st.items():
        q = d[(d.pred == n) & (d.group == "all")]
        a.fill_between(q.h, q.lo * 1e3, q.hi * 1e3, color=c, alpha=0.2, lw=0)
        a.plot(q.h, q.rmse * 1e3, c=c, marker=m, mec="k", mew=0.5, label=n)
    a.set_yscale("log")
    a.set_yticks([20, 50, 100, 200, 500, 1000])
    a.set_yticklabels(["20", "50", "100", "200", "500", "1000"])
    a.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    a.set_xlabel("Forecast horizon (s)")
    a.set_ylabel("Position RMSE (mm)")
    a.legend()
    a.xaxis.set_minor_locator(AutoMinorLocator(2))
    lab(a, "(a)", -0.2)
    for g, c, m in (
        ("constant velocity", "#2E9E83", "o"),
        ("weave", "#E08A2E", "^"),
        ("turn", "#7E57A8", "v"),
    ):
        q = d[(d.pred == "Kalman") & (d.group == g)]
        b.plot(q.h, q.cov95 * 100, c=c, marker=m, mec="k", mew=0.5, label=g.capitalize())
    b.axhline(95, color="k", ls="--", lw=1.1)
    b.text(2.2, 95.4, "nominal 95%", ha="center", va="bottom", fontsize=8)
    b.set_xlabel("Forecast horizon (s)")
    b.set_ylabel("Kalman interval coverage (%)")
    b.set_ylim(62, 104)
    b.legend(loc="lower left")
    minor(b)
    lab(b, "(b)", -0.2)
    return save(fig, "Fig07_prediction")


def f_strip(sc, Qw, sim, idx=(0, 20, 38, 64), view=(22, -58)):
    fig = plt.figure(figsize=(W2, 5.5))
    s, m, sd = sim.pred_scene(sc)
    ps = np.array([sim.fkp(q)[4] for q in Qw])
    el = np.array([sim.fkp(q)[1] for q in Qw])
    O = np.concatenate([sc["true"][:, [4 * k for k in idx]].reshape(-1, 3), m[:, list(idx)].reshape(-1, 3)])
    al = np.concatenate([ps, el, O, np.zeros((1, 3))])
    lo = np.maximum(al.min(0) - 0.13, -0.95)
    hi = np.minimum(al.max(0) + 0.13, 0.95)
    hi[2] = max(hi[2], 0.8)
    for j, k in enumerate(idx):
        a = fig.add_axes([0.01 + 0.48 * (j % 2), 0.52 - 0.455 * (j // 2), 0.49, 0.455], projection="3d")
        arm(a, Qw[k], 0.9)
        for o in range(len(sc["rad"])):
            c = sc["true"][o, 4 * k]
            sph(a, c, sc["rad"][o], "#7E57A8", 0.8)
            sph(a, m[o, k], sc["rad"][o] + min(sd[o, k], 0.05), "#E9A23B", 0.20)
            if k > 2:
                t = sc["true"][o, max(0, 4 * k - 80) : 4 * k + 1]
                a.plot(*t.T, color="#7E57A8", lw=1.2, ls=":")
        for p in sc["stat"]:
            cyl(a, [p[0], p[1], 0], [p[0], p[1], p[2]], p[3], "#777", 0.55)
        a.plot(*ps[: k + 1].T, color="#C1272D", lw=2)
        ax3(a, (lo[0], hi[0]), (lo[1], hi[1]), (0, hi[2]))
        a.view_init(*view)
        a.text2D(
            0.5,
            0.95,
            f"({'abcd'[j]}) t = {k*4/64:.2f} s",
            transform=a.transAxes,
            ha="center",
            fontsize=9.5,
            fontweight="bold",
        )
    fig.legend(
        [
            Rectangle((0, 0), 1, 1, fc="#7E57A8"),
            Rectangle((0, 0), 1, 1, fc="#E9A23B", alpha=0.45),
            Line2D([], [], color="#C1272D", lw=2),
            Rectangle((0, 0), 1, 1, fc="#777"),
        ],
        ["True obstacle", "Forecast with margin", "Executed tool path", "Post"],
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.005),
    )
    return save(fig, "Fig08_execution", pad=0.06)


def f_outcome():
    d = rd("trials_main")
    fig, ax = plt.subplots(figsize=(W2, 2.95))
    y = np.arange(7)[::-1]
    cat = [
        (1, "Success", "#4C9F8B", ""),
        (2, "Collision", "#C1272D", "///"),
        (0, "No plan returned", "#D9D9D9", ""),
        (3, "Goal not reached", "#E9A23B", "..."),
    ]
    left = np.zeros(7)
    for c, n, col, h in cat:
        v = np.array([(d[d.planner == p].status == c).mean() * 100 for p in PL])
        ax.barh(y, v, left=left, color=col, edgecolor="k", lw=0.7, hatch=h, label=n, height=0.66)
        for yy, l, w in zip(y, left, v):
            if w > 2.9:
                ax.text(
                    l + w / 2,
                    yy,
                    h1(w),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="w" if c == 1 else "k",
                    fontweight="bold",
                    bbox=dict(fc="w", ec="none", pad=0.6, alpha=0.85) if h else None,
                )
        left += v
    ax.set_yticks(y)
    ax.set_yticklabels([SN[p] for p in PL])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of 1,200 scenarios (%)")
    ax.tick_params(axis="y", length=0)
    minor(ax, 2, 0)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.45, 1.0))
    return save(fig, "Fig09_outcomes")


def f_forest(R):
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.7), sharey=True, gridspec_kw=dict(wspace=0.06))
    y = np.arange(len(R))[::-1]
    for a, (c, l, h, p, t) in zip(
        ax, (("diff", "lo", "hi", "ph", "Success rate"), ("cdiff", "clo", "chi", "cph", "Collision rate"))
    ):
        for yy, (_, r) in zip(y, R.iterrows()):
            col = COL[r.comp]
            a.errorbar(
                r[c],
                yy,
                xerr=[[r[c] - r[l]], [r[h] - r[c]]],
                fmt=MK[r.comp],
                color=col,
                mec="k",
                mew=0.6,
                ms=7,
                capsize=3.5,
                lw=1.8,
                mfc=col if r[p] < 0.05 else "w",
            )
        a.axvline(0, color="k", lw=1.1, ls="--")
        a.set_xlabel(f"{t} difference (pp)")
        minor(a, 2, 0)
        a.tick_params(axis="y", length=0)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([SN[c] for c in R.comp])
    ax[0].set_ylim(-0.6, len(R) - 0.4)
    lab(ax[0], "(a)", -0.02, 1.02)
    lab(ax[1], "(b)", -0.02, 1.02)
    for a, s1, s2 in (
        (ax[0], "comparator better", "RG-DDPM better"),
        (ax[1], "RG-DDPM better", "comparator better"),
    ):
        x0, x1 = a.get_xlim()
        a.set_xlim(min(x0, -abs(x1) * 0.30), max(x1, abs(x0) * 0.30))
        (
            a.text(
                0.02 if a is ax[1] else 0.98,
                1.03,
                "← RG-DDPM better" if a is ax[1] else "RG-DDPM better →",
                transform=a.transAxes,
                ha="right" if a is ax[0] else "left",
                fontsize=8,
                color="#444",
            )
            if a is ax[0]
            else a.text(
                0.98, 1.03, "← RG-DDPM better", transform=a.transAxes, ha="right", fontsize=8, color="#444"
            )
        )
    return save(fig, "Fig10_paired_differences")


def f_ridge():
    d = rd("trials_main")
    fig, ax = plt.subplots(figsize=(W2 * 0.78, 3.9))
    xs = np.linspace(-130, 220, 500)
    for i, p in enumerate(PL[::-1]):
        v = d[(d.planner == p) & (d.status > 0)].clear.dropna().values * 1e3
        k = stats.gaussian_kde(v, 0.16)(xs)
        k = k / 0.021 * 0.9 if k.max() < 0.021 else k / k.max() * 0.95
        ax.fill_between(xs, i, i + k, color=COL[p], alpha=0.55, lw=0, zorder=10 - i)
        ax.plot(xs, i + k, color=COL[p], lw=1.4, zorder=10 - i)
        neg = xs <= 0
        ax.fill_between(xs[neg], i, (i + k)[neg], color="#222", alpha=0.45, lw=0, zorder=10 - i)
        q = np.median(v)
        ax.plot([q, q], [i, i + np.interp(q, xs, k)], color="k", lw=1.3, zorder=11)
        ax.text(218, i + 0.12, f"median {q:.0f} mm", ha="right", fontsize=8)
    ax.axvline(0, color="k", ls="--", lw=1.1)
    ax.set_yticks(range(7))
    ax.set_yticklabels([SN[p] for p in PL[::-1]])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Executed minimum clearance (mm)")
    ax.set_xlim(-130, 222)
    ax.set_ylim(-0.05, 7.1)
    minor(ax, 2, 0)
    ax.text(-127, 6.85, "collision", fontsize=8, va="center")
    return save(fig, "Fig11_clearance")


def f_ecdf():
    d = rd("latency")
    fig, ax = plt.subplots(figsize=(W1 * 1.45, 3.1))
    for p in PL:
        v = np.sort(d[d.planner == p].lat.values)
        ax.step(
            v,
            np.arange(1, len(v) + 1) / len(v) * 100,
            color=COL[p],
            label=SN[p],
            where="post",
            lw=1.8,
            ls={"RRT*": "--", "CHOMP": "-.", "MPC": ":"}.get(p, "-"),
        )
    ax.set_xscale("log")
    ax.set_xlabel("Computation time per planning call (ms)")
    ax.set_ylabel("Cumulative share of calls (%)")
    ax.set_ylim(0, 101)
    ax.axvline(100, color="k", lw=1, ls=(0, (2, 2)))
    ax.text(93, 4, "0.1 s reserve", rotation=90, ha="right", va="bottom", fontsize=8)
    ax.set_xticks([0.1, 1, 10, 100])
    ax.set_xticklabels(["0.1", "1", "10", "100"])
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    return save(fig, "Fig12_latency")


def f_profiles(sc, TR, i, sim):
    fig, ax = plt.subplots(3, 3, figsize=(W2, 5.0), sharex=True, gridspec_kw=dict(wspace=0.34, hspace=0.10))
    t = sim.TW
    h = t[1] - t[0]
    out = {}
    for p in ("RRT*", "CHOMP-MS", "DDPM-G"):
        Q = TR[(i, p)]
        v = np.gradient(Q, h, axis=0)
        for j in range(3):
            ax[0, j].plot(t, np.degrees(Q[:, j]), c=COL[p], label=SN[p], ls="--" if p == "RRT*" else "-")
            ax[1, j].plot(t, v[:, j], c=COL[p], ls="--" if p == "RRT*" else "-")
        s = sim.true_scene(sc)
        c = np.array([sim.wpc(s, Q[k], k)[1] for k in range(65)]) * 1e3
        ac = np.abs(np.diff(Q, 2, axis=0) / h / h) / sim.AMAX
        ax[2, 0].plot(t, c[:, 0], c=COL[p], ls="--" if p == "RRT*" else "-")
        ax[2, 1].plot(t, np.minimum(c[:, 2], c[:, 3]), c=COL[p], ls="--" if p == "RRT*" else "-")
        ax[2, 2].plot(t[1:-1], ac.max(1) * 100, c=COL[p], ls="--" if p == "RRT*" else "-")
        out[p] = float(ac.max() * 100)
    for j in range(3):
        ax[0, j].set_title(f"Joint {j+1}", pad=4)
        ax[1, j].axhline(0, color="#AAA", lw=0.8, zorder=0)
        ax[2, j].set_xlabel("Time (s)")
        ax[2, j].set_xlim(0, 4)
    ax[0, 0].set_ylabel("Angle (°)")
    ax[1, 0].set_ylabel("Velocity (rad/s)")
    for a, l in zip(
        ax[2], ("Obstacle clearance (mm)", "Table/self clearance (mm)", "Peak acc. (% of limit)")
    ):
        a.set_ylabel(l, fontsize=8.5)
    ax[2, 0].axhline(0, color="k", ls=":", lw=1.1)
    ax[2, 2].axhline(100, color="k", ls=":", lw=1.1)
    for a, l in zip(ax.ravel(), "abcdefghi"):
        minor(a)
        a.text(0.04, 0.95, f"({l})", transform=a.transAxes, fontsize=8.5, fontweight="bold", va="top")
    for a in ax.ravel():
        y0, y1 = a.get_ylim()
        a.set_ylim(y0, y1 + 0.20 * (y1 - y0))
    fig.align_ylabels(ax[:, 0])
    fig.legend(
        *ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.005)
    )
    return save(fig, "Fig13_joint_profiles"), out


def f_prior():
    d = rd("prior_value")
    fig, ax = plt.subplots(figsize=(W1 * 1.25, 3.15))
    st = {
        "Random restarts": ("#4B2E83", "P", "--"),
        "Diffusion prior": ("#7A7A7A", "o", "-."),
        "Risk-guided diffusion": ("#C1272D", "*", "-"),
    }
    xt = sorted(d.it.unique())
    for n, (c, m, ls) in st.items():
        g = d[d.init == n].pivot(index="scene", columns="it", values="feas") * 100
        mu = g.mean()
        b = np.random.default_rng(0).integers(0, len(g), (2000, len(g)))
        ci = np.percentile(g.values[b].mean(1), [2.5, 97.5], axis=0)
        ax.fill_between(range(len(xt)), *ci, color=c, alpha=0.2, lw=0)
        ax.plot(range(len(xt)), mu, c=c, marker=m, ls=ls, mec="k", mew=0.5, ms=9 if m == "*" else 6, label=n)
    ax.set_xticks(range(len(xt)))
    ax.set_xticklabels(xt)
    ax.set_xlabel("Refinement iterations")
    ax.set_ylabel("Feasible candidates (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right")
    minor(ax, 0, 2)
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    return save(fig, "Fig14_prior_value")


def f_contour():
    d = rd("sweep_val")
    Z = d.pivot(index="M", columns="steps", values="succ")
    Lt = d.pivot(index="M", columns="steps", values="lat")
    st = list(Z.columns)
    M = list(Z.index)
    X, Y = np.meshgrid(range(len(st)), range(len(M)))
    fig, ax = plt.subplots(figsize=(W1 * 1.45, 3.4))
    lv = np.arange(72, 93, 2.0)
    z = np.clip(Z.values, 72, None)
    c = ax.contourf(X, Y, z, levels=lv, cmap="viridis", extend="both")
    ax.contour(X, Y, z, levels=lv, colors="w", linewidths=0.5)
    cs = ax.contour(X, Y, Lt.values, levels=[10, 20, 40, 80], colors="k", linewidths=1.3, linestyles="--")
    ax.clabel(cs, fmt="%d ms", fontsize=8)
    ax.scatter(X, Y, s=13, c="w", edgecolor="k", lw=0.7, zorder=5, clip_on=False)
    ax.plot(st.index(5), M.index(32), marker="*", ms=15, color="#C1272D", mec="w", zorder=6)
    ax.set_xticks(range(len(st)))
    ax.set_xticklabels(st)
    ax.set_yticks(range(len(M)))
    ax.set_yticklabels(M)
    ax.set_xlabel("Sampling steps")
    ax.set_ylabel("Candidates")
    cb = fig.colorbar(c, pad=0.03)
    cb.set_label("Validation success (%)", fontweight="bold")
    cb.ax.tick_params(direction="in")
    ax.tick_params(top=True, right=True, color="k")
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    return save(fig, "Fig15_sampling_budget")


def f_ablation():
    d = rd("trials_ablation")
    o = [
        "Full",
        "No risk ranking",
        "No uncertainty margin",
        "No guidance",
        "No refinement",
        "No guidance, no refinement",
        "Single candidate",
        "No feasibility filter",
        "Static snapshot",
        "Static, no risk ranking",
    ]
    fig, ax = plt.subplots(figsize=(W2 * 0.86, 3.9))
    y = np.arange(len(o))[::-1]
    g = {v: d[d.planner == v] for v in o}
    s = np.array([(g[v].status == 1).mean() * 100 for v in o])
    c = np.array([(g[v].status == 2).mean() * 100 for v in o])
    ax.hlines(y, c, s, color="#BBB", lw=2.2, zorder=1)
    ax.scatter(c, y, s=62, marker="X", color="#C1272D", edgecolor="k", lw=0.6, zorder=3, label="Collision")
    ax.scatter(s, y, s=62, marker="o", color="#4C9F8B", edgecolor="k", lw=0.6, zorder=3, label="Success")
    for yy, a, b in zip(y, c, s):
        ax.text(a - 1.8, yy, h1(a), ha="right", va="center", fontsize=8)
        ax.text(b + 1.8, yy, h1(b), ha="left", va="center", fontsize=8)
    ax.axvline(s[0], color="#4C9F8B", lw=1, ls=":")
    ax.axvline(c[0], color="#C1272D", lw=1, ls=":")
    ax.set_yticks(y)
    ax.set_yticklabels(
        ["Complete method"] + o[1:-2] + ["No forecast in conditioning", "No forecast, no risk ranking"]
    )
    ax.set_xlim(-6, 100)
    ax.set_ylim(-0.6, len(o) - 0.4)
    ax.set_xlabel("Share of 1,200 scenarios (%)")
    ax.tick_params(axis="y", length=0)
    minor(ax, 2, 0)
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    return save(fig, "Fig16_ablation")


def f_heat():
    d = rd("trials_main")
    d["ok"] = (d.status == 1) * 100.0
    d["sb"] = pd.cut(
        d.speed, [0, 0.2, 0.35, 0.5, 0.601], labels=["≤0.20", "0.20–0.35", "0.35–0.50", "0.50–0.60"]
    )
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.95), gridspec_kw=dict(wspace=0.42))
    A = d[d.planner == "DDPM-G"].pivot_table(index="count", columns="sb", values="ok", observed=False)
    N = (
        d[d.planner == "DDPM-G"]
        .pivot_table(index="count", columns="sb", values="ok", aggfunc="size", observed=False)
        .fillna(0)
    )
    Cc = d[d.planner == "CHOMP-MS"].pivot_table(index="count", columns="sb", values="ok", observed=False)
    for a, Z, cm, v, l in (
        (ax[0], A, "YlGnBu", (60, 100), "RG-DDPM success (%)"),
        (ax[1], A - Cc, "PuOr", (-16, 16), "Gain over CHOMP-MS (pp)"),
    ):
        z = Z.values.astype(float)
        z[N.values < 10] = np.nan
        im = a.imshow(np.ma.masked_invalid(z), cmap=cm, vmin=v[0], vmax=v[1], aspect="auto", origin="lower")
        a.set_facecolor("#EEE")
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                ok = np.isfinite(z[i, j])
                rg = im.cmap(im.norm(z[i, j])) if ok else (1, 1, 1, 1)
                lum = np.dot(rg[:3], (0.299, 0.587, 0.114))
                a.text(
                    j,
                    i,
                    (
                        (f"{z[i, j]:+.1f}" if a is ax[1] else f"{z[i, j]:.1f}")
                        + (f"\nn={int(N.values[i, j])}" if a is ax[0] else "")
                        if ok
                        else "n<10"
                    ),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="w" if lum < 0.5 else "k",
                )
        a.set_xticks(range(4))
        a.set_xticklabels([str(c).replace("–", "–\n") for c in Z.columns], fontsize=8)
        a.set_yticks(range(4))
        a.set_yticklabels(Z.index)
        a.set_xlabel("Highest obstacle speed (m/s)")
        a.set_ylabel("Moving obstacles")
        a.tick_params(length=0)
        cb = fig.colorbar(im, ax=a, pad=0.03)
        cb.set_label(l, fontweight="bold", fontsize=8.5)
        cb.ax.tick_params(direction="in")
    lab(ax[0], "(a)", -0.2)
    lab(ax[1], "(b)", -0.2)
    return save(fig, "Fig17_speed_density")


def f_surface():
    import statsmodels.api as sm

    d = rd("trials_main")
    d = d[d.planner == "DDPM-G"]
    X = d[["speed", "count"]].assign(x=d.speed * d["count"])
    X = sm.add_constant(X)
    y = (d.status != 1) * 1.0
    r = sm.Logit(y, X).fit(disp=0)
    s = np.linspace(0.1, 0.6, 40)
    c = np.linspace(1, 4, 40)
    S, Cn = np.meshgrid(s, c)
    z = 100 / (
        1
        + np.exp(
            -(r.params.iloc[0] + r.params.iloc[1] * S + r.params.iloc[2] * Cn + r.params.iloc[3] * S * Cn)
        )
    )
    fig = plt.figure(figsize=(W2 * 0.72, 3.9))
    a = fig.add_subplot(111, projection="3d")
    a.computed_zorder = False
    pf = a.plot_surface(
        S,
        Cn,
        z,
        cmap="turbo",
        lw=0.25,
        edgecolor=(0, 0, 0, 0.35),
        rstride=3,
        cstride=3,
        alpha=0.88,
        vmin=0,
        vmax=45,
        zorder=1,
    )
    b = pd.cut(d.speed, [0, 0.2, 0.35, 0.5, 0.601])
    g = (
        d.assign(f=y * 100, b=b)
        .groupby(["b", "count"], observed=True)
        .agg(f=("f", "mean"), s=("speed", "mean"), n=("f", "size"))
        .reset_index()
    )
    g = g[g.n >= 10]
    a.scatter(g.s, g["count"], g.f, s=26, c="k", depthshade=False, zorder=5)
    for _, q in g.iterrows():
        zz = 100 / (
            1
            + np.exp(
                -(
                    r.params.iloc[0]
                    + r.params.iloc[1] * q.s
                    + r.params.iloc[2] * q["count"]
                    + r.params.iloc[3] * q.s * q["count"]
                )
            )
        )
        a.plot([q.s] * 2, [q["count"]] * 2, [zz, q.f], color="k", lw=1, zorder=4)
    a.contourf(S, Cn, z, zdir="z", offset=-12, cmap="turbo", vmin=0, vmax=45, alpha=0.6, levels=10, zorder=0)
    a.set_zlim(-12, 45)
    a.set_zticks([0, 10, 20, 30, 40])
    a.set_xlabel("Highest speed (m/s)", labelpad=2)
    a.set_ylabel("Moving obstacles", labelpad=2)
    a.set_zlabel("Failure probability (%)", labelpad=1)
    a.set_yticks([1, 2, 3, 4])
    a.view_init(20, -128)
    a.tick_params(pad=0)
    for q in (a.xaxis, a.yaxis, a.zaxis):
        q.pane.set_facecolor("#FBFBFB")
        q.pane.set_edgecolor("#999")
    cb = fig.colorbar(pf, shrink=0.6, pad=0.10)
    cb.set_label("Fitted failure (%)", fontweight="bold")
    cb.ax.tick_params(direction="in")
    return save(fig, "Fig18_failure_surface", pad=0.1), dict(
        p=r.pvalues.round(5).to_dict(), b=r.params.round(3).to_dict()
    )


def f_radar():
    d = rd("trials_stress")
    k = ["fast", "dense", "reversal", "noisy", "occl", "delay"]
    n = [
        "Fast obstacles\n0.6–0.9 m/s",
        "Six obstacles",
        "Sudden\nreversal",
        "High noise\n30–60 mm",
        "Occlusion\n0.5 s",
        "Sensor delay\n0.2 s",
    ]
    th = np.linspace(0, 2 * np.pi, 7)
    fig = plt.figure(figsize=(W2 * 0.82, 3.9))
    a = fig.add_subplot(111, polar=True)
    a.set_theta_offset(np.pi / 2)
    a.set_theta_direction(-1)
    for p in ("CHOMP", "CHOMP-MS", "CHOMP-MS+R", "MPC", "DDPM-G"):
        v = [(d[(d.set == q) & (d.planner == p)].status == 1).mean() * 100 for q in k]
        a.plot(
            th,
            v + v[:1],
            c=COL[p],
            marker=MK[p],
            mec="k",
            mew=0.5,
            ms=10 if p == "DDPM-G" else 6,
            label=SN[p],
            lw=2.4 if p == "DDPM-G" else 1.5,
            zorder=5 if p == "DDPM-G" else 3,
        )
        a.fill(th, v + v[:1], color=COL[p], alpha=0.10 if p == "DDPM-G" else 0)
    a.set_xticks(th[:-1])
    a.set_xticklabels(n, fontsize=8.5)
    a.set_ylim(30, 100)
    a.set_yticks([40, 60, 80, 100])
    a.set_yticklabels(["40", "60", "80", "100%"], fontsize=8)
    a.set_rlabel_position(28)
    a.grid(color="#CCC", lw=0.7)
    a.spines["polar"].set_linewidth(1.2)
    a.tick_params(axis="x", pad=17)
    a.legend(loc="center left", bbox_to_anchor=(1.22, 0.5))
    return save(fig, "Fig19_stress_radar")


def f_calib(p, y, b, raw):
    fig, ax = plt.subplots(1, 2, figsize=(W2, 3.0), gridspec_kw=dict(wspace=0.3))
    a, c = ax
    mx = 32
    a.plot([0, mx], [0, mx], "k--", lw=1.1, label="Perfect calibration")
    for v, col, m, n in (
        (raw, "#7A7A7A", "s", "Sampled share, uncalibrated"),
        (p, "#C1272D", "o", "Calibrated probability"),
    ):
        q = np.quantile(v, np.linspace(0, 1, 7))
        q = np.unique(q)
        ix = np.clip(np.searchsorted(q, v, side="right") - 1, 0, len(q) - 2)
        P_ = []
        Y_ = []
        E = []
        for j in range(len(q) - 1):
            mk = ix == j
            k = y[mk].sum()
            nn = mk.sum()
            if nn < 20:
                continue
            lo, hi = stats.beta.ppf(
                [0.025, 0.975], [k if k else 1e-9, k + 1], [nn - k + 1, nn - k if nn > k else 1e-9]
            )
            P_.append(v[mk].mean() * 100)
            Y_.append(k / nn * 100)
            E.append((k / nn * 100 - lo * 100, hi * 100 - k / nn * 100))
        a.errorbar(P_, Y_, yerr=np.array(E).T, fmt=m, color=col, mec="k", mew=0.6, capsize=3, label=n, ms=6.5)
    a.set_xlabel("Predicted collision probability (%)")
    a.set_ylabel("Observed collisions (%)")
    a.legend(loc="upper left")
    a.set_xlim(0, mx)
    a.set_ylim(0, mx)
    minor(a)
    lab(a, "(a)", -0.18)
    o = np.argsort(-p)
    tp = np.cumsum(y[o]) / y.sum() * 100
    fp = np.cumsum(1 - y[o]) / (1 - y).sum() * 100
    c.plot(np.r_[0, fp], np.r_[0, tp], c="#C1272D", lw=2)
    c.fill_between(np.r_[0, fp], np.r_[0, tp], color="#C1272D", alpha=0.12)
    c.plot([0, 100], [0, 100], "k--", lw=1.1)
    c.set_xlabel("False alarms (%)")
    c.set_ylabel("Collisions detected (%)")
    c.set_xlim(0, 100)
    c.set_ylim(0, 100)
    minor(c)
    lab(c, "(b)", -0.18)
    return save(fig, "Fig20_calibration"), c


def f_slope():
    m, c = rd("trials_main"), rd("trials_closed")
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.9), gridspec_kw=dict(wspace=0.38))
    f = lambda d, p, s: (d[d.planner == p].status == s).mean() * 100
    for a, s, t in ((ax[0], 1, "Success (%)"), (ax[1], 2, "Collision (%)")):
        for p in ("CHOMP", "CHOMP-MS+R", "DDPM-G"):
            v = [f(m, p, s), f(c, p, s)]
            a.plot(
                [0, 1],
                v,
                c=COL[p],
                marker=MK[p],
                mec="k",
                mew=0.5,
                ms=11 if p == "DDPM-G" else 7,
                label=SN[p],
            )
        a.axhline(f(m, "MPC", s), color=COL["MPC"], ls=":", lw=1.8, label="MPC (closed loop)")
        a.set_xticks([0, 1])
        a.set_xticklabels(["Single plan", "Replanned"])
        a.set_xlim(-0.22, 1.22)
        a.set_ylabel(t)
        minor(a, 0, 2)
    ax[1].set_ylim(bottom=0)
    b = ax[2]
    cc = [
        c[(c.planner == p) & (c.status > 0)].clear.dropna() * 1e3 for p in ("CHOMP", "CHOMP-MS+R", "DDPM-G")
    ] + [m[(m.planner == "MPC")].clear * 1e3]
    bp = b.boxplot(
        cc,
        widths=0.58,
        showfliers=False,
        patch_artist=True,
        whis=(5, 95),
        medianprops=dict(color="k", lw=1.6),
        whiskerprops=dict(lw=1.2),
        capprops=dict(lw=1.2),
    )
    for q, k in zip(bp["boxes"], ("CHOMP", "CHOMP-MS+R", "DDPM-G", "MPC")):
        q.set(facecolor=COL[k], alpha=0.65, lw=1.1)
    b.axhline(0, color="k", ls="--", lw=1)
    b.set_xticklabels(["CHOMP", "MS+R", "RG-\nDDPM", "MPC"], fontsize=7.6)
    b.set_ylabel("Clearance (mm)")
    minor(b, 0, 2)
    for a, l in zip(ax, "abc"):
        lab(a, f"({l})", -0.28)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.09))
    return save(fig, "Fig21_receding_horizon")


def f_alluvial(F):
    """F: DataFrame planner, cause, n"""
    pl = ["CHOMP-MS+R", "MPC", "DDPM-G"]
    cs = [
        "Manoeuvring obstacle scene",
        "Straight-motion scene",
        "Fixture contact",
        "No feasible candidate",
        "Goal not reached",
    ]
    cc = ["#C1272D", "#E9A23B", "#777777", "#BFBFBF", "#4F93CE"]
    tot = F.n.sum()
    gap = tot * 0.06
    fig, ax = plt.subplots(figsize=(W2 * 0.86, 3.7))
    ax.axis("off")
    ax.set_xlim(-0.36, 1.50)
    py = {}
    y = 0
    for p in pl:
        n = F[F.planner == p].n.sum()
        py[p] = [y, n]
        y += n + gap
    H = y - gap
    cy = {}
    tc = {c: F[F.cause == c].n.sum() for c in cs}
    cs2 = [c for c in cs if tc[c] > 0]
    g2 = (H - tot) / max(1, len(cs2) - 1)
    y = 0
    for c in cs2:
        cy[c] = [y, tc[c]]
        y += tc[c] + g2
    for p in pl:
        a, n = py[p]
        ax.add_patch(Rectangle((-0.03, a), 0.06, n, fc=COL[p], ec="k", lw=0.8))
        ax.text(
            -0.05,
            a + n / 2,
            f"{SN[p]}\n{n} failures",
            ha="right",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    for c in cs2:
        a, n = cy[c]
        ax.add_patch(Rectangle((0.97, a), 0.06, n, fc=cc[cs.index(c)], ec="k", lw=0.8))
        ax.text(1.05, a + n / 2, f"{c} ({n})", ha="left", va="center", fontsize=8.5)
    op = {p: py[p][0] for p in pl}
    oc = {c: cy[c][0] for c in cs2}
    for p in pl:
        for c in cs2:
            n = F[(F.planner == p) & (F.cause == c)].n.sum()
            if not n:
                continue
            a, b = op[p], oc[c]
            v = [
                (0.03, a),
                (0.45, a),
                (0.55, b),
                (0.97, b),
                (0.97, b + n),
                (0.55, b + n),
                (0.45, a + n),
                (0.03, a + n),
                (0.03, a),
            ]
            ax.add_patch(
                PathPatch(MP(v, [1, 4, 4, 4, 2, 4, 4, 4, 79]), fc=cc[cs.index(c)], alpha=0.45, ec="none")
            )
            op[p] += n
            oc[c] += n
            if n > tot * 0.025:
                ax.text(0.09, a + n / 2, n, fontsize=8, va="center")
    ax.set_ylim(H * 1.01, -H * 0.01)
    return save(fig, "Fig22_failure_causes")


def f_pareto():
    d, l = rd("trials_main"), rd("latency")
    fig, ax = plt.subplots(figsize=(W2 * 0.80, 3.7))
    sz = lambda a: 30 + (a / 4.0) ** 2 * 560
    off = {
        "RRT*": (15, 0, "left"),
        "CHOMP": (12, 0, "left"),
        "CHOMP-MS": (-15, 2, "right"),
        "CHOMP-MS+R": (-16, -2, "right"),
        "MPC": (15, 0, "left"),
        "DDPM": (-14, -3, "right"),
        "DDPM-G": (14, 5, "left"),
    }
    for p in PL:
        q = d[d.planner == p]
        s = (q.status == 1).mean() * 100
        x = l[l.planner == p].lat.median()
        ac = q[q.status == 1].acc.median()
        ax.scatter(
            x, s, s=sz(ac), c=COL[p], alpha=0.75, edgecolor="k", lw=1, zorder=4 if p == "DDPM-G" else 3
        )
        ax.annotate(
            SN[p],
            (x, s),
            xytext=off[p][:2],
            textcoords="offset points",
            ha=off[p][2],
            va="center",
            fontsize=8.6,
            fontweight="bold" if p == "DDPM-G" else "normal",
        )
    ax.set_xscale("log")
    ax.set_xticks([0.3, 1, 3, 10, 30, 100])
    ax.set_xticklabels(["0.3", "1", "3", "10", "30", "100"])
    ax.set_xlabel("Median computation time (ms)")
    ax.set_ylabel("Planning success (%)")
    ax.set_ylim(64, 93)
    ax.set_xlim(0.25, 200)
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.legend(
        [plt.scatter([], [], s=sz(a), c="#CCC", edgecolor="k") for a in (1, 2, 3)],
        ["1", "2", "3"],
        title="RMS acceleration (rad/s²)",
        loc="lower left",
        ncol=3,
        title_fontsize=8,
        borderpad=0.6,
        handletextpad=0.6,
        bbox_to_anchor=(0.0, 0.20),
    )
    return save(fig, "Fig23_tradeoff")


def f_export():
    e, r = rd("export"), rd("resolution")
    fig, ax = plt.subplots(1, 2, figsize=(W2, 3.0), gridspec_kw=dict(wspace=0.3))
    a, b = ax
    ns = [9, 17, 33, 65]
    v = [np.log10(e[e.n == n].tcp.values) for n in ns]
    q = a.violinplot(v, widths=0.8, showextrema=False)
    for k, c in zip(q["bodies"], ("#E9A23B", "#4F93CE", "#4C9F8B", "#C1272D")):
        k.set(facecolor=c, alpha=0.6, edgecolor="k", lw=1)
    for i, x in enumerate(v):
        a.plot([i + 1] * 2, np.percentile(x, [25, 75]), "k", lw=5, solid_capstyle="butt")
        a.plot(i + 1, np.median(x), "o", mfc="w", mec="k", ms=5)
    a.set_yticks([0, 1, 2])
    a.set_yticklabels(["1", "10", "100"])
    a.yaxis.set_minor_locator(mpl.ticker.FixedLocator(np.log10([0.2, 0.3, 0.5, 2, 3, 5, 20, 30, 50])))
    a.set_xticks(range(1, 5))
    a.set_xticklabels(ns)
    a.set_xlabel("Taught points per program")
    a.set_ylabel("Largest tool deviation (mm)")
    lab(a, "(a)", -0.2)
    a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    w = r.pivot(index="scene", columns="n", values="clear")
    ref = w[1025] <= 0
    nn = [9, 17, 33, 65, 129, 257, 513]
    ms = [100 * (ref & (w[n] > 0)).sum() / ref.sum() for n in nn]
    b.bar(range(len(nn)), ms, color="#4F93CE", edgecolor="k", lw=0.8, width=0.64)
    for i, x in enumerate(ms):
        b.text(i, x + 0.8, f"{x:.1f}", ha="center", fontsize=8)
    b.set_xticks(range(len(nn)))
    b.set_xticklabels(nn)
    b.set_xlabel("Collision checks per trajectory")
    b.set_ylabel("Missed collisions (%)")
    b.set_ylim(0, max(ms) * 1.18 + 1)
    minor(b, 0, 2)
    [
        b.annotate(
            t,
            (i, 2.4),
            xytext=(i, y),
            ha="center",
            fontsize=8,
            arrowprops=dict(arrowstyle="-|>", lw=1.1, color="k"),
        )
        for i, y, t in ((3, 9.5, "planning\ngrid"), (5, 9.5, "evaluation\ngrid"))
    ]
    lab(b, "(b)", -0.2)
    return save(fig, "Fig24_export_resolution"), dict(zip(nn, ms)), int(ref.sum())
