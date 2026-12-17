from fig_results import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def graphical(sc, Qs, fut, s_res, sim):
    """Qs: candidate trajectories (n,65,6); fut: sampled obstacle futures; s_res: list (name, success, collision, colour)"""
    fig = plt.figure(figsize=(13.28 / 1.6, 5.31 / 1.6))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.axis("off")
    bg.set_xlim(0, 100)
    bg.set_ylim(0, 40)
    for x, w, c, t in (
        (0.6, 31.6, "#EAF1FB", "1  Forecast with manoeuvres"),
        (34.2, 31.6, "#FDF1EE", "2  Guided diffusion and hard filter"),
        (67.8, 31.6, "#EAF6F2", "3  Paired evaluation"),
    ):
        bg.add_patch(
            FancyBboxPatch((x, 1.2), w, 37.4, boxstyle="round,pad=0,rounding_size=1.2", fc=c, ec="none")
        )
        bg.text(x + w / 2, 36.3, t, ha="center", va="center", fontsize=11, fontweight="bold", color="#1F2A44")
    for x in (32.4, 66.0):
        bg.add_patch(
            FancyArrowPatch(
                (x - 0.3, 19.5),
                (x + 2.0, 19.5),
                arrowstyle="-|>",
                mutation_scale=20,
                lw=3,
                color="#1F2A44",
                zorder=10,
            )
        )
    al = np.concatenate(
        [
            np.array([[sim.fkp(q)[4] for q in Q] for Q in Qs]).reshape(-1, 3),
            sc["true"][:, ::32].reshape(-1, 3),
        ]
    )
    lo = al.min(0) - 0.1
    hi = al.max(0) + 0.1
    lo = np.maximum(lo, -0.8)
    hi = np.minimum(hi, 0.9)
    lo[2] = 0
    hi[2] = max(hi[2], 0.8)

    def cell(r, q):
        a = fig.add_axes(r, projection="3d")
        a.patch.set_alpha(0)
        a.computed_zorder = True
        arm(a, q, 0.95)
        for p in sc["stat"]:
            cyl(a, [p[0], p[1], 0], [p[0], p[1], p[2]], p[3], "#777", 0.6)
        a.set_xlim(lo[0], hi[0])
        a.set_ylim(lo[1], hi[1])
        a.set_zlim(0, hi[2])
        a.set_box_aspect(hi - lo, zoom=1.30)
        a.axis("off")
        a.view_init(24, -58)
        X, Y = np.meshgrid([lo[0], hi[0]], [lo[1], hi[1]])
        a.plot_surface(X, Y, 0 * X, color="#D5DAE3", alpha=0.35, lw=0)
        return a

    a = cell([0.005, 0.135, 0.315, 0.76], Qs[0][0])
    M = sc["true"][:, 0]
    for o in range(len(sc["rad"])):
        sph(a, M[o], sc["rad"][o], "#7E57A8", 0.9)
        for k in range(30):
            t = fut[k, o]
            ok = ((t > lo + 0.02) & (t < hi)).all(1)
            t = np.where(ok[:, None], t, np.nan)
            a.plot(*t.T, color="#E08A2E", lw=0.9, alpha=0.55)
    bg.text(16.4, 3.6, "Sampled obstacle futures give a collision risk", ha="center", fontsize=8.6)
    a = cell([0.342, 0.135, 0.315, 0.76], Qs[0][0])
    for Q in Qs[1:]:
        p = np.array([sim.fkp(q)[4] for q in Q])
        a.plot(*p.T, color="#2E7D9E", lw=0.8, alpha=0.45)
    p = np.array([sim.fkp(q)[4] for q in Qs[0]])
    a.plot(*p.T, color="#C1272D", lw=2.8)
    bg.text(50, 3.6, "32 candidates, lowest-risk feasible motion (red)", ha="center", fontsize=8.6)
    b = fig.add_axes([0.772, 0.235, 0.150, 0.585])
    b.patch.set_alpha(0)
    y = np.arange(len(s_res))[::-1]
    b.barh(y, [r[1] for r in s_res], color=[r[3] for r in s_res], edgecolor="k", lw=0.8, height=0.62)
    for yy, r in zip(y, s_res):
        b.text(3, yy, f"{h1(r[1])}%", va="center", ha="left", color="w", fontweight="bold", fontsize=9)
        b.text(103, yy, f"{h1(r[2])}%", va="center", fontsize=8.6, color="#8E1B20", fontweight="bold")
    b.set_yticks(y)
    b.set_yticklabels([r[0] for r in s_res], fontsize=8.4)
    b.set_xlim(0, 100)
    b.set_xlabel("Success (%)", fontsize=9)
    b.text(
        134,
        len(s_res) - 0.50,
        "Collisions",
        fontsize=7.8,
        color="#8E1B20",
        fontweight="bold",
        ha="right",
        va="bottom",
        clip_on=False,
    )
    b.spines[["top", "right"]].set_visible(False)
    b.tick_params(top=False, right=False, axis="both", length=3)
    bg.text(83.6, 3.6, "1,200 paired simulated scenarios", ha="center", fontsize=8.6)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(
        f"{OUT}/Graphical_Abstract.jpg",
        dpi=600,
        facecolor="white",
        pil_kwargs=dict(quality=94, subsampling=0),
    )
    plt.close(fig)
