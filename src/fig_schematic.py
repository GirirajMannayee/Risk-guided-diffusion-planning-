"""Schematic figures: robot model, workflow, denoiser."""

from figstyle import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sim import *

B_ = "#3B66B0"
R_ = "#C1272D"
G_ = "#2E9E83"


def box(ax, x, y, w, h, t, sub=None, fc="#EAF1FB", ec="#3B66B0", fs=8.5, ls="-", sf=7.2):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.10", fc=fc, ec=ec, lw=1.3, ls=ls)
    )
    ax.text(
        x + w / 2,
        y + h * (0.70 if sub else 0.5),
        t,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold",
        linespacing=1.05,
    )
    if sub:
        ax.text(
            x + w / 2,
            y + h * 0.31,
            sub,
            ha="center",
            va="center",
            fontsize=sf,
            color="#333",
            linespacing=1.15,
        )


def arr(ax, a, b, c="#333", rad=0, ls="-", lw=1.4):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>",
            mutation_scale=10,
            lw=lw,
            color=c,
            connectionstyle=f"arc3,rad={rad}",
            ls=ls,
            shrinkA=0,
            shrinkB=0,
        )
    )


def fig01():
    fig, ax = plt.subplots(figsize=(W2, 4.35))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 8.7)
    ax.axis("off")
    for y, h, t, c in (
        (5.75, 2.85, "PREDICTION", "#F4F7FC"),
        (2.95, 2.6, "GENERATION", "#FDF6F3"),
        (0.1, 2.65, "SUPERVISION", "#F3FAF7"),
    ):
        ax.add_patch(plt.Rectangle((0, y), 14.4, h, fc=c, ec="none"))
        ax.text(
            0.24,
            y + h / 2,
            t,
            rotation=90,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color="#555",
        )
    box(ax, 0.6, 6.3, 2.9, 1.8, "Cell state", "joint state, goal,\nstatic fixtures")
    box(ax, 4.2, 6.3, 3.0, 1.8, "Position history", "21 samples at 20 Hz,\nnoise 2–30 mm")
    box(ax, 7.9, 6.3, 2.9, 1.8, "Kalman forecast", "mean and spread\nup to 4 s ahead")
    box(ax, 11.5, 6.3, 2.7, 1.8, "Margin inflation", "growing with\nforecast spread")
    kw = dict(fc="#FBEAE7", ec=R_)
    box(ax, 0.6, 3.35, 2.9, 1.8, "Conditioning", "obstacle state matched\nto each control point", **kw)
    box(ax, 4.2, 3.35, 3.0, 1.8, "Denoiser", "5 sampling steps,\n32 candidates", **kw)
    box(ax, 7.9, 3.35, 2.9, 1.8, "Risk guidance", "clipped gradient on\nthe clean estimate", **kw)
    box(ax, 11.5, 3.35, 2.7, 1.8, "Refinement", "10 covariant\niterations", **kw)
    kw = dict(fc="#E4F4EF", ec=G_)
    box(ax, 11.5, 0.5, 2.7, 1.8, "Hard filter", "clearance, limits,\nself-collision", **kw)
    box(ax, 7.9, 0.5, 2.9, 1.8, "Ranking and risk", "lowest cost, calibrated\nprobability", **kw)
    box(ax, 4.2, 0.5, 3.0, 1.8, "Execution", "0.5 s segment, then\nreplan or stop", **kw)
    box(
        ax,
        0.6,
        0.5,
        2.9,
        1.8,
        "Program export",
        "TP file for ROBOGUIDE\n(not executed here)",
        fc="white",
        ec="#777",
        ls="--",
    )
    for x0, x1 in ((3.5, 4.2), (7.2, 7.9), (10.8, 11.5)):
        if x0 > 3.6:
            arr(ax, (x0, 7.2), (x1, 7.2))
        arr(ax, (x0, 4.25), (x1, 4.25), R_)
    arr(ax, (1.5, 6.3), (1.5, 5.15))
    arr(ax, (12.85, 3.35), (12.85, 2.3), G_)
    arr(ax, (11.5, 1.4), (10.8, 1.4), G_)
    arr(ax, (7.9, 1.4), (7.2, 1.4), G_)
    arr(ax, (4.2, 1.4), (3.5, 1.4), "#777", ls="--")
    ax.plot([12.85, 12.85, 2.6], [6.3, 5.6, 5.6], color="#333", lw=1.4)
    arr(ax, (2.6, 5.62), (2.6, 5.15))
    arr(ax, (9.35, 5.6), (9.35, 5.15))
    ax.plot([5.7, 5.7, 3.85, 3.85], [2.3, 2.72, 2.72, 7.2], color=G_, lw=1.4, ls=(0, (4, 2)))
    arr(ax, (3.85, 7.2), (4.2, 7.2), G_)
    ax.text(3.98, 5.93, "new observations", fontsize=7.2, color="#1E7560", va="center")
    return save(fig, "Fig02_workflow")


def cyl(ax, a, b, r, c, al=0.35, n=20):
    a = np.array(a, float)
    b = np.array(b, float)
    d = b - a
    L_ = np.linalg.norm(d) + 1e-9
    d /= L_
    u = np.cross(d, [0, 0, 1.0])
    u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-6 else np.array([1.0, 0, 0])
    v = np.cross(d, u)
    t = np.linspace(0, 2 * np.pi, n)
    s = np.concatenate(
        [-r * np.cos(np.linspace(0, np.pi / 2, 6)), L_ + r * np.sin(np.linspace(0, np.pi / 2, 6))]
    )
    rr = np.concatenate([r * np.sin(np.linspace(0, np.pi / 2, 6)), r * np.cos(np.linspace(0, np.pi / 2, 6))])
    X = (
        a[:, None, None]
        + d[:, None, None] * s[None, :, None]
        + rr[None, :, None] * (u[:, None, None] * np.cos(t) + v[:, None, None] * np.sin(t))
    )
    ax.plot_surface(*X, color=c, alpha=al, lw=0, antialiased=True, shade=True)


CS = ("#8FA6C9", "#3B66B0", "#E08A2E", "#C1272D")


def arm(ax, q, al=0.5, cs=CS, base=True):
    p = fkp(q)
    if base:
        cyl(ax, [0, 0, 0.02], [0, 0, 0.33], 0.09, cs[0], al)
    for a, b, r, c in ((0, 1, 0.065, cs[1]), (2, 3, 0.055, cs[2]), (3, 4, 0.045, cs[3])):
        cyl(ax, p[a], p[b], r, c, al)
    return p


def sph(ax, c, r, col, al=0.6):
    u, v = np.mgrid[0 : 2 * np.pi : 22j, 0 : np.pi : 12j]
    ax.plot_surface(
        c[0] + r * np.cos(u) * np.sin(v),
        c[1] + r * np.sin(u) * np.sin(v),
        c[2] + r * np.cos(v),
        color=col,
        alpha=al,
        lw=0,
    )


def ax3(ax, l=(-0.15, 0.75), y=(-0.45, 0.45), z=(0, 0.9), tick=True):
    ax.set_xlim(*l)
    ax.set_ylim(*y)
    ax.set_zlim(*z)
    ax.set_box_aspect((l[1] - l[0], y[1] - y[0], z[1] - z[0]))
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor("#FAFAFA")
        a.pane.set_edgecolor("#BBB")
        a._axinfo["grid"].update(color="#DDD", linewidth=0.6)
        a.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.tick_params(labelsize=7.2, pad=-2)
    ax.set_xlabel("x (m)", fontsize=8.5, labelpad=-5)
    ax.set_ylabel("y (m)", fontsize=8.5, labelpad=-5)
    ax.set_zlabel("z (m)", fontsize=8.5, labelpad=-6)


def fig02():
    q = np.array([0.35, 0.45, 0.35, 0.6, 0.9, 0.0])
    fig = plt.figure(figsize=(W2, 3.4))
    a1 = fig.add_axes([-0.03, 0.03, 0.5, 0.95], projection="3d")
    a2 = fig.add_axes([0.48, 0.03, 0.5, 0.95], projection="3d")
    p = fkp(q)
    c1, s1 = np.cos(q[0]), np.sin(q[0])
    y_ = np.array([-s1, c1, 0])
    f = (p[3] - p[2]) / np.linalg.norm(p[3] - p[2])
    t = (p[4] - p[3]) / np.linalg.norm(p[4] - p[3])
    x5 = np.cross(f, t)
    x5 /= np.linalg.norm(x5)
    a1.plot(
        *np.array([[0, 0, 0], [0, 0, 0.33], p[0], p[1], p[2], p[3], p[4]]).T,
        color="#444",
        lw=4,
        solid_capstyle="round",
    )
    off = dict(
        J1=(-0.13, 0, 0.0),
        J2=(-0.14, 0, 0.05),
        J3=(-0.06, 0, 0.09),
        J4=(-0.02, 0, 0.09),
        J5=(0.09, 0.03, 0.06),
        J6=(0.08, 0, -0.0),
    )
    for o, d, n in [
        ([0, 0, 0.12], [0, 0, 1], "J1"),
        (p[0], y_, "J2"),
        (p[1], y_, "J3"),
        ((p[2] + p[3]) / 2, f, "J4"),
        (p[3], x5, "J5"),
        ((p[3] + p[4]) / 2, t, "J6"),
    ]:
        o = np.array(o)
        a1.quiver(*o, *(np.array(d) * 0.17), color="#3B66B0", lw=1.9, arrow_length_ratio=0.3)
        a1.scatter(*o, s=44, color="#C1272D", depthshade=False, edgecolor="k", lw=0.6)
        a1.text(*(o + np.array(off[n])), n, fontsize=9, fontweight="bold")
    a1.scatter(*p[4], s=48, marker="D", color="#2E9E83", edgecolor="k", lw=0.6, depthshade=False)
    a1.text(*(p[4] + [-0.05, 0, -0.09]), "TCP", fontsize=9, fontweight="bold", color="#1E7560")
    ax3(a1)
    a1.view_init(18, -62)
    a1.text2D(0.06, 0.93, "(a) Kinematic chain", transform=a1.transAxes, fontsize=9.5, fontweight="bold")
    arm(a2, q, 0.75)
    sph(a2, [0.42, -0.28, 0.52], 0.08, "#7E57A8", 0.75)
    sph(a2, [0.42, -0.28, 0.52], 0.125, "#7E57A8", 0.15)
    cyl(a2, [0.55, 0.28, 0], [0.55, 0.28, 0.45], 0.05, "#777", 0.7)
    ax3(a2)
    a2.view_init(18, -62)
    a2.text2D(
        0.06, 0.93, "(b) Capsule collision model", transform=a2.transAxes, fontsize=9.5, fontweight="bold"
    )
    fig.legend(
        [plt.Rectangle((0, 0), 1, 1, fc=c) for c in CS + ("#7E57A8", "#777")],
        [
            "Base column",
            "Upper arm",
            "Forearm",
            "Wrist and tool",
            "Moving obstacle and margin",
            "Static post",
        ],
        loc="lower center",
        ncol=6,
        fontsize=7.6,
        handlelength=1.1,
        columnspacing=1.2,
        bbox_to_anchor=(0.5, -0.05),
    )
    return save(fig, "Fig01_robot_model", pad=0.06)


def fig03():
    fig, ax = plt.subplots(figsize=(W2, 3.75))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 7.5)
    ax.axis("off")
    Gk = dict(fc="#F1F1F1", ec="#666", fs=8, sf=7)
    Bk = dict(fc="#EAF1FB", ec=B_, fs=8, sf=7)
    Pk = dict(fc="#F0EAF7", ec="#7E57A8", fs=8, sf=7)
    Rk = dict(fc="#FBEAE7", ec=R_, fs=7.8, sf=7)
    Ek = dict(fc="#E4F4EF", ec=G_, fs=8, sf=7)
    box(ax, 0.05, 5.75, 2.75, 1.5, "Noisy residual", "12 tokens × 6 joints", **Gk)
    box(ax, 0.05, 3.95, 2.75, 1.5, "Reference pose", "angles and key points\nat each abscissa", **Gk)
    box(ax, 0.05, 2.15, 2.75, 1.5, "Obstacle forecast", "position, velocity,\nradius, margin", **Gk)
    box(ax, 0.05, 0.35, 2.75, 1.5, "Fixtures", "position, height,\nradius", **Gk)
    box(ax, 3.3, 4.85, 1.95, 1.5, "Linear\nembedding", **Bk)
    box(ax, 3.3, 2.15, 1.95, 1.5, "Shared MLP", "per obstacle", **Pk)
    box(ax, 3.3, 0.35, 1.95, 1.5, "Shared MLP", "per fixture", **Pk)
    arr(ax, (2.8, 6.5), (3.3, 5.95))
    arr(ax, (2.8, 4.7), (3.3, 5.25))
    arr(ax, (2.8, 2.9), (3.3, 2.9))
    arr(ax, (2.8, 1.1), (3.3, 1.1))
    ax.add_patch(plt.Circle((5.95, 2.0), 0.3, fc="white", ec="#7E57A8", lw=1.3))
    ax.text(5.95, 1.98, "Σ", ha="center", va="center", fontsize=11)
    arr(ax, (5.25, 2.9), (5.75, 2.24), "#7E57A8")
    arr(ax, (5.25, 1.1), (5.75, 1.76), "#7E57A8")
    ax.add_patch(
        FancyBboxPatch(
            (6.6, 2.75),
            5.0,
            4.45,
            boxstyle="round,pad=0,rounding_size=.12",
            fc="#FFFDFB",
            ec=R_,
            lw=1.4,
            ls=(0, (5, 2)),
        )
    )
    ax.text(
        9.1,
        6.83,
        "Residual block (repeated five times)",
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold",
        color=R_,
    )
    box(ax, 6.8, 4.85, 2.15, 1.5, "Token mixing", "exchange\nbetween times", **Rk)
    box(ax, 9.2, 4.85, 2.25, 1.5, "Channel mixing", "SiLU, width 192", **Rk)
    box(ax, 7.6, 3.0, 3.0, 1.1, "Scale and shift", None, **Rk)
    arr(ax, (5.25, 5.6), (6.8, 5.6))
    arr(ax, (8.95, 5.6), (9.2, 5.6))
    arr(ax, (8.1, 4.1), (7.9, 4.85), R_)
    arr(ax, (10.1, 4.1), (10.3, 4.85), R_)
    ax.plot([5.95, 5.95], [2.3, 5.12], color="#7E57A8", lw=1.4)
    arr(ax, (5.93, 5.1), (6.8, 5.1), "#7E57A8")
    ax.text(6.28, 3.6, "added to tokens", fontsize=7, color="#5B3C80", ha="center", va="center", rotation=90)
    box(ax, 7.6, 0.35, 3.0, 1.5, "Diffusion step", "sinusoidal embedding\nand two-layer MLP", **Gk)
    arr(ax, (9.1, 1.85), (9.1, 3.0))
    box(ax, 12.0, 4.85, 2.35, 1.5, "Predicted noise", "12 tokens × 6 joints", **Ek)
    arr(ax, (11.45, 5.6), (12.0, 5.6), G_)
    box(ax, 12.0, 2.15, 2.35, 1.5, "Clean estimate", "input to\nrisk guidance", **Ek)
    arr(ax, (13.17, 4.85), (13.17, 3.65), G_)
    return save(fig, "Fig03_denoiser")
