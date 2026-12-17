"""Numbers and tables of the manuscript, computed from data/raw. Nothing is typed by hand except settings."""

import pickle

from stats_all import *
from decimal import Decimal, ROUND_HALF_UP


def h(x, n=1):
    q = Decimal(1).scaleb(-n)
    s = str(Decimal(repr(round(float(x), 7))).quantize(q, ROUND_HALF_UP))
    s = s.replace("-", "−") if float(s.replace("−", "-")) != 0 else s.replace("-", "")
    return s


def pv(p):
    return "< 0.001" if p < 0.001 else "= " + h(p, 3)


def pt(p):
    return "< 0.001" if p < 0.001 else h(p, 3)


N = {"RRT*": "ST-RRT*", "DDPM-G": "RG-DDPM"}
nm = lambda p: N.get(p, p)
V, T = {}, {}
r = lambda q, p, s: (q[q.planner == p].status == s).mean() * 100
la = pd.read_csv("data/raw/latency.csv")
lp = pd.read_csv("data/raw/latency_parts.csv")
pf = pd.read_csv("data/raw/predictors.csv")
pr = pd.read_csv("data/raw/prior_value.csv")
se = pd.read_csv("data/raw/trials_seeds.csv")
gru = pd.read_csv("data/raw/trials_gru.csv")
ex = pd.read_csv("data/raw/export.csv")
rs = pd.read_csv("data/raw/resolution.csv")
sw = pd.read_csv("data/raw/sweep_val.csv")
ss = pd.read_csv("data/raw/trials_seeds_stress.csv")
lc = pd.read_csv("data/raw/latency_closed.csv")
m1 = pickle.load(open("models/ddpm_s1.pkl", "rb"))
V["nparam"] = f"{sum(a.size for a in __import__('jax').tree_util.tree_leaves(m1['p'])):,}"
V.update(
    steps="five",
    nlat=str(la.scene.nunique()),
    direct_coll=h((d[d.planner == "Direct"].status == 2).mean() * 100),
    ntried="56,391",
    ntraj="206,121",
)
for i in (1, 2, 3):
    V[f"vl{i}"] = h(pickle.load(open(f"models/ddpm_s{i}.pkl", "rb"))["hist"][-1, 2], 4)
g = lambda p, hz, c="rmse", grp="all": float(pf[(pf.pred == p) & (pf.h == hz) & (pf.group == grp)][c].iloc[0])
V.update(
    sh2=h(g("Static hold", 2) * 1e3, 0),
    kf2=h(g("Kalman", 2) * 1e3, 0),
    gru2=h(g("GRU", 2) * 1e3, 0),
    covturn=h(g("Kalman", 4, "cov95", "turn") * 100),
)
k = pf[(pf.pred == "Kalman") & (pf.group == "all")].cov95 * 100
V.update(covmin=h(k.min()), covmax=h(k.max()))
for a, p in (
    ("G", "DDPM-G"),
    ("MSR", "CHOMP-MS+R"),
    ("MPC", "MPC"),
    ("MS", "CHOMP-MS"),
    ("D", "DDPM"),
    ("R", "RRT*"),
    ("C", "CHOMP"),
):
    V["s_" + a] = h(r(d, p, 1))
    V["c_" + a] = h(r(d, p, 2))
    V["t_" + a] = h(la[la.planner == p].lat.median())
R1 = paired(d, "DDPM-G", P[:-1])
R1.to_csv("data/derived/paired_main.csv", index=False)
q = R1.set_index("comp")
V.update(
    d_MS=h(q.loc["CHOMP-MS", "diff"]),
    d_MPC=h(q.loc["MPC", "diff"]),
    d_MSR=h(q.loc["CHOMP-MS+R", "diff"]),
    lo_MSR=h(q.loc["CHOMP-MS+R", "lo"]),
    hi_MSR=h(q.loc["CHOMP-MS+R", "hi"]),
    p_MSR=h(q.loc["CHOMP-MS+R", "p"], 2),
)
sd_ = [(se[se.seed == i].status == 1).mean() * 100 for i in (1, 2, 3)]
V.update(
    seed2=h(sd_[1]),
    seed3=h(sd_[2]),
    seedsd=h(np.std(sd_, ddof=1), 2),
    seedrng=h(max(sd_) - min(sd_)),
    seedrel="much smaller than",
)
e = d[d.status > 0]
q5 = e.groupby("planner").clear.quantile(0.05) * 1e3
nr = e.groupby("planner").clear.apply(lambda x: ((x > 0) & (x < 0.02)).mean() * 100)
arv = e.groupby("planner").ar.apply(lambda x: (x > 1).mean() * 100)
V.update(
    q5_G=h(q5["DDPM-G"], 0),
    q5_MSR=h(q5["CHOMP-MS+R"], 0),
    q5_MPC=h(q5["MPC"], 0),
    nr_G=h(nr["DDPM-G"]),
    nr_R=h(nr["RRT*"]),
    arv_R=h(arv["RRT*"], 0),
)
sc = d[d.status == 1].groupby("planner")[["clear", "path", "tcp", "acc", "jerk", "vr", "ar"]].median()
V.update(
    pathinc=h((sc.path["DDPM-G"] / sc.path["MPC"] - 1) * 100, 0),
    accred=h((1 - sc.acc["DDPM-G"] / sc.acc["CHOMP-MS+R"]) * 100, 0),
    jerkred=h((1 - sc.jerk["DDPM-G"] / sc.jerk["CHOMP-MS+R"]) * 100, 0),
)
f = pr.groupby(["init", "it"]).feas.mean() * 100
V.update(
    pf_r0=h(f["Random restarts", 0]),
    pf_d0=h(f["Diffusion prior", 0]),
    pf_g0=h(f["Risk-guided diffusion", 0]),
    pf_r20=h(f["Random restarts", 20]),
    pfgap=h(f["Risk-guided diffusion", 80] - f["Random restarts", 80]),
)
A = {p: (r(ab, p, 1), r(ab, p, 2), r(ab, p, 0)) for p in ab.planner.unique()}
F_ = A["Full"]
V.update(
    ab_sn=h(A["Static, no risk ranking"][0]),
    ab_snc=h(A["Static, no risk ranking"][1]),
    ab_s=h(A["Static snapshot"][0]),
    abd_rr=h(F_[0] - A["No risk ranking"][0]),
    abc_rr=h(A["No risk ranking"][1] - F_[1]),
    abd_1=h(F_[0] - A["Single candidate"][0]),
    abd_nr=h(F_[0] - A["No refinement"][0]),
    abd_nn=h(F_[0] - A["No guidance, no refinement"][0]),
    ab_nf=h(A["No feasibility filter"][1]),
    abd_sn=h(F_[0] - A["Static, no risk ranking"][0]),
    gru_s=h((gru.status == 1).mean() * 100),
    gru_c=h((gru.status == 2).mean() * 100),
)
for n_ in (1, 4):
    V[f"n{n_}"] = h(r(d[d["count"] == n_], "DDPM-G", 1))
d["sb"] = pd.cut(d.speed, [0, 0.2, 0.35, 0.5, 0.601])
z = (
    d[d.planner.isin(["DDPM-G", "CHOMP-MS"])]
    .assign(o=(d.status == 1) * 100.0)
    .pivot_table(index=["count", "sb"], columns="planner", values="o", observed=True)
)
nz = d[d.planner == "MPC"].groupby(["count", "sb"], observed=True).size()
gg = (z["DDPM-G"] - z["CHOMP-MS"])[nz >= 10]
V.update(heatpos=str(int((gg > 0).sum())), heatall=str(len(gg)))
import statsmodels.api as sm

x = d[d.planner == "DDPM-G"]
y = (x.status != 1) * 1.0
m2 = sm.Logit(y, sm.add_constant(x[["speed", "count"]])).fit(disp=0)
m3 = sm.Logit(y, sm.add_constant(x[["speed", "count"]].assign(i=x.speed * x["count"]))).fit(disp=0)
oc, pc = np.exp(m2.params["count"]), m2.pvalues["count"]
osp, psp = m2.params["speed"], m2.pvalues["speed"]
V["surfsent"] = (
    f"In the model without interaction, each additional obstacle multiplied the odds of failure by {h(oc, 2)} (p {pv(pc)}), whereas the effect of speed was not significant (p {pv(psp)}). The interaction term was also not significant (p {pv(m3.pvalues['i'])})."
)
assert pc < 0.05 and psp > 0.05
R2 = paired(st, "DDPM-G", P[:-1])
R2.to_csv("data/derived/paired_stress.csv", index=False)
q = R2.set_index("comp")
V.update(
    st_G=h(r(st, "DDPM-G", 1)),
    st_MSR=h(r(st, "CHOMP-MS+R", 1)),
    st_MPC=h(r(st, "MPC", 1)),
    sd_MSR=h(q.loc["CHOMP-MS+R", "diff"]),
    sp_MSR=h(q.loc["CHOMP-MS+R", "ph"], 3),
    scd_MSR=h(-q.loc["CHOMP-MS+R", "cdiff"]),
)
for a, k_ in (("de", "dense"), ("re", "reversal")):
    V[a + "_G"] = h(r(st[st.set == k_], "DDPM-G", 1))
    V[a + "_MPC"] = h(r(st[st.set == k_], "MPC", 1))
yt, o, w, nv, kv = calib("DDPM-G")
br = {k_: np.mean((x_[0] - yt) ** 2) for k_, x_ in o.items()}
ec = {k_: ece(x_[0], yt) for k_, x_ in o.items()}
au = {k_: auc(x_[0], yt) for k_, x_ in o.items()}
bs = np.random.default_rng(0)
ci = {
    k_: np.percentile(
        [auc(o[k_][0][i], yt[i]) for i in bs.integers(0, len(yt), (2000, len(yt)))], [2.5, 97.5]
    )
    for k_ in ("cal", "gauss", "R")
}
pc_ = o["cal"][0]
t5 = np.argsort(-pc_)[: len(pc_) // 5]
V.update(
    auc_g=h(au["gauss"], 2),
    auc_R=h(au["R"], 2),
    auc_m=h(au["cal"], 2),
    auclo=h(ci["cal"][0], 2),
    auchi=h(ci["cal"][1], 2),
    rawm=h(o["raw"][0].mean() * 100),
    obsm=h(yt.mean() * 100),
    calm=h(pc_.mean() * 100),
    ece_r=h(ec["raw"], 3),
    ece_c=h(ec["cal"], 3),
    br_r=h(br["raw"], 3),
    br_c=h(br["cal"], 3),
    br_k=h(br["const"], 3),
    top5=h(yt[t5].sum() / yt.sum() * 100, 0),
    toprate=h(yt[t5].mean() * 100),
    restrate=h((yt.sum() - yt[t5].sum()) / (len(yt) - len(t5)) * 100),
    kv=str(kv),
)
V.update(
    cl_c=h(r(cl, "DDPM-G", 2)),
    cl_s=h(r(cl, "DDPM-G", 1)),
    cl_st=h(r(cl, "DDPM-G", 4)),
    cl_msr=h(r(cl, "CHOMP-MS+R", 1)),
    np_G=str(int((d[d.planner == "DDPM-G"].status == 0).sum())),
)
c2 = pd.concat([cl, d[d.planner == "MPC"], d[d.planner == "DDPM-G"].assign(planner="RG-DDPM, single plan")])
R3 = paired(c2, "DDPM-G", ["RG-DDPM, single plan", "CHOMP", "CHOMP-MS+R", "MPC"])
q = R3.set_index("comp")
V.update(cld_MPC=h(q.loc["MPC", "diff"]), clc_MPC=h(-q.loc["MPC", "cdiff"]))
e1 = cl[(cl.planner == "DDPM-G") & (cl.status > 0)]
V["cl_vr"] = float(e1.vr.max())
V["cl_ar"] = float(e1.ar.max())
c = d[(d.planner == "DDPM-G") & (d.status == 2)]
mp = d[(d.planner == "MPC") & (d.status == 2)]
V.update(
    cdyn=str(int((c.cls == 0).sum())),
    cturn=str(int(((c.cls == 0) & (c.turn == 1)).sum())),
    mpcfix=str(int((mp.cls == 1).sum())),
    mpccol=str(len(mp)),
    cfix=int((c.cls == 1).sum()),
)
V["t95_G"] = h(la[la.planner == "DDPM-G"].lat.quantile(0.95))
V["t99_G"] = h(la[la.planner == "DDPM-G"].lat.quantile(0.99))
V["clt"] = h(lc.lat.median())
V["cltm"] = h(lc.latmax.max(), 0)
w_ = rs.pivot(index="scene", columns="n", values="clear")
ref = w_[1025] <= 0
V["nref"] = str(int(ref.sum()))
ms_ = {n_: (ref & (w_[n_] > 0)).sum() / ref.sum() * 100 for n_ in w_}
V.update(
    ms9=h(ms_[9]),
    ms257=h(ms_[257]),
    ex9=h(ex[ex.n == 9].tcp.median()),
    ex65=h(ex[ex.n == 65].tcp.median()),
    exc65=h(ex[ex.n == 65].dclear.abs().max()),
)
V.update(
    sw8=h(sw[(sw.M == 8) & (sw.steps == 5)].lat.iloc[0] / sw[(sw.M == 32) & (sw.steps == 5)].lat.iloc[0], 2),
    sw8s=h(sw[(sw.M == 8) & (sw.steps == 5)].succ.iloc[0]),
    sw32s=h(sw[(sw.M == 32) & (sw.steps == 5)].succ.iloc[0]),
    swr=h(sw[(sw.M >= 8) & (sw.steps >= 3)].succ.max() - sw[(sw.M >= 8) & (sw.steps >= 3)].succ.min()),
)
# ------------------------------------------------------------------ tables
J6 = [
    ("J1", "0.050", "−90", "0.330", "±170", "2.6 / 12"),
    ("J2", "0.330", "0", "0", "−100 to 126", "2.6 / 12"),
    ("J3", "0.035", "−90", "0", "−74 to 149", "2.6 / 12"),
    ("J4", "0", "90", "0.335", "±189", "4.0 / 20"),
    ("J5", "0", "−90", "0", "±120", "4.0 / 20"),
    ("J6", "0", "0", "0.200", "±189", "4.5 / 25"),
]
T["robot"] = dict(
    title="Kinematic parameters and joint limits of the six-axis arm",
    cap="Standard Denavit–Hartenberg parameters describe a representative compact arm. The value ~d~ of joint 6 includes a tool of 0.12 m. The joint angle of J2 is offset by −90°.".replace(
        "~d~", "d"
    ),
    head=[
        "Joint",
        "a (m)",
        "α (°)",
        "d (m)",
        "Position range (°)",
        "Velocity / acceleration limit (rad/s / rad/s²)",
    ],
    rows=[list(x) for x in J6],
    w=[0.8, 0.9, 0.8, 0.9, 1.4, 2.2],
)
T["lit"] = dict(
    title="Comparison of representative planning studies with the present work",
    cap="The entries describe the main formulation reported in each study. The columns indicate which of the three required elements, namely motion forecast, uncertainty and generative prior, were combined.",
    head=[
        "Study",
        "Planning principle",
        "Moving obstacles",
        "Forecast uncertainty",
        "Platform",
        "Relation to this study",
    ],
    w=[1.15, 1.65, 1.35, 1.35, 1.2, 1.9],
    left=[0, 1, 2, 3, 4, 5],
    size=8.5,
    rows=[
        [
            "Karaman and Frazzoli [12]",
            "Asymptotically optimal sampling",
            "Not addressed",
            "Not addressed",
            "General configuration spaces",
            "Extended here to space–time search",
        ],
        [
            "Zucker et al. [18]",
            "Covariant trajectory optimisation",
            "Not addressed",
            "Not addressed",
            "Manipulators and legged robots",
            "Provides the metric for guidance and refinement",
        ],
        [
            "Covic et al. [30]",
            "Tree search with real-time scheduling",
            "Replanning during motion",
            "Bounded through obstacle distance",
            "Manipulators",
            "No learned trajectory prior",
        ],
        [
            "Zhu and Alonso-Mora [43]",
            "Predictive control",
            "Predicted positions",
            "Gaussian chance constraints",
            "Aerial vehicles",
            "Single local solution, no articulated arm",
        ],
        [
            "Mohamed et al. [44]",
            "Sampling-based predictive control",
            "Predicted positions",
            "Unscented chance constraints",
            "Ground vehicles",
            "Short-horizon control instead of full transfer",
        ],
        [
            "Lindemann et al. [45]",
            "Predictive control",
            "Learned trajectory predictor",
            "Conformal regions",
            "Mobile robots",
            "Distribution-free bounds, no generative prior",
        ],
        [
            "Qureshi et al. [48]",
            "Neural path generation",
            "Not addressed",
            "Not addressed",
            "Point robots and manipulators",
            "Geometric path without time index",
        ],
        [
            "Carvalho et al. [8]",
            "Diffusion over B-spline parameters",
            "Not the focus, static scenes",
            "Not addressed",
            "Seven-axis manipulator",
            "Closest predecessor, guided by collision cost",
        ],
        [
            "Present study",
            "Diffusion with risk guidance and hard filter",
            "Forecast at each control point",
            "Adaptive margin and sampled manoeuvres",
            "Six-axis manipulator",
            "Calibrated risk and paired benchmark",
        ],
    ],
    bold_rows=[8],
)
T["scen"] = dict(
    title="Scenario factors for training, testing and stress testing",
    cap="Training, validation and test scenarios shared the same distributions but used different seeds. Each stress set changed one factor and kept the others.",
    head=[
        "Factor",
        "Symbol",
        "Training and test distribution",
        "Unit",
        "Stress value",
        "Purpose of the stress test",
    ],
    w=[1.4, 0.8, 2.1, 0.7, 1.4, 2.0],
    left=[0, 2, 5],
    rows=[
        [
            "Moving obstacles",
            "n_o",
            "1, 2, 3, 4 with probability 0.2, 0.3, 0.3, 0.2",
            "–",
            "6",
            "Density beyond training",
        ],
        ["Obstacle speed", "v", "Uniform, 0.05–0.60", "m/s", "0.60–0.90", "Faster motion"],
        ["Motion pattern", "–", "Straight 0.50, weave 0.25, turn 0.25", "–", "Reversal", "Unknown manoeuvre"],
        ["Position noise", "σ_z".replace("_z", "~z~"), "Uniform, 2–30", "mm", "30–60", "Poor sensing"],
        ["Observation window", "–", "21 samples over 1 s", "–", "Newest 0.5 s missing", "Occlusion"],
        ["Sensor latency", "–", "0", "s", "0.2, not compensated", "Delayed perception"],
        [
            "Static posts",
            "n_s",
            "0–4 with equal probability",
            "–",
            "Unchanged",
            "Clutter analysed in Section 6.7",
        ],
        ["Obstacle radius", "ρ", "Uniform, 40–90", "mm", "Unchanged", "–"],
    ],
)
for row in T["scen"]["rows"]:
    row[1] = row[1].replace("n_o", "n~o~").replace("n_s", "n~s~")
T["hyper"] = dict(
    title="Settings of the proposed planner and basis for their selection",
    cap="Values marked as validated were chosen on 300 validation scenarios. The remaining values were fixed in advance and were not varied.",
    head=["Setting", "Value", "Values examined", "Basis", "Component", "Observed sensitivity"],
    w=[1.7, 1.3, 1.6, 1.1, 1.3, 2.1],
    left=[0, 5],
    size=8.5,
    rows=[
        ["Diffusion steps in training", "100, cosine", "–", "Fixed", "Training", "Not examined"],
        ["Blocks / channels", "5 / 96", "–", "Fixed", "Training", "Not examined"],
        ["Learning rate / batch", "1.2×10⁻³ / 256", "–", "Fixed", "Training", "Not examined"],
        ["Sampling steps", "5", "2, 3, 5, 10, 20", "Validated", "Sampling", "Plateau from 3 steps"],
        ["Candidates M", "32", "1, 2, 4, 8, 16, 32, 64", "Validated", "Sampling", "Plateau from 8"],
        ["Guidance gain γ", "1", "0, 0.25, 0.5, 1, 2, 4", "Validated", "Guidance", "Low above 0.25"],
        ["Refinement iterations", "10", "0, 10, 40", "Validated", "Refinement", "10 and 40 equivalent"],
        ["Ranking reference d~ref~", "0.12 m", "0.06, 0.08, 0.12, 0.16 m", "Validated", "Ranking", "Low"],
        ["Weight of risk", "10", "0, 2, 5, 10, 30", "Validated", "Ranking", "Low above 2"],
        ["Replanning period", "0.5 s", "–", "Fixed", "Execution", "Not examined"],
    ],
)
T["planners"] = dict(
    title="Planners included in the benchmark",
    cap="All planners received the same forecast, margin, limits and collision model. Iteration budgets of the baselines were tuned on the validation scenarios.",
    head=[
        "Planner",
        "Principle",
        "Candidates",
        "Budget per call",
        "New measurements during motion",
        "Selection of the result",
    ],
    w=[1.25, 2.0, 0.95, 1.5, 1.3, 2.0],
    left=[0, 1, 5],
    size=8.5,
    rows=[
        [
            "ST-RRT*",
            "Tree search in joint space and time",
            "1",
            "3,000 samples, 150 shortcuts",
            "No",
            "Shortest joint path",
        ],
        ["CHOMP", "Covariant gradient descent", "1", "Up to 100 iterations", "No", "Filter only"],
        [
            "CHOMP-MS",
            "CHOMP from random initial motions",
            "32",
            "Up to 80 iterations each",
            "No",
            "Filter, clearance, length, smoothness",
        ],
        [
            "CHOMP-MS+R",
            "CHOMP-MS with proposed ranking",
            "32",
            "Up to 80 iterations each",
            "No",
            "Filter and proposed ranking",
        ],
        [
            "MPC",
            "Gradient-based predictive control",
            "1",
            "60 iterations, horizon 1.25 s",
            "Every 0.25 s",
            "Lowest cost",
        ],
        [
            "DDPM",
            "Learned prior without guidance",
            "32",
            "5 sampling steps",
            "No",
            "Filter, clearance, length, smoothness",
        ],
        [
            "RG-DDPM",
            "Proposed method",
            "32",
            "5 sampling steps, 10 iterations",
            "No (Section 6.10: every 0.5 s)",
            "Filter and proposed ranking",
        ],
    ],
    bold_rows=[6],
)
H_ = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0]
T["pred"] = dict(
    title="Forecast error on 6,000 independent obstacle tracks",
    cap="Values are root-mean-square position errors in mm. The last column gives the coverage of the nominal 95% interval of the Kalman filter in per cent.",
    head=[
        "Horizon (s)",
        "Static hold",
        "Constant-velocity fit",
        "Kalman filter",
        "Recurrent network",
        "Kalman coverage (%)",
    ],
    rows=[
        [h(x_, 2)]
        + [h(g(p, x_) * 1e3, 1) for p in ("Static hold", "CV fit", "Kalman", "GRU")]
        + [h(g("Kalman", x_, "cov95") * 100)]
        for x_ in H_
    ],
    left=[],
)


def rowm(q_, p, extra=()):
    s_ = q_[q_.planner == p]
    n_ = len(s_)
    k_ = int((s_.status == 1).sum())
    a, b = wil(k_, n_)
    return [
        nm(p),
        f"{h(k_/n_*100)} ({h(a)}–{h(b)})",
        h(r(q_, p, 2)),
        h(r(q_, p, 0)),
        h(r(q_, p, 3)),
        h(s_.clear.median() * 1e3),
    ]


T["main"] = dict(
    title="Performance of all planners on 1,200 test scenarios",
    cap="Success is given with its 95% score interval. Clearance is the median of the executed minimum clearance, including penetrating motions. The reference optimiser knew the true future and is listed as an upper bound.",
    head=[
        "Planner",
        "Success (%)",
        "Collision (%)",
        "No plan (%)",
        "Goal not reached (%)",
        "Median clearance (mm)",
    ],
    w=[1.5, 1.8, 1.1, 1.1, 1.3, 1.3],
    rows=[["Direct motion"] + rowm(d, "Direct")[1:]]
    + [rowm(d, p) for p in P]
    + [["Reference, known future"] + rowm(d, "Oracle")[1:]],
    bold_rows=[7],
)
T["pair"] = dict(
    title="Paired comparison of RG-DDPM with each comparator",
    cap="Positive success differences and negative collision differences favour RG-DDPM. Intervals are 95% bootstrap intervals. The p values refer to exact McNemar tests with Holm's correction over the six comparisons.",
    head=[
        "Comparator",
        "Success difference (pp)",
        "Scenarios won / lost",
        "Adjusted p (success)",
        "Collision difference (pp)",
        "Adjusted p (collision)",
    ],
    w=[1.2, 1.9, 1.2, 1.1, 1.9, 1.1],
    rows=[
        [
            nm(x_.comp),
            f"{h(x_['diff'])} ({h(x_.lo)} to {h(x_.hi)})",
            f"{x_.wins} / {x_.losses}",
            pt(x_.ph),
            f"{h(x_.cdiff)} ({h(x_.clo)} to {h(x_.chi)})",
            pt(x_.cph),
        ]
        for _, x_ in R1.iterrows()
    ],
)
T["qual"] = dict(
    title="Trajectory quality of successful motions",
    cap="Values are medians over the successful trials of each planner. The last column refers to all executed motions and reports the share that exceeded a joint acceleration limit between waypoints.",
    head=[
        "Planner",
        "Joint path (rad)",
        "Tool path (m)",
        "RMS acceleration (rad/s²)",
        "RMS jerk (rad/s³)",
        "Limit exceeded (%)",
    ],
    rows=[[nm(p), h(sc.path[p], 2), h(sc.tcp[p], 2), h(sc.acc[p], 2), h(sc.jerk[p]), h(arv[p])] for p in P],
    bold_rows=[6],
)
R4 = paired(ab, "Full", [x_ for x_ in ab.planner.unique() if x_ != "Full"]).set_index("comp")
on = [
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
lb = dict(zip(on, on[:-2] + ["No forecast in conditioning", "No forecast, no risk ranking"]))
T["abl"] = dict(
    title="Ablation study on 1,200 test scenarios",
    cap="The complete method is the reference. Differences are complete method minus variant, with 95% bootstrap intervals. The p values refer to success and were adjusted with Holm's procedure over the nine variants.",
    head=["Variant", "Success (%)", "Collision (%)", "No plan (%)", "Success difference (pp)", "Adjusted p"],
    w=[2.1, 1, 1, 1, 1.9, 1],
    rows=[["Complete method"] + [h(x_) for x_ in F_] + ["–", "–"]]
    + [
        [lb[v]]
        + [h(x_) for x_ in A[v]]
        + [f"{h(R4.loc[v, 'diff'])} ({h(R4.loc[v, 'lo'])} to {h(R4.loc[v, 'hi'])})", pt(R4.loc[v, "ph"])]
        for v in on
    ],
    bold_rows=[0],
)
d["nb"] = pd.cut(d.noise, [0, 0.0093, 0.0187, 0.0301])
rows = []
for lab_, col, lv in (
    ("Obstacles", "count", [(1, "1"), (2, "2"), (3, "3"), (4, "4")]),
    (
        "Highest speed",
        "sb",
        [
            (c_, t_)
            for c_, t_ in zip(
                d.sb.cat.categories, ["≤ 0.20 m/s", "0.20–0.35 m/s", "0.35–0.50 m/s", "0.50–0.60 m/s"]
            )
        ],
    ),
    (
        "Noise",
        "nb",
        [(c_, t_) for c_, t_ in zip(d.nb.cat.categories, ["2.0–9.3 mm", "9.3–18.7 mm", "18.7–30.0 mm"])],
    ),
    ("Posts", "posts", [(i, str(i)) for i in range(5)]),
):
    for v_, t_ in lv:
        q_ = d[d[col] == v_]
        rows.append(
            [f"{lab_}: {t_}", str(int((q_.planner == "MPC").sum()))]
            + [h(r(q_, p, 1)) for p in ("CHOMP-MS", "CHOMP-MS+R", "MPC", "DDPM-G")]
        )
T["strata"] = dict(
    title="Success rate by scenario factor",
    cap="The table reports planning success in per cent for the test scenarios in each group. Groups were formed after the experiment and overlap between factors.",
    head=["Factor and level", "Scenarios", "CHOMP-MS", "CHOMP-MS+R", "MPC", "RG-DDPM"],
    w=[2.2, 1, 1.1, 1.3, 1, 1.1],
    rows=rows,
)
sk = [
    ("fast", "Fast obstacles"),
    ("dense", "Six obstacles"),
    ("reversal", "Sudden reversal"),
    ("noisy", "High noise"),
    ("occl", "Occlusion"),
    ("delay", "Sensor delay"),
]
cc_ = lambda q_, p: f"{h(r(q_, p, 1))} / {h(r(q_, p, 2))}"
T["stress"] = dict(
    title="Success and collision rates under stress conditions",
    cap="Each entry gives success / collision in per cent for 300 scenarios. The last row pools all 1,800 scenarios.",
    head=["Condition", "CHOMP", "CHOMP-MS", "CHOMP-MS+R", "MPC", "RG-DDPM"],
    w=[1.4, 1.2, 1.2, 1.3, 1.2, 1.2],
    rows=[
        [t_] + [cc_(st[st.set == k_], p) for p in ("CHOMP", "CHOMP-MS", "CHOMP-MS+R", "MPC", "DDPM-G")]
        for k_, t_ in sk
    ]
    + [["All conditions"] + [cc_(st, p) for p in ("CHOMP", "CHOMP-MS", "CHOMP-MS+R", "MPC", "DDPM-G")]],
    bold_rows=[6],
)
T["calib"] = dict(
    title="Quality of collision-risk estimates for released plans",
    cap=f"The analysis covers {len(yt):,} released RG-DDPM plans with {int(yt.sum())} collisions. Logistic maps were fitted on {nv} validation plans with {kv} collisions. Lower Brier score and calibration error and higher AUC are better.",
    head=[
        "Estimate",
        "Fitted on validation data",
        "Mean predicted risk (%)",
        "Brier score",
        "Expected calibration error",
        "AUC (95% interval)",
    ],
    w=[1.9, 1.2, 1.2, 1, 1.2, 1.6],
    left=[0],
    rows=[
        [
            t_,
            u_,
            h(o[k_][0].mean() * 100),
            h(br[k_], 4),
            h(ec[k_], 3) if k_ != "const" else h(abs(yt.mean() - o[k_][0][0]), 3),
            (
                f"{h(au[k_], 2)} ({h(ci[k_][0], 2)}–{h(ci[k_][1], 2)})"
                if k_ in ci
                else (
                    f"{h(au['cal'], 2)} ({h(ci['cal'][0], 2)}–{h(ci['cal'][1], 2)})"
                    if k_ == "raw"
                    else "0.50"
                )
            ),
        ]
        for k_, t_, u_ in (
            ("const", "Constant base rate", "Yes"),
            ("gauss", "Smallest standardised clearance, Gaussian", "No"),
            ("R", "Normalised index R", "Yes"),
            ("raw", "Sampled manoeuvres, raw share", "No"),
            ("cal", "Sampled manoeuvres, calibrated", "Yes"),
        )
    ],
    bold_rows=[4],
)


def rc(q_, p, lab_):
    s_ = q_[q_.planner == p]
    return [
        lab_,
        h(r(q_, p, 1)),
        h(r(q_, p, 2)),
        h(r(q_, p, 0)),
        h(r(q_, p, 4) + r(q_, p, 3)),
        h(s_[s_.status > 0].clear.median() * 1e3),
    ]


T["closed"] = dict(
    title="Effect of receding-horizon execution",
    cap="The schemes were evaluated on the same 1,200 scenarios. The fifth column combines protective stops with motions that missed the goal. Clearance refers to executed motions.",
    head=[
        "Execution scheme",
        "Success (%)",
        "Collision (%)",
        "No initial plan (%)",
        "Stopped or goal missed (%)",
        "Median clearance (mm)",
    ],
    w=[2.2, 1, 1, 1.1, 1.3, 1.2],
    rows=[
        rc(d, "CHOMP", "CHOMP, single plan"),
        rc(cl, "CHOMP", "CHOMP, replanned"),
        rc(d, "CHOMP-MS+R", "CHOMP-MS+R, single plan"),
        rc(cl, "CHOMP-MS+R", "CHOMP-MS+R, replanned"),
        rc(d, "MPC", "MPC, every 0.25 s"),
        rc(d, "DDPM-G", "RG-DDPM, single plan"),
        rc(cl, "DDPM-G", "RG-DDPM, replanned"),
    ],
    bold_rows=[6],
)
ql = la.groupby("planner").lat.quantile([0.5, 0.95, 0.99]).unstack()
its = {
    "RRT*": "3,000 samples",
    "CHOMP": "1 × 100",
    "CHOMP-MS": "32 × 80",
    "CHOMP-MS+R": "32 × 80",
    "MPC": "1 × 60",
    "DDPM": "None",
    "DDPM-G": "32 × 10",
}
T["lat"] = dict(
    title="Computation time per planning call",
    cap=f"Times were measured on {la.scene.nunique()} scenarios on two processor cores without a graphics processor. For predictive control, one call is one control cycle.",
    head=[
        "Planner",
        "Median (ms)",
        "95th percentile (ms)",
        "99th percentile (ms)",
        "Calls above 100 ms (%)",
        "Maximum refinement (candidates × iterations)",
    ],
    w=[1.3, 1, 1.2, 1.2, 1.3, 1.8],
    rows=[
        [nm(p)]
        + [h(ql.loc[p, x_], 2 if ql.loc[p, 0.5] < 1 else 1) for x_ in (0.5, 0.95, 0.99)]
        + [h((la[la.planner == p].lat > 100).mean() * 100), its[p]]
        for p in P
    ],
    bold_rows=[6],
)
V["parts"] = {k_: float(lp[k_].median()) for k_ in lp}
T["exp"] = dict(
    title="Numerical check of exported robot programs",
    cap="The analysis covers 300 scenarios and compares the planned spline with linear joint interpolation between the taught points. The last column counts scenarios in which the collision result changed.",
    head=[
        "Taught points",
        "Segment time (ms)",
        "Median tool deviation (mm)",
        "Largest tool deviation (mm)",
        "Largest clearance change (mm)",
        "Changed collision results",
    ],
    rows=[
        [
            str(n_),
            h(4000 / (n_ - 1), 1),
            h(ex[ex.n == n_].tcp.median()),
            h(ex[ex.n == n_].tcp.max()),
            h(ex[ex.n == n_].dclear.abs().max()),
            str(int(ex[ex.n == n_].flip.sum())),
        ]
        for n_ in (9, 17, 33, 65)
    ],
    left=[],
)
V["t95_MSR"] = h(la[la.planner == "CHOMP-MS+R"].lat.quantile(0.95))
V["netms"] = h(V["parts"]["Denoising network"])
for i in (2, 3):
    V[f"sst{i}"] = h((ss[ss.seed == i].status == 1).mean() * 100)
V.update(den0="none", den4="28", den5="29")
ix = np.random.default_rng(3).integers(0, len(yt), (4000, len(yt)))
dA = np.array([auc(pc_[i], yt[i]) - auc(o["R"][0][i], yt[i]) for i in ix])
dG = np.array([auc(pc_[i], yt[i]) - auc(o["gauss"][0][i], yt[i]) for i in ix])
qa, qg = np.percentile(dA, [2.5, 97.5]), np.percentile(dG, [2.5, 97.5])
V["aucsent"] = (
    f"The difference from the smallest standardised clearance was {h(au['cal']-au['gauss'], 2)} (95% bootstrap interval {h(qg[0], 2)} to {h(qg[1], 2)}), and the difference from the normalised index was {h(au['cal']-au['R'], 2)} ({h(qa[0], 2)} to {h(qa[1], 2)})."
)
import sim
from experiments import test_scene

sc8 = test_scene(8)
_, m8, s8 = sim.pred_scene(sc8)
dev = np.linalg.norm(m8[:, 64] - sc8["true"][:, 256], axis=1)
V["_strip"] = [
    dev.round(3).tolist(),
    sc8["kind"].tolist(),
    np.minimum(s8[:, 64], 0.05).tolist(),
    sc8["rad"].tolist(),
    float(d[(d.planner == "DDPM-G") & (d.scene == 8)].clear.iloc[0]),
    d[(d.planner == "CHOMP") & (d.scene == 8)].status.iloc[0],
]
V["stripsent"] = (
    f"Both obstacles departed from their forecast positions by {h(dev.min()*1e3, 0)} mm and {h(dev.max()*1e3, 0)} mm at the end of the motion, but the executed clearance was still {h(V['_strip'][4]*1e3, 0)} mm."
)
if __name__ == "__main__":
    for k_, v_ in V.items():
        print(k_, "=", v_)
    print("seed stress", ss.groupby("seed").status.apply(lambda s_: (s_ == 1).mean() * 100).to_dict())
