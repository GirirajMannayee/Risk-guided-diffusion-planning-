"""Loads the raw results and provides the risk-calibration helpers."""

from analysis import *
from scipy.optimize import minimize

P = ["RRT*", "CHOMP", "CHOMP-MS", "CHOMP-MS+R", "MPC", "DDPM", "DDPM-G"]
pd.set_option("display.width", 250)
d = pd.read_csv("data/raw/trials_main.csv")
st = pd.read_csv("data/raw/trials_stress.csv")
cl = pd.read_csv("data/raw/trials_closed.csv")
ab = pd.read_csv("data/raw/trials_ablation.csv")
va = pd.read_csv("data/raw/trials_val.csv")
st["sid"] = st.scene
st["scene"] = st.set.map({k: i for i, k in enumerate(st.set.unique())}).astype(int) * 1000 + st.scene


def lg(x, y):
    f = lambda w: np.mean(np.logaddexp(0, w[0] + w[1] * x) - y * (w[0] + w[1] * x))
    return minimize(f, [-2, 1], method="BFGS").x


def auc(p, y):
    r = pd.Series(p).rank().values
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def ece(p, y, k=6):
    q = np.unique(np.quantile(p, np.linspace(0, 1, k + 1)))
    b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, len(q) - 2)
    return sum((b == j).mean() * abs(p[b == j].mean() - y[b == j].mean()) for j in range(len(q) - 1))


def calib(p):
    v = va[(va.planner == p) & (va.status > 0)]
    t = d[(d.planner == p) & (d.status > 0)]
    yv = (v.status == 2).values * 1.0
    yt = (t.status == 2).values * 1.0
    o = {}
    for nm, x in (("raw", t.pmc.values), ("gauss", t.pmax.values)):
        o[nm] = (x,)
    w = lg(v.pmc.values, yv)
    o["cal"] = (1 / (1 + np.exp(-(w[0] + w[1] * t.pmc.values))),)
    wR = lg(np.log(v.R.values + 1e-4), yv)
    o["R"] = (1 / (1 + np.exp(-(wR[0] + wR[1] * np.log(t.R.values + 1e-4)))),)
    o["const"] = (np.full(len(yt), yv.mean()),)
    return yt, o, w, len(v), int(yv.sum())
