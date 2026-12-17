"""Write scenarios, obstacle motion, trajectories, training history and the plotted values of the figures as CSV.

python scripts/export_data_pack.py --out reproduced/data
"""
import _path  # noqa: F401
import argparse
import os
import pickle

import numpy as np
import pandas as pd
from scipy import stats

import sim
from analysis import paired
from experiments import Planner, feats, make_sets, run_open
from extras import replan_all
from stats_all import calib

J = [f"J{j}" for j in range(1, 7)]
KIND = {0: "constant velocity", 1: "weave", 2: "turn", 3: "reversal"}
NAME = {"RRT*": "ST-RRT*", "DDPM-G": "RG-DDPM"}
PL = ["RRT*", "CHOMP", "CHOMP-MS", "CHOMP-MS+R", "MPC", "DDPM", "DDPM-G"]
nm = lambda p: NAME.get(p, p)
raw = lambda f: pd.read_csv(f"data/raw/{f}.csv")


def scenarios(S):
    a, b, c = [], [], []
    for k, v in S.items():
        for i, s in enumerate(v):
            a.append(
                dict(set=k, scene=i, obstacles=len(s["rad"]), posts=len(s["stat"]), noise_m=s["sigma"], direct_clearance_m=s["direct"])
                | {f"start_{j}_rad": x for j, x in zip(J, s["qs"])}
                | {f"goal_{j}_rad": x for j, x in zip(J, s["qg"])}
            )
            for o in range(len(s["rad"])):
                p0, p1 = s["true"][o][0], s["true"][o][-1]
                b.append(
                    dict(set=k, scene=i, obstacle=o, radius_m=s["rad"][o], speed_m_s=s["speed"][o], motion=KIND[int(s["kind"][o])])
                    | {f"{n}_start_m": x for n, x in zip("xyz", p0)}
                    | {f"{n}_end_m": x for n, x in zip("xyz", p1)}
                )
            c += [dict(set=k, scene=i, post=j, x_m=q[0], y_m=q[1], height_m=q[2], radius_m=q[3]) for j, q in enumerate(s["stat"])]
    return pd.DataFrame(a), pd.DataFrame(b), pd.DataFrame(c)


def motion_arrays(S):
    """per obstacle: true position at the 65 planning times and the 21 noisy observations before the start"""
    ids = [(k, i, o) for k, v in S.items() for i, s in enumerate(v) for o in range(len(s["rad"]))]
    return dict(
        set=np.array([x[0] for x in ids]),
        scene=np.array([x[1] for x in ids], np.int16),
        obstacle=np.array([x[2] for x in ids], np.int8),
        true_position_m=np.array([S[k][i]["true"][o][::4] for k, i, o in ids], np.float32),
        observed_position_m=np.array([S[k][i]["hist"][o] for k, i, o in ids], np.float32),
        time_s=sim.TW,
        observation_time_s=sim.HT,
    )


def control_points(P):
    r = []
    for i, p in enumerate(P):
        if p is not None:
            r += [[i, k, *q] for k, q in enumerate(np.asarray(p).reshape(16, 6))]
    return pd.DataFrame(r, columns=["scene", "control_point"] + [f"{j}_rad" for j in J])


def waypoints(tr):
    r = []
    for (i, p), Q in sorted(tr.items(), key=lambda x: (x[0][0], x[0][1])):
        if Q is not None:
            r += [[i, nm(p), k, sim.TW[k], *q, *sim.fkp(q)[4]] for k, q in enumerate(Q)]
    return pd.DataFrame(r, columns=["scene", "planner", "waypoint", "time_s"] + [f"{j}_rad" for j in J] + ["tcp_x_m", "tcp_y_m", "tcp_z_m"])


def training_history():
    r = []
    for f, n in (("ddpm_s1", "Seed 1"), ("ddpm_s2", "Seed 2"), ("ddpm_s3", "Seed 3"), ("ddpm_static", "Static conditioning")):
        h = pd.DataFrame(pickle.load(open(f"models/{f}.pkl", "rb"))["hist"], columns=["iteration", "training_loss", "validation_loss", "elapsed_s"])
        h.insert(0, "network", n)
        r.append(h.astype({"iteration": int}))
    return pd.concat(r)


def figure_data(test, tr, hist, pl):
    """values drawn in the figures, one table per panel"""
    d, st, cl, la = raw("trials_main"), raw("trials_stress"), raw("trials_closed"), raw("latency")
    share = lambda q, p, s: (q[q.planner == p].status == s).mean() * 100
    F = {}
    q = d[d.planner == "Direct"]
    F["Fig_04"] = pd.DataFrame(dict(scene=q.scene, highest_obstacle_speed_m_s=q.speed, direct_motion_clearance_mm=q.clear * 1e3, obstacles=q["count"]))
    F["Fig_05a"] = hist.pivot(index="iteration", columns="network", values="training_loss").reset_index()
    F["Fig_05b"] = hist.pivot(index="iteration", columns="network", values="validation_loss").reset_index()
    sc = test[8]
    s, m, sd = sim.pred_scene(sc)
    T = []
    P = pl.sample(s, sc["qs"], sc["qg"], feats(sc, m, sd), 32, 5, 1.0, rng=np.random.default_rng(8), trace=T)
    r = []
    for k, PP in enumerate(T + [sim.descend(s, P, 10)]):
        ok = sim.feas(sim.metrics(s, PP))
        for c, p in enumerate(PP):
            x = np.array([sim.fkp(a)[4] for a in sim.B @ p.reshape(16, 6)])
            r += [["refined" if k == len(T) else f"step {k + 1}", c, int(ok[c]), w, *x[w, :2]] for w in range(65)]
    F["Fig_06"] = pd.DataFrame(r, columns=["stage", "candidate", "feasible", "waypoint", "tool_x_m", "tool_y_m"])
    p = raw("predictors")
    F["Fig_07a"] = p[p.group == "all"].assign(rmse_mm=p.rmse * 1e3, lower_mm=p.lo * 1e3, upper_mm=p.hi * 1e3)[["pred", "h", "rmse_mm", "lower_mm", "upper_mm"]].rename(columns=dict(pred="predictor", h="horizon_s"))
    F["Fig_07b"] = p[(p.pred == "Kalman") & (p.group != "all")].assign(coverage_percent=p.cov95 * 100)[["group", "h", "coverage_percent"]].rename(columns=dict(group="motion", h="horizon_s"))
    F["Fig_08"] = pd.DataFrame([dict(planner=nm(p), success=share(d, p, 1), collision=share(d, p, 2), no_plan=share(d, p, 0), goal_not_reached=share(d, p, 3)) for p in PL])
    Q = tr[(8, "DDPM-G")]
    F["Fig_09_tool_path"] = pd.DataFrame(np.c_[sim.TW, [sim.fkp(a)[4] for a in Q]], columns=["time_s", "tool_x_m", "tool_y_m", "tool_z_m"])
    F["Fig_09_obstacles"] = pd.concat(
        [pd.DataFrame(np.c_[np.full(65, o), sim.TW, sc["true"][o][::4], m[o], sd[o]], columns=["obstacle", "time_s", "true_x_m", "true_y_m", "true_z_m", "forecast_x_m", "forecast_y_m", "forecast_z_m", "forecast_sd_m"]) for o in range(len(sc["rad"]))]
    )
    R = paired(d, "DDPM-G", PL[:-1])
    F["Fig_10"] = pd.DataFrame(
        dict(comparator=R.comp.map(nm), success_difference_pp=R["diff"], success_lower=R.lo, success_upper=R.hi, success_p_holm=R.ph, collision_difference_pp=R.cdiff, collision_lower=R.clo, collision_upper=R.chi, collision_p_holm=R.cph)
    )
    xs = np.linspace(-130, 220, 351)
    K = {"clearance_mm": xs}
    for p in PL:
        K[nm(p)] = stats.gaussian_kde(d[(d.planner == p) & (d.status > 0)].clear.dropna() * 1e3, 0.16)(xs)
    F["Fig_11_density"] = pd.DataFrame(K)
    r = []
    for p in ("RRT*", "CHOMP-MS", "DDPM-G"):
        Q, h = tr[(3, p)], sim.TW[1]
        v, c = np.gradient(Q, h, axis=0), np.array([sim.wpc(sim.true_scene(test[3]), Q[k], k)[1] for k in range(65)]) * 1e3
        a = np.r_[np.nan, (np.abs(np.diff(Q, 2, axis=0) / h / h) / sim.AMAX).max(1) * 100, np.nan]
        r += [[nm(p), sim.TW[k], *np.degrees(Q[k, :3]), *v[k, :3], c[k, 0], min(c[k, 2], c[k, 3]), a[k]] for k in range(65)]
    F["Fig_12"] = pd.DataFrame(r, columns=["planner", "time_s", "J1_deg", "J2_deg", "J3_deg", "J1_rad_s", "J2_rad_s", "J3_rad_s", "obstacle_clearance_mm", "table_self_clearance_mm", "peak_acceleration_percent_of_limit"])
    r = []
    for n, g in raw("prior_value").groupby("init", sort=False):
        g = g.pivot(index="scene", columns="it", values="feas") * 100
        ci = np.percentile(g.values[np.random.default_rng(0).integers(0, len(g), (2000, len(g)))].mean(1), [2.5, 97.5], axis=0)
        r.append(pd.DataFrame(dict(initialisation=n, refinement_iterations=g.columns, feasible_percent=g.mean().values, lower=ci[0], upper=ci[1])))
    F["Fig_13"] = pd.concat(r)
    F["Fig_14"] = raw("sweep_val")[["M", "steps", "succ", "lat"]].rename(columns=dict(M="candidates", steps="sampling_steps", succ="success_percent", lat="median_time_ms"))
    ab = raw("trials_ablation")
    F["Fig_15"] = pd.DataFrame([dict(variant=v, success_percent=share(ab, v, 1), collision_percent=share(ab, v, 2)) for v in ab.planner.unique()])
    lab = ["up to 0.20", "0.20-0.35", "0.35-0.50", "0.50-0.60"]
    d["speed_class"] = pd.cut(d.speed, [0, 0.2, 0.35, 0.5, 0.601], labels=lab)
    g = d.assign(ok=(d.status == 1) * 100.0).groupby(["count", "speed_class", "planner"], observed=True)["ok"].agg(["mean", "size"]).unstack()
    F["Fig_16"] = pd.DataFrame({"scenarios": g[("size", "DDPM-G")], "RG-DDPM_success_percent": g[("mean", "DDPM-G")], "CHOMP-MS_success_percent": g[("mean", "CHOMP-MS")]}).reset_index().rename(columns=dict(count="obstacles", speed_class="speed_class_m_s"))
    F["Fig_16"]["difference_pp"] = F["Fig_16"]["RG-DDPM_success_percent"] - F["Fig_16"]["CHOMP-MS_success_percent"]
    import statsmodels.api as sm

    q = d[d.planner == "DDPM-G"]
    b = sm.Logit((q.status != 1) * 1.0, sm.add_constant(q[["speed", "count"]].assign(x=q.speed * q["count"]))).fit(disp=0).params.values
    S, C = [a.ravel() for a in np.meshgrid(np.linspace(0.1, 0.6, 26), np.linspace(1, 4, 13))]
    F["Fig_17_surface"] = pd.DataFrame(dict(speed_m_s=S, obstacles=C, failure_probability_percent=100 / (1 + np.exp(-(b[0] + b[1] * S + b[2] * C + b[3] * S * C)))))
    g = q.assign(f=(q.status != 1) * 100.0).groupby(["speed_class", "count"], observed=True).agg(mean_speed_m_s=("speed", "mean"), failure_percent=("f", "mean"), scenarios=("f", "size")).reset_index()
    F["Fig_17_points"] = g[g.scenarios >= 10].rename(columns=dict(count="obstacles"))
    F["Fig_18"] = pd.DataFrame([dict(condition=s) | {nm(p): share(st[st.set == s], p, 1) for p in ("CHOMP", "CHOMP-MS", "CHOMP-MS+R", "MPC", "DDPM-G")} for s in st.set.unique()])
    y, o, *_ = calib("DDPM-G")
    r = []
    for n, v in (("Sampled share, uncalibrated", o["raw"][0]), ("Calibrated probability", o["cal"][0])):
        e = np.unique(np.quantile(v, np.linspace(0, 1, 7)))
        ix = np.clip(np.searchsorted(e, v, side="right") - 1, 0, len(e) - 2)
        for j in range(len(e) - 1):
            k, c = y[ix == j].sum(), (ix == j).sum()
            if c >= 20:
                lo, hi = stats.beta.ppf([0.025, 0.975], [k if k else 1e-9, k + 1], [c - k + 1, c - k if c > k else 1e-9])
                r.append(dict(risk=n, trials=c, collisions=int(k), predicted_percent=v[ix == j].mean() * 100, observed_percent=k / c * 100, lower=lo * 100, upper=hi * 100))
    F["Fig_19a"] = pd.DataFrame(r)
    i = np.argsort(-o["cal"][0])
    F["Fig_19b"] = pd.DataFrame(dict(false_positive_percent=np.r_[0, np.cumsum(1 - y[i]) / (1 - y).sum() * 100], true_positive_percent=np.r_[0, np.cumsum(y[i]) / y.sum() * 100]))
    r = [dict(planner=nm(p), execution=n, success_percent=share(q, p, 1), collision_percent=share(q, p, 2)) for p in ("CHOMP", "CHOMP-MS+R", "DDPM-G") for n, q in (("single plan", d), ("replanned", cl))]
    F["Fig_20ab"] = pd.DataFrame(r + [dict(planner="MPC", execution="closed loop", success_percent=share(d, "MPC", 1), collision_percent=share(d, "MPC", 2))])
    r = []
    for p in ("CHOMP", "CHOMP-MS+R", "DDPM-G", "MPC"):
        q = d if p == "MPC" else cl
        r.append([nm(p), *np.percentile(q[(q.planner == p) & (q.status > 0)].clear.dropna() * 1e3, [5, 25, 50, 75, 95])])
    F["Fig_20c"] = pd.DataFrame(r, columns=["planner", "p05_mm", "q25_mm", "median_mm", "q75_mm", "p95_mm"])
    from make_figures import failure_causes

    F["Fig_21"] = failure_causes(d).assign(planner=lambda x: x.planner.map(nm)).rename(columns=dict(n="failures"))
    F["Fig_22"] = pd.DataFrame({"share_percent": np.arange(1, 201) / 2} | {f"{nm(p)}_ms": np.sort(la[la.planner == p].lat.values) for p in PL})
    F["Fig_23"] = pd.DataFrame([dict(planner=nm(p), median_time_ms=q.lat.median(), success_percent=(q.status == 1).mean() * 100, median_rms_acceleration_rad_s2=q.acc.median()) for p in PL for q in [d[d.planner == p]]])
    e = raw("export").groupby("n").tcp
    F["Fig_24a"] = pd.DataFrame({k: e.quantile(v) for k, v in dict(p05_mm=0.05, q25_mm=0.25, median_mm=0.5, q75_mm=0.75, p95_mm=0.95, max_mm=1.0).items()}).reset_index().rename(columns=dict(n="taught_points"))
    c = raw("resolution").pivot(index="scene", columns="n", values="clear")
    hit = c[c[1025] <= 0]
    F["Fig_24b"] = pd.DataFrame(dict(checks_per_trajectory=c.columns, collisions_at_1025_checks=len(hit), missed=(hit > 0).sum().values, missed_percent=(hit > 0).mean().values * 100))
    return F


def write(out, S, P, tr, pl):
    for q in ("scenarios", "trajectories", "derived", "figure_source"):
        os.makedirs(f"{out}/{q}", exist_ok=True)
    w = lambda t, f, n=6: t.to_csv(f"{out}/{f}.csv", index=False, float_format=f"%.{n}g")
    for t, f in zip(scenarios(S), ("scenarios", "obstacles", "posts")):
        w(t, f"scenarios/{f}", 8)
    np.savez_compressed(f"{out}/scenarios/obstacle_motion.npz", **motion_arrays(S))
    w(control_points(P), "trajectories/rgddpm_control_points", 8)
    w(waypoints(tr), "trajectories/example_waypoints")
    h = training_history()
    w(h, "derived/training_history")
    for k, t in figure_data(S["test"], tr, h, pl).items():
        w(t, f"figure_source/{k}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="reproduced/data")
    out = a.parse_args().out
    S, pl = make_sets(), Planner("models/ddpm_s1.pkl")
    names = ["Direct", "RRT*", "CHOMP", "CHOMP-MS", "CHOMP-MS+R", "MPC", "DDPM", "DDPM-G", "Oracle"]
    tr = run_open(S["test"][:80], names, pl, save=set(range(80)), prof=False)[1]
    write(out, S, replan_all(S["test"], pl), tr, pl)
    print("data written to", out)
