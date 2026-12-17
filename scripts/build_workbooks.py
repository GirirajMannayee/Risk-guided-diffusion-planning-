"""Build the Excel workbooks from the CSV files in data and tables.

RG-DDPM_complete_data.xlsx      every trial, scenario and derived table, with summaries as live formulas
RG-DDPM_figure_source_data.xlsx plotted values, one sheet per figure panel
RG-DDPM_tables.xlsx             the 16 tables of the manuscript
"""
import _path  # noqa: F401
import argparse
import os

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter as L
from openpyxl.worksheet.formula import ArrayFormula

NAME = {"RRT*": "ST-RRT*", "DDPM-G": "RG-DDPM", "Direct": "Direct motion", "Full": "Complete method"}
OUTCOME = {0: "no plan", 1: "success", 2: "collision", 3: "goal not reached", 4: "protective stop"}
CLS = {-1: "", 0: "moving obstacle", 1: "post", 2: "table", 3: "arm itself"}
HEAD, GREY = PatternFill("solid", fgColor="1F3864"), PatternFill("solid", fgColor="D9E2F3")
LINE = Side(style="thin", color="999999")

# CSV column: (heading in the workbook, meaning, unit)
COLS = dict(
    scene=("Scenario", "Index of the scenario within its set; the same index means the same scenario for every planner", "–"),
    planner=("Planner", "Planning method or variant. CSV names RRT* and DDPM-G are ST-RRT* and RG-DDPM in the text", "–"),
    lat=("Time (ms)", "Computation time per plan; for MPC the mean per control cycle", "ms"),
    status=("Status code", "0 no plan, 1 success, 2 collision, 3 goal not reached, 4 protective stop", "–"),
    outcome=("Outcome", "Text form of the status code (workbook only)", "–"),
    clear=("Minimum clearance (m)", "Smallest distance during execution over 257 checks; negative values are penetration", "m"),
    cls=("Closest body code", "Body that gave the minimum clearance: 0 moving obstacle, 1 post, 2 table, 3 arm itself, -1 no motion", "–"),
    tcol=("Collision time (s)", "Time of the first contact, empty without collision", "s"),
    path=("Joint path (rad)", "Length of the joint path", "rad"),
    tcp=("Tool path (m)", "Length of the path of the tool centre point", "m"),
    acc=("RMS acceleration (rad/s²)", "Root mean square of the joint acceleration vector", "rad/s²"),
    jerk=("RMS jerk (rad/s³)", "Root mean square of the joint jerk vector", "rad/s³"),
    vr=("Velocity ratio", "Highest joint velocity divided by its limit", "–"),
    ar=("Acceleration ratio", "Highest joint acceleration divided by its limit", "–"),
    gerr=("Goal error (rad)", "Largest joint error at the end of the motion", "rad"),
    count=("Moving obstacles", "Number of moving obstacles", "–"),
    posts=("Posts", "Number of static posts", "–"),
    speed=("Highest obstacle speed (m/s)", "Nominal speed of the fastest obstacle", "m/s"),
    noise=("Measurement noise (m)", "Standard deviation of the position measurement", "m"),
    turn=("Manoeuvre present", "1 if at least one obstacle leaves its straight path", "–"),
    direct=("Direct-motion clearance (m)", "Minimum clearance of the direct minimum-jerk motion, a measure of difficulty", "m"),
    R=("Smooth risk index", "Mean logistic risk along the path from clearance and forecast uncertainty", "–"),
    zmin=("Smallest normalised clearance", "Smallest clearance divided by forecast standard deviation", "–"),
    pmax=("Gaussian collision probability", "Collision probability from the smallest normalised clearance", "–"),
    dmin=("Forecast clearance (m)", "Minimum clearance to the forecast obstacles", "m"),
    perr=("Largest forecast error (m)", "Largest error of the obstacle forecast over the horizon", "m"),
    pmc=("Sampled collision risk", "Share of 256 sampled obstacle futures that collide with the plan", "–"),
    psoft=("Sampled soft risk", "Smooth form of the sampled risk used for ranking", "–"),
    set=("Set", "Scenario set: test, val, or a stress condition (fast, dense, reversal, noisy, occl, delay)", "–"),
    seed=("Training seed", "Seed of the trained network", "–"),
    nrep=("Replans", "Number of accepted replans during one motion", "–"),
    latmax=("Longest replan (ms)", "Longest computation time of one replan", "ms"),
)
EXTRA = [
    ("predictors", "pred, group", "Forecast method and motion class", "–"),
    ("predictors", "h", "Forecast horizon", "s"),
    ("predictors", "n", "Number of simulated tracks", "–"),
    ("predictors", "rmse, mae, p95, lo, hi", "Position error: root mean square, mean, 95th percentile, and bootstrap limits of the first", "m"),
    ("predictors", "cov95, sd", "Coverage of the nominal 95% interval and mean forecast standard deviation", "–, m"),
    ("prior_value", "init, it", "Source of the initial trajectories and number of refinement iterations", "–"),
    ("prior_value", "feas, found, cost", "Share of feasible candidates, 1 if any candidate is feasible, ranking cost of the choice", "–"),
    ("resolution", "n, clear, us", "Collision checks per trajectory, resulting minimum clearance, time of the check", "–, m, µs"),
    ("export", "n, tcp, rnd, dclear, flip", "Taught points, largest tool deviation, rounding error, change of clearance, 1 if the collision verdict changed", "–, mm, deg, mm, –"),
    ("sweep_*", "M, steps, wp, dref, cfg", "Candidates, sampling steps, risk weight, reference distance of the ranking, baseline setting", "–"),
    ("sweep_risk", "pl", "Planner; CHOMP-MS stands for CHOMP-MS+R where the risk weight is above zero", "–"),
    ("sweep_*", "succ, coll, noplan, goal, stop", "Shares of the outcomes", "%"),
    ("sweep_*", "clear, path, acc, lat", "Median clearance, mean joint path, mean RMS acceleration, median time", "mm, rad, rad/s², ms"),
    ("paired_*", "comp", "Comparator; the reference is RG-DDPM", "–"),
    ("paired_*", "diff, lo, hi", "Difference of the success rates with 95% bootstrap limits", "pp"),
    ("paired_*", "wins, losses, p, ph", "Scenarios solved by only one of the two planners, exact sign test, value after Holm's correction", "–"),
    ("paired_*", "cdiff, clo, chi, cb, ca, cp, cph", "The same quantities for collisions", "pp, –"),
]
SHEETS = [  # sheet, csv, description
    ("Main", "raw/trials_main", "Main benchmark: 1,200 test scenarios, nine planners"),
    ("Ablation", "raw/trials_ablation", "Ten variants of RG-DDPM on the test scenarios"),
    ("Stress", "raw/trials_stress", "Six stress conditions with 300 scenarios each"),
    ("Receding_horizon", "raw/trials_closed", "Replanning every 0.5 s on the test scenarios"),
    ("Seeds", "raw/trials_seeds", "Three training seeds on the test scenarios"),
    ("Seeds_stress", "raw/trials_seeds_stress", "Training seeds 2 and 3 under stress"),
    ("GRU_forecast", "raw/trials_gru", "RG-DDPM with the recurrent predictor"),
    ("Validation", "raw/trials_val", "Validation scenarios, used for settings and calibration"),
    ("Latency", "raw/latency", "Timing run on 200 scenarios"),
    ("Latency_replanning", "raw/latency_closed", "Timing of replanning on 400 scenarios"),
    ("Latency_parts", "raw/latency_parts", "Time of each processing step of RG-DDPM in ms, one row per scenario"),
    ("Predictors", "raw/predictors", "Forecast accuracy"),
    ("Prior_value", "raw/prior_value", "Feasible candidates against refinement iterations"),
    ("Check_resolution", "raw/resolution", "Collision checks per trajectory"),
    ("Program_export", "raw/export", "Accuracy of exported point programs"),
    ("Sweep_budget", "raw/sweep_val", "Candidates and sampling steps, 300 validation scenarios"),
    ("Sweep_baselines", "raw/sweep_base", "Settings of the comparison planners"),
    ("Sweep_risk", "raw/sweep_risk", "Weight of the risk term in the ranking"),
    ("Sweep_ranking", "raw/sweep_rank", "Reference distance of the ranking, recorded during tuning"),
    ("Paired_main", "derived/paired_main", "Paired comparison with RG-DDPM, main benchmark"),
    ("Paired_stress", "derived/paired_stress", "Paired comparison with RG-DDPM, stress conditions"),
    ("Training_history", "derived/training_history", "Loss of the four networks"),
    ("Scenarios", "scenarios/scenarios", "Start, goal, noise and difficulty of all 3,600 scenarios"),
    ("Obstacles", "scenarios/obstacles", "Moving obstacles of all scenarios"),
    ("Posts", "scenarios/posts", "Static posts of all scenarios"),
    ("RG-DDPM_plans", "trajectories/rgddpm_control_points", "B-spline control points of every plan returned for the test set"),
]


def new():
    wb = Workbook()
    wb._named_styles["Normal"].font = Font(name="Arial", size=10)
    return wb


def header(ws, r, names, c0=1):
    for c, n in enumerate(names, c0):
        x = ws.cell(r, c, n)
        x.font, x.fill = Font(name="Arial", size=10, bold=True, color="FFFFFF"), HEAD
        x.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def title(ws, text, r=1):
    ws.cell(r, 1, text).font = Font(name="Arial", size=13 if r == 1 else 11, bold=True)


def table(ws, d, digits=8):
    header(ws, 1, d.columns)
    num = [pd.api.types.is_float_dtype(t) for t in d.dtypes]
    for row in d.itertuples(index=False):
        ws.append([None if x != x else float(f"{x:.{digits}g}") if f else x for x, f in zip(row, num)])
    ws.freeze_panes = "C2" if d.shape[1] > 6 else "A2"
    ws.auto_filter.ref = f"A1:{L(d.shape[1])}{len(d) + 1}"
    for c, n in enumerate(d.columns, 1):
        s = d.iloc[:300, c - 1]
        w = max([len(f"{x:.6g}") if isinstance(x, float) else len(str(x)) for x in s] + [max(len(q) for q in str(n).split())])
        ws.column_dimensions[L(c)].width = min(34, max(10, w + 3))
    ws.row_dimensions[1].height = 42


def load(f):
    d = pd.read_csv(f"data/{f}.csv")
    for c in ("planner", "comp", "pl"):
        if c in d:
            d[c] = d[c].replace(NAME)
    if f.startswith("raw/") and "status" in d and "planner" in d:
        d.insert(list(d).index("status") + 1, "outcome", d.status.map(OUTCOME))
        d = d.rename(columns={k: v[0] for k, v in COLS.items()})
    return d


def summary(wb, D):
    ws = wb["Summary"]
    title(ws, "Outcome of all planners, computed by formulas from the data sheets")
    ws["A2"] = "Every value below is a live formula. Limits are 95% Wilson intervals. Medians ignore trials without a plan. Time for MPC is per control cycle."
    col = lambda s, k: (lambda c: f"{s}!${c}$2:${c}${len(D[s]) + 1}")(L(list(D[s].columns).index(COLS[k][0]) + 1))
    r, pos = 4, {}
    z = 1.959964

    def block(sheet, names, text):
        nonlocal r
        title(ws, text, r)
        hd = ["Planner", "Trials", "Success", "Collision", "No plan", "Goal not reached", "Success (%)", "Lower (%)", "Upper (%)", "Collision (%)", "No plan (%)", "Median clearance (mm)", "Median joint path (rad)", "Median RMS acc. (rad/s²)", "Median time (ms)", "Protective stop"]
        header(ws, r + 1, hd)
        ws.row_dimensions[r + 1].height = 42
        pos[sheet] = (r + 1, len(names))
        for k, n in enumerate(names, r + 2):
            key = f"{col(sheet, 'planner')},SUBSTITUTE($A{k},\"*\",\"~*\")"
            ws.cell(k, 1, n)
            ws.cell(k, 2, f"=COUNTIFS({key})")
            for c, s in ((3, 1), (4, 2), (5, 0), (6, 3), (16, 4)):
                ws.cell(k, c, f"=COUNTIFS({key},{col(sheet, 'status')},{s})")
            ws.cell(k, 7, f"=100*C{k}/B{k}")
            for c, sg in ((8, "-"), (9, "+")):
                ws.cell(k, c, f"=100*(C{k}/B{k}+{z}^2/(2*B{k}){sg}{z}*SQRT(C{k}/B{k}*(1-C{k}/B{k})/B{k}+{z}^2/(4*B{k}^2)))/(1+{z}^2/B{k})")
            ws.cell(k, 10, f"=100*D{k}/B{k}")
            ws.cell(k, 11, f"=100*E{k}/B{k}")
            for c, q, f, s in ((12, "clear", 1000, ">0"), (13, "path", 1, ">0"), (14, "acc", 1, ">0"), (15, "lat", 1, ">=0")):
                ws.cell(k, c).value = ArrayFormula(f"{L(c)}{k}", f"={f}*MEDIAN(IF(({col(sheet, 'planner')}=$A{k})*({col(sheet, 'status')}{s}),{col(sheet, q)}))")
            for c in range(1, 17):
                ws.cell(k, c).border = Border(bottom=LINE)
                ws.cell(k, c).number_format = "0" if c <= 6 or c == 16 else "0.00" if c in (13, 14) else "0.0"
        r += len(names) + 4

    u = lambda s: list(D[s][COLS["planner"][0]].unique())
    block("Main", u("Main"), "Main benchmark, 1,200 scenarios, one plan per scenario (MPC in closed loop)")
    block("Receding_horizon", u("Receding_horizon"), "Receding-horizon execution, same scenarios")
    block("Ablation", u("Ablation"), "Ablation study, same scenarios")
    pl, st = u("Stress"), list(D["Stress"][COLS["set"][0]].unique())
    for s, t in ((1, "Success rate under stress (%), 300 scenarios per condition"), (2, "Collision rate under stress (%)")):
        title(ws, t, r)
        header(ws, r + 1, ["Condition"] + pl)
        ws.row_dimensions[r + 1].height = 30
        pos[f"stress{s}"] = (r + 1, len(st))
        for k, q in enumerate(st + ["All conditions"], r + 2):
            ws.cell(k, 1, q)
            for c, p in enumerate(pl, 2):
                a = f"{col('Stress', 'planner')},SUBSTITUTE({L(c)}${r + 1},\"*\",\"~*\")" + ("" if q == "All conditions" else f",{col('Stress', 'set')},$A{k}")
                ws.cell(k, c, f"=100*COUNTIFS({a},{col('Stress', 'status')},{s})/COUNTIFS({a})").number_format = "0.0"
            if q == "All conditions":
                for c in range(1, len(pl) + 2):
                    ws.cell(k, c).font, ws.cell(k, c).fill = Font(name="Arial", size=10, bold=True), GREY
        r += len(st) + 5
    title(ws, "Training seeds of RG-DDPM, main benchmark", r)
    header(ws, r + 1, ["Seed", "Trials", "Success (%)", "Collision (%)"])
    for k, q in enumerate((1, 2, 3), r + 2):
        s = f"{col('Seeds', 'seed')},$A{k}"
        ws.cell(k, 1, q).alignment = Alignment(horizontal="left")
        ws.cell(k, 2, f"=COUNTIFS({s})")
        for c, v in ((3, 1), (4, 2)):
            ws.cell(k, c, f"=100*COUNTIFS({s},{col('Seeds', 'status')},{v})/B{k}").number_format = "0.0"
    ws.column_dimensions["A"].width = 30
    for c in range(2, 17):
        ws.column_dimensions[L(c)].width = 13
    ws.freeze_panes = "B4"

    ch = wb["Charts"]
    title(ch, "Charts linked to the Summary sheet")

    def finish(g, t, y, at, colours):
        g.title, g.y_axis.title, g.width, g.height, g.roundedCorners = t, y, 24, 10.5, False
        g.legend.position, g.legend.overlay, g.title.overlay, g.y_axis.title.overlay = "b", False, False, False
        g.x_axis.delete = g.y_axis.delete = False
        for s, c in zip(g.series, colours):
            s.graphicalProperties.solidFill = s.graphicalProperties.line.solidFill = c
        ch.add_chart(g, at)

    for i, (s, t) in enumerate((("Main", "Main benchmark"), ("Receding_horizon", "Receding-horizon execution"), ("Ablation", "Ablation study"))):
        h, n = pos[s]
        g = BarChart()
        for c in (7, 10, 11):
            g.add_data(Reference(ws, min_col=c, min_row=h, max_row=h + n), titles_from_data=True)
        g.set_categories(Reference(ws, min_col=1, min_row=h + 1, max_row=h + n))
        g.y_axis.scaling.min, g.y_axis.scaling.max = 0, 100
        finish(g, t, "Share of trials (%)", f"A{3 + 23 * i}", ("4C9F8B", "C1272D", "BFBFBF"))
    h, n = pos["stress1"]
    g = BarChart()
    g.add_data(Reference(ws, min_col=2, max_col=1 + len(pl), min_row=h, max_row=h + n), titles_from_data=True)
    g.set_categories(Reference(ws, min_col=1, min_row=h + 1, max_row=h + n))
    g.y_axis.scaling.min, g.y_axis.scaling.max = 0, 100
    finish(g, "Success under stress", "Success (%)", f"A{3 + 23 * 3}", ("3B66B0", "E08A2E", "7E57A8", "4B2E83", "2E9E83", "7A7A7A", "C1272D"))


def complete(out):
    wb = new()
    ws = wb.active
    ws.title = "Read_me"
    for s in ("Dictionary", "Summary", "Charts"):
        wb.create_sheet(s)
    D = {}
    for s, f, _ in SHEETS:
        D[s] = load(f)
        table(wb.create_sheet(s), D[s])
    title(ws, "Complete data of the RG-DDPM planning study")
    for r, t in enumerate(
        (
            "All values come from kinematic simulation. No physical robot was used and no program was run in ROBOGUIDE.",
            "The sheets contain the same values as the CSV files in the folder data, rounded to eight significant digits.",
            "Summary contains live formulas. All other sheets contain recorded values. Nothing has to be filled in.",
            "Empty cells mean that the quantity does not exist, for example the clearance of a trial without a plan.",
        ), 2,
    ):
        ws.cell(r, 1, t)
    header(ws, 7, ["Sheet", "Rows", "Content", "CSV file"])
    for r, (s, f, t) in enumerate(SHEETS, 8):
        ws.append([s, len(D[s]), t, f"data/{f}.csv"])
        ws.cell(r, 1).hyperlink = f"#'{s}'!A1"
        ws.cell(r, 1).font = Font(name="Arial", size=10, color="0563C1", underline="single")
    ws.append([])
    ws.append(["In CSV files only", None, "Way points of 80 example scenarios (data/trajectories) and obstacle motion of all scenarios (data/scenarios/obstacle_motion.npz)"])
    for c, w in zip("ABCD", (24, 10, 74, 46)):
        ws.column_dimensions[c].width = w
    dc = wb["Dictionary"]
    header(dc, 1, ["Sheets", "CSV column", "Workbook heading", "Meaning", "Unit"])
    for k, (h, m, u) in COLS.items():
        dc.append(["Trial sheets", k, h, m, u])
    for f, k, m, u in EXTRA:
        dc.append([f, k, "same as CSV", m, u])
    for c, w in zip("ABCDE", (16, 34, 34, 100, 18)):
        dc.column_dimensions[c].width = w
    for q in dc["D"]:
        q.alignment = Alignment(wrap_text=True, vertical="top")
    dc.freeze_panes = "A2"
    summary(wb, D)
    wb.save(f"{out}/RG-DDPM_complete_data.xlsx")


def figures(out):
    import re

    cap = dict(re.findall(r"\*\*Fig\. (\d+)\. (.*?)\.\*\*", open("figures/README.md", encoding="utf-8").read()))
    wb = new()
    ws = wb.active
    ws.title = "Index"
    title(ws, "Values plotted in the figures, for redrawing in Origin or Excel")
    header(ws, 3, ["Sheet", "Figure", "Rows"])
    for f in sorted(os.listdir("data/figure_source")):
        d, s = pd.read_csv(f"data/figure_source/{f}"), f[:-4]
        table(wb.create_sheet(s), d)
        ws.append([s, f"Fig. {int(s[4:6])}. {cap[str(int(s[4:6]))]}", len(d)])
        ws.cell(ws.max_row, 1).hyperlink = f"#'{s}'!A1"
    ws.append([])
    ws.append([None, "Figures 1 to 3 are drawings without data."])
    for c, w in zip("ABC", (24, 84, 10)):
        ws.column_dimensions[c].width = w
    wb.save(f"{out}/RG-DDPM_figure_source_data.xlsx")


def tables(out):
    wb = new()
    ws = wb.active
    ws.title = "Index"
    title(ws, "Tables of the manuscript")
    header(ws, 3, ["Sheet", "Title"])
    cap = pd.read_csv("tables/table_titles.csv")
    for n, t in cap.itertuples(index=False):
        d = pd.read_csv(f"tables/Table_{n:02d}.csv", encoding="utf-8-sig", dtype=str)
        w = wb.create_sheet(f"Table_{n:02d}")
        title(w, f"Table {n}. {t}")
        header(w, 3, d.columns)
        w.row_dimensions[3].height = 42
        for r, row in enumerate(d.itertuples(index=False), 4):
            for c, x in enumerate(row, 1):
                try:
                    v = float(x.replace("−", "-").replace(",", ""))
                    dec = len(x.split(".")[1]) if "." in x else 0
                    w.cell(r, c, v).number_format = ("#,##0" if "," in x else "0") + ("." + "0" * dec if dec else "")
                except (ValueError, AttributeError):
                    w.cell(r, c, None if x != x else x)
                w.cell(r, c).alignment = Alignment(wrap_text=True, vertical="top", horizontal="left" if c == 1 else "center")
                w.cell(r, c).border = Border(bottom=LINE)
        for c in range(1, d.shape[1] + 1):
            w.column_dimensions[L(c)].width = 34 if c == 1 else 26
        ws.append([f"Table_{n:02d}", t])
        ws.cell(ws.max_row, 1).hyperlink = f"#'Table_{n:02d}'!A1"
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 14, 100
    wb.save(f"{out}/RG-DDPM_tables.xlsx")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="data/excel")
    o = a.parse_args().out
    os.makedirs(o, exist_ok=True)
    complete(o), figures(o), tables(o)
    print("workbooks written to", o, "- open and save the first one once in Excel or LibreOffice to store the formula results")
