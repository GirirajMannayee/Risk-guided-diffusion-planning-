"""Plan one scenario with RG-DDPM and the baselines, print the outcome and save a program file.

python scripts/demo.py --scene 33
"""
import _path  # noqa: F401
import argparse
import os

import numpy as np

import sim
from experiments import run_open, test_scene
from diffplan import Planner
from extras import write_ls

a = argparse.ArgumentParser()
a.add_argument("--scene", type=int, default=33, help="index of the test scenario, 0 to 1199")
i = a.parse_args().scene
sc = test_scene(i)
planner = Planner("models/ddpm_s1.pkl")
names = ["Direct", "RRT*", "CHOMP", "CHOMP-MS", "CHOMP-MS+R", "MPC", "DDPM", "DDPM-G"]
label = {0: "no plan", 1: "success", 2: "collision", 3: "goal not reached"}
run_open([sc], names, planner)  # first call compiles the network
rows, traj = run_open([sc], names, planner, save={i}, first=i)
print(f"scenario {i}: {len(sc['rad'])} moving obstacles, {len(sc['stat'])} posts")
for _, r in rows.iterrows():
    c = "" if np.isnan(r.clear) else f"clearance {r.clear * 1e3:6.1f} mm"
    print(f"{r.planner.replace('DDPM-G', 'RG-DDPM'):12s} {label[r.status]:17s} {c:24s} {r.lat:7.1f} ms")
q = traj[(i, "DDPM-G")]
if q is not None:
    os.makedirs("reproduced", exist_ok=True)
    write_ls(f"reproduced/RGD{i:04d}.LS", q, sim.TH / 64, f"RGD{i:04d}")
    print(f"program written to reproduced/RGD{i:04d}.LS (check joint convention before use)")
