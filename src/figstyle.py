"""Common plot style (boxed frame, inward ticks) and the save function."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.ticker import AutoMinorLocator

W1, W2 = 3.54, 7.2
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans"],
        "font.size": 8.5,
        "axes.labelsize": 9.5,
        "axes.labelweight": "bold",
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "axes.linewidth": 1.2,
        "lines.linewidth": 1.7,
        "lines.markersize": 5.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 5,
        "ytick.major.size": 5,
        "xtick.minor.size": 2.8,
        "ytick.minor.size": 2.8,
        "xtick.major.width": 1.1,
        "ytick.major.width": 1.1,
        "xtick.minor.width": 0.8,
        "ytick.minor.width": 0.8,
        "legend.frameon": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "savefig.dpi": 600,
        "figure.dpi": 100,
        "axes.axisbelow": True,
    }
)
COL = {
    "RRT*": "#3B66B0",
    "CHOMP": "#E08A2E",
    "CHOMP-MS": "#7E57A8",
    "MPC": "#2E9E83",
    "DDPM": "#7A7A7A",
    "DDPM-G": "#C1272D",
    "Direct": "#B5B5B5",
}
MK = {"RRT*": "s", "CHOMP": "^", "CHOMP-MS": "D", "MPC": "v", "DDPM": "o", "DDPM-G": "*"}
NAME = {
    "RRT*": "ST-RRT*",
    "CHOMP": "CHOMP",
    "CHOMP-MS": "CHOMP-MS",
    "MPC": "MPC",
    "DDPM": "DDPM",
    "DDPM-G": "RG-DDPM (proposed)",
    "Direct": "Direct",
}
SN = dict(NAME, **{"DDPM-G": "RG-DDPM"})
ORD = ["RRT*", "CHOMP", "CHOMP-MS", "MPC", "DDPM", "DDPM-G"]


def minor(ax, x=2, y=2):
    if x:
        ax.xaxis.set_minor_locator(AutoMinorLocator(x))
    if y:
        ax.yaxis.set_minor_locator(AutoMinorLocator(y))


def lab(ax, s, x=-0.16, y=1.04):
    (ax.text2D if hasattr(ax, "text2D") else ax.text)(
        x, y, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left"
    )


OUT = os.environ.get("RGDDPM_FIGURES", "reproduced/figures")


def save(fig, name, d=None, pad=0.04):
    d = d or OUT
    os.makedirs(d, exist_ok=True)
    p = f"{d}/{name}.jpg"
    fig.savefig(
        p,
        dpi=600,
        bbox_inches="tight",
        pad_inches=pad,
        facecolor="white",
        pil_kwargs=dict(quality=93, subsampling=0),
    )
    plt.close(fig)
    return p
