# RG-DDPM: risk-guided diffusion planning for a six-axis manipulator among moving obstacles

Source code, trained networks, complete trial data, figures and tables of a simulation study. The planner draws 32 candidate motions from a small diffusion model, steers them away from forecast obstacles, refines them, removes infeasible ones and ranks the rest by a sampled collision risk.

![Graphical abstract](figures/Graphical_Abstract.jpg)

**Scope.** All results come from kinematic simulation of a representative six-axis arm. No physical robot was used, and the exported programs were not run in ROBOGUIDE. The software is for research and is not a safety function.

## Main results

Test set of 1,200 scenarios, one plan per scenario unless stated otherwise.

| Planner | Success (%) | Collision (%) | No plan (%) |
|---|---|---|---|
| ST-RRT* | 74.3 | 18.5 | 7.3 |
| CHOMP | 68.8 | 14.9 | 16.3 |
| CHOMP-MS | 81.8 | 12.3 | 5.8 |
| CHOMP-MS+R (with the proposed ranking) | 87.8 | 6.3 | 5.8 |
| MPC (closed loop, 6.0% did not reach the goal) | 83.3 | 10.7 | 0.0 |
| DDPM (no guidance, refinement or risk ranking) | 79.1 | 7.6 | 13.3 |
| **RG-DDPM** | **88.7** | **5.3** | **6.1** |
| **RG-DDPM, replanned every 0.5 s** | **91.9** | **0.9** | see `trials_closed.csv` |

The difference between RG-DDPM and CHOMP-MS+R is not significant on the test set (0.8 percentage points, p = 0.29). It is significant over the six stress conditions (84.1% against 81.5%, p = 0.001).

## Installation

Requirements: Linux, macOS or Windows with WSL, Python 3.13 and a C compiler (`gcc` or `clang`). A graphics card is not needed.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
```

The C library is compiled at the first import. Another compiler or other options can be set with the variables `CC` and `CFLAGS`.

## Quick start

```bash
python scripts/demo.py --scene 33
```

The command plans one test scenario with all planners, prints outcome, clearance and time, and writes the RG-DDPM motion as a point program to `reproduced/`.

## Contents

| Folder | Content |
|---|---|
| `src/` | Robot model, collision distances and baseline planners in C (`arm6.c`) with the Python layer (`sim.py`), denoiser (`ddpm.py`), RG-DDPM (`diffplan.py`), replanning and risk (`bench.py`), predictors, training, statistics and figures |
| `scripts/` | Commands for the demonstration, experiments, figures, statistics and Excel files |
| `models/` | Trained networks: three seeds, the static variant and the recurrent predictor |
| `data/excel/` | **`RG-DDPM_complete_data.xlsx`** with all trials and live summaries, the plotted values of the figures, and the manuscript tables |
| `data/raw/` | Trial data, one row per scenario and planner |
| `data/derived/` | Paired comparisons and training history |
| `data/scenarios/` | Start, goal, obstacles and posts of all 3,600 scenarios, with obstacle motion |
| `data/trajectories/` | Control points of every RG-DDPM plan and way points of 80 example scenarios for all planners |
| `data/figure_source/` | Plotted values, one CSV file per figure panel |
| `data/robot_programs/` | Example point programs with 9, 17, 33 and 65 points |
| `figures/` | 24 figures and graphical abstract, 600 dpi, with captions |
| `tables/` | 16 tables as CSV and Word files |
| `docs/` | Data dictionary, reproduction notes, references |
| `tests/` | Checks of kinematics, gradients, scenarios, planner and stored counts |

## Reproduce the study

| Step | Command | Time on two CPU cores |
|---|---|---|
| Draw all figures from the stored data | `python scripts/make_figures.py` | 30 s |
| Recompute all numbers and tables | `python scripts/compute_statistics.py` | 10 s |
| Export scenarios, trajectories and plotted values | `python scripts/export_data_pack.py` | 2 min |
| Build the Excel files | `python scripts/build_workbooks.py` | 20 s |
| Repeat the main benchmark | `python scripts/run_experiments.py --part main` | 9 min |
| Repeat another experiment | `python scripts/run_experiments.py --help` | depends on the part |
| Generate the training data again | `python scripts/generate_training_data.py` | about 15 min |
| Train a network | `python src/train.py 1 1 12000 cache reproduced/models/ddpm_s1.pkl` | about 35 min |

New results go to `reproduced/` and do not replace the stored data, except for the Excel files, which need the option `--out` for another place. Details are in [docs/REPRODUCTION.md](docs/REPRODUCTION.md).

## Use of the robot programs

The `.LS` files follow the text format of a teach-pendant program with joint positions. The arm has its own joint convention and dimensions. Before a program is loaded on a controller or into a simulator, the joint signs, the J2/J3 coupling, the limits, the tool frame and the group settings have to be adapted and checked by a qualified person.

## Licence and citation

The code is released under the [MIT Licence](LICENSE). Data, figures and tables are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Citation data are in [CITATION.cff](CITATION.cff).
