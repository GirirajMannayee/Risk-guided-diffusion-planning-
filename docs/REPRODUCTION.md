# Reproduction notes

## Seeds

| Item | Seed |
|---|---|
| Test set, 1,200 scenarios | 20261217 |
| Validation set, 600 scenarios | 77 |
| Stress sets fast, dense, reversal, noisy, occl, delay, 300 scenarios each | 401 to 406 |
| Training problems, 26 chunks of 2,000 | 1000 to 1025 |
| Networks `ddpm_s1`, `ddpm_s2`, `ddpm_s3`, `ddpm_static` | 1, 2, 3, 4 |

Each scenario can be regenerated from its set seed and index. `experiments.test_scene(i)` returns test scenario `i`.

## Agreement of a repeated run

The complete main benchmark was repeated with the code of this repository. 10,796 of 10,800 trials gave the stored outcome. The four deviations concern MPC (3) and CHOMP (1). The results of RG-DDPM were identical in all 1,200 scenarios. The library is compiled for the processor of the machine, so that the last digits can differ between computers. A few borderline trials may then change their outcome. Computation times depend on the machine. The stored times were measured on two CPU cores.

## Choice of settings

Settings were selected on the validation set. The files `sweep_val.csv`, `sweep_risk.csv`, `sweep_rank.csv` and `sweep_base.csv` record this step. `sweep_rank.csv` was recorded during development and has no command of its own. In `sweep_risk.csv` the planner CHOMP-MS stands for CHOMP-MS+R where the risk weight is above zero.

## Training data

The training set (240 MB) is not part of the repository because of its size. `scripts/generate_training_data.py` creates it again. It contains 52,000 problems with 206,121 trajectories, kept from 56,391 generated problems. The first 2,000 problems are held out for validation (one tenth of the problems if a smaller set is generated).

## Pickle files

The networks are stored as Python pickle files with NumPy arrays. Pickle files can run code when they are opened. Load only files from a source that you trust, and compare them with `checksums.sha256`.

## Fonts

The figures use Arial. Liberation Sans is used if Arial is not installed.
