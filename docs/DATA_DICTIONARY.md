# Data dictionary

The stress tables and the training-seed tables use the same columns as the main benchmark. Empty cells mean that a quantity does not exist for the trial.

## Files

| File | Sheet in the workbook | Content |
|---|---|---|
| `data/raw/trials_main.csv` | Main | Main benchmark: 1,200 test scenarios, nine planners |
| `data/raw/trials_ablation.csv` | Ablation | Ten variants of RG-DDPM on the test scenarios |
| `data/raw/trials_stress.csv` | Stress | Six stress conditions with 300 scenarios each |
| `data/raw/trials_closed.csv` | Receding_horizon | Replanning every 0.5 s on the test scenarios |
| `data/raw/trials_seeds.csv` | Seeds | Three training seeds on the test scenarios |
| `data/raw/trials_seeds_stress.csv` | Seeds_stress | Training seeds 2 and 3 under stress |
| `data/raw/trials_gru.csv` | GRU_forecast | RG-DDPM with the recurrent predictor |
| `data/raw/trials_val.csv` | Validation | Validation scenarios, used for settings and calibration |
| `data/raw/latency.csv` | Latency | Timing run on 200 scenarios |
| `data/raw/latency_closed.csv` | Latency_replanning | Timing of replanning on 400 scenarios |
| `data/raw/latency_parts.csv` | Latency_parts | Time of each processing step of RG-DDPM in ms, one row per scenario |
| `data/raw/predictors.csv` | Predictors | Forecast accuracy |
| `data/raw/prior_value.csv` | Prior_value | Feasible candidates against refinement iterations |
| `data/raw/resolution.csv` | Check_resolution | Collision checks per trajectory |
| `data/raw/export.csv` | Program_export | Accuracy of exported point programs |
| `data/raw/sweep_val.csv` | Sweep_budget | Candidates and sampling steps, 300 validation scenarios |
| `data/raw/sweep_base.csv` | Sweep_baselines | Settings of the comparison planners |
| `data/raw/sweep_risk.csv` | Sweep_risk | Weight of the risk term in the ranking |
| `data/raw/sweep_rank.csv` | Sweep_ranking | Reference distance of the ranking, recorded during tuning |
| `data/derived/paired_main.csv` | Paired_main | Paired comparison with RG-DDPM, main benchmark |
| `data/derived/paired_stress.csv` | Paired_stress | Paired comparison with RG-DDPM, stress conditions |
| `data/derived/training_history.csv` | Training_history | Loss of the four networks |
| `data/scenarios/scenarios.csv` | Scenarios | Start, goal, noise and difficulty of all 3,600 scenarios |
| `data/scenarios/obstacles.csv` | Obstacles | Moving obstacles of all scenarios |
| `data/scenarios/posts.csv` | Posts | Static posts of all scenarios |
| `data/trajectories/rgddpm_control_points.csv` | RG-DDPM_plans | B-spline control points of every plan returned for the test set |
| `data/trajectories/example_waypoints.csv` | – | Joint angles and tool position at 65 times for 80 test scenarios and all planners |
| `data/scenarios/obstacle_motion.npz` | – | Arrays `set`, `scene`, `obstacle`, `true_position_m` (65 times), `observed_position_m` (21 noisy observations), `time_s`, `observation_time_s` |

## Columns of the trial files

| Column | Meaning | Unit |
|---|---|---|
| `scene` | Index of the scenario within its set; the same index means the same scenario for every planner | – |
| `planner` | Planning method or variant. CSV names RRT\* and DDPM-G are ST-RRT\* and RG-DDPM in the text | – |
| `lat` | Computation time per plan; for MPC the mean per control cycle | ms |
| `status` | 0 no plan, 1 success, 2 collision, 3 goal not reached, 4 protective stop | – |
| `clear` | Smallest distance during execution over 257 checks; negative values are penetration | m |
| `cls` | Body that gave the minimum clearance: 0 moving obstacle, 1 post, 2 table, 3 arm itself, -1 no motion | – |
| `tcol` | Time of the first contact, empty without collision | s |
| `path` | Length of the joint path | rad |
| `tcp` | Length of the path of the tool centre point | m |
| `acc` | Root mean square of the joint acceleration vector | rad/s² |
| `jerk` | Root mean square of the joint jerk vector | rad/s³ |
| `vr` | Highest joint velocity divided by its limit | – |
| `ar` | Highest joint acceleration divided by its limit | – |
| `gerr` | Largest joint error at the end of the motion | rad |
| `count` | Number of moving obstacles | – |
| `posts` | Number of static posts | – |
| `speed` | Nominal speed of the fastest obstacle | m/s |
| `noise` | Standard deviation of the position measurement | m |
| `turn` | 1 if at least one obstacle leaves its straight path | – |
| `direct` | Minimum clearance of the direct minimum-jerk motion, a measure of difficulty | m |
| `R` | Mean logistic risk along the path from clearance and forecast uncertainty | – |
| `zmin` | Smallest clearance divided by forecast standard deviation | – |
| `pmax` | Collision probability from the smallest normalised clearance | – |
| `dmin` | Minimum clearance to the forecast obstacles | m |
| `perr` | Largest error of the obstacle forecast over the horizon | m |
| `pmc` | Share of 256 sampled obstacle futures that collide with the plan | – |
| `psoft` | Smooth form of the sampled risk used for ranking | – |
| `set` | Scenario set: test, val, or a stress condition (fast, dense, reversal, noisy, occl, delay) | – |
| `seed` | Seed of the trained network | – |
| `nrep` | Number of accepted replans during one motion | – |
| `latmax` | Longest computation time of one replan | ms |

## Columns of the other files

| File | Columns | Meaning | Unit |
|---|---|---|---|
| predictors | `pred`, `group` | Forecast method and motion class | – |
| predictors | `h` | Forecast horizon | s |
| predictors | `n` | Number of simulated tracks | – |
| predictors | `rmse`, `mae`, `p95`, `lo`, `hi` | Position error: root mean square, mean, 95th percentile, and bootstrap limits of the first | m |
| predictors | `cov95`, `sd` | Coverage of the nominal 95% interval and mean forecast standard deviation | –, m |
| prior_value | `init`, `it` | Source of the initial trajectories and number of refinement iterations | – |
| prior_value | `feas`, `found`, `cost` | Share of feasible candidates, 1 if any candidate is feasible, ranking cost of the choice | – |
| resolution | `n`, `clear`, `us` | Collision checks per trajectory, resulting minimum clearance, time of the check | –, m, µs |
| export | `n`, `tcp`, `rnd`, `dclear`, `flip` | Taught points, largest tool deviation, rounding error, change of clearance, 1 if the collision verdict changed | –, mm, deg, mm, – |
| sweep_\* | `M`, `steps`, `wp`, `dref`, `cfg` | Candidates, sampling steps, risk weight, reference distance of the ranking, baseline setting | – |
| sweep_risk | `pl` | Planner; CHOMP-MS stands for CHOMP-MS+R where the risk weight is above zero | – |
| sweep_\* | `succ`, `coll`, `noplan`, `goal`, `stop` | Shares of the outcomes | % |
| sweep_\* | `clear`, `path`, `acc`, `lat` | Median clearance, mean joint path, mean RMS acceleration, median time | mm, rad, rad/s², ms |
| paired_\* | `comp` | Comparator; the reference is RG-DDPM | – |
| paired_\* | `diff`, `lo`, `hi` | Difference of the success rates with 95% bootstrap limits | pp |
| paired_\* | `wins`, `losses`, `p`, `ph` | Scenarios solved by only one of the two planners, exact sign test, value after Holm's correction | – |
| paired_\* | `cdiff`, `clo`, `chi`, `cb`, `ca`, `cp`, `cph` | The same quantities for collisions | pp, – |
