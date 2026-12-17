# Figures

All files have 600 dpi. `python scripts/make_figures.py` draws them again. The plotted values are in `data/figure_source` and in `data/excel/RG-DDPM_figure_source_data.xlsx`.

**Fig. 1. Robot model.** (a) Kinematic chain with joint axes J1 to J6 and the tool centre point (TCP). (b) Capsule model used for distance evaluation, shown with a moving obstacle, its enlarged margin and a static post. The arm is representative and does not depict a specific commercial robot.

![Fig. 1](Fig_01.jpg)

**Fig. 2. Processing sequence of the risk-guided diffusion planner.** The three lanes separate prediction, generation and supervision. The dashed green path returns new observations during execution. The dashed grey box marks the program export, which was checked numerically but not executed in ROBOGUIDE.

![Fig. 2](Fig_02.jpg)

**Fig. 3. Structure of the conditional denoiser.** Twelve tokens represent the free control points. Obstacle and fixture features are encoded separately, summed and added to the tokens. The predicted noise yields the clean estimate that is passed to risk guidance.

![Fig. 3](Fig_03.jpg)

**Fig. 4. Composition of the 1,200 test scenarios.** Each marker represents one scenario and relates the highest obstacle speed to the clearance of the direct minimum-jerk motion. Negative clearance denotes a collision. The histograms are stacked by the number of moving obstacles.

![Fig. 4](Fig_04.jpg)

**Fig. 5. Learning curves.** (a) Training loss with raw weights and (b) validation loss with averaged weights for three seeds of the proposed network and for the variant with static conditioning. The training loss is a mean over 200 iterations.

![Fig. 5](Fig_05.jpg)

**Fig. 6. Development of 32 candidate tool paths.** Top view of one test scenario for (a) to (e) the five sampling steps and (f) the refined result. Continuous lines satisfy all conditions of the hard filter. Dotted lines show the forecast obstacle motion.

![Fig. 6](Fig_06.jpg)

**Fig. 7. Forecast accuracy.** (a) Root-mean-square position error of four predictors with 95% bootstrap bands, which are narrower than the symbols at most horizons. The curves of the last three predictors nearly coincide. (b) Coverage of the nominal 95% Kalman interval, separated by motion pattern.

![Fig. 7](Fig_07.jpg)

**Fig. 8. Outcome of 1,200 test scenarios per planner.** The bars divide all trials into success, collision, refusal without a plan and failure to reach the goal. Predictive control executed every trial and could therefore not refuse.

![Fig. 8](Fig_08.jpg)

**Fig. 9. Executed motion in one test scenario.** Four instants (a) to (d) show the arm, the true obstacles and the forecast volumes that were available at planning time. The scenario is the first test case with at least two moving obstacles and one post that RG-DDPM solved and CHOMP did not.

![Fig. 9](Fig_09.jpg)

**Fig. 10. Paired differences between RG-DDPM and the comparators.** (a) Success rate and (b) collision rate with 95% bootstrap intervals over 1,200 scenarios. Filled symbols denote significance after Holm's correction, and open symbols denote no significant difference.

![Fig. 10](Fig_10.jpg)

**Fig. 11. Distribution of executed minimum clearance.** Kernel density estimates for all executed motions. Vertical black lines mark medians. Dark areas left of the dashed line represent collisions, with negative values giving the penetration depth.

![Fig. 11](Fig_11.jpg)

**Fig. 12. Joint motion of three planners in one scenario.** (a) to (c) Joint angles, (d) to (f) joint velocities, (g) clearance to moving obstacles, (h) clearance to the table and between links, and (i) highest joint acceleration relative to its limit. The scenario is the first with three moving obstacles that all three planners solved.

![Fig. 12](Fig_12.jpg)

**Fig. 13. Benefit of the learned prior.** Share of feasible candidates against the number of refinement iterations for three sources of initial trajectories. Bands are 95% bootstrap intervals over 400 validation scenarios.

![Fig. 13](Fig_13.jpg)

**Fig. 14. Influence of the sampling budget.** Validation success as a function of sampling steps and number of candidates. White circles are evaluated settings with 300 scenarios each. Dashed lines give the median computation time, and the star marks the selected setting.

![Fig. 14](Fig_14.jpg)

**Fig. 15. Effect of removing components.** Success and collision rates of the complete method and nine variants on the same 1,200 scenarios. Dotted vertical lines mark the complete method.

![Fig. 15](Fig_15.jpg)

**Fig. 16. Interaction of obstacle speed and density.** (a) Success rate of RG-DDPM with the number of scenarios per cell. (b) Difference from CHOMP-MS in percentage points. Grey cells contain fewer than ten scenarios.

![Fig. 16](Fig_16.jpg)

**Fig. 17. Failure probability as a response surface.** The surface is a logistic model with interaction that was fitted to the 1,200 outcomes of RG-DDPM. Black points are observed group frequencies with at least ten scenarios, and vertical lines show their distance from the surface.

![Fig. 17](Fig_17.jpg)

**Fig. 18. Success rate under six stress conditions.** Each axis represents 300 scenarios with one factor outside the training distribution. The radial axis starts at 30%.

![Fig. 18](Fig_18.jpg)

**Fig. 19. Calibration and discrimination of the collision risk.** (a) Observed collision frequency against predicted risk in groups of equal size with 95% exact intervals. (b) Receiver operating characteristic of the sampled risk. The analysis includes all RG-DDPM plans that were released in the main benchmark.

![Fig. 19](Fig_19.jpg)

**Fig. 20. Effect of receding-horizon execution.** (a) Success rate and (b) collision rate for a single plan and for replanning every 0.5 s. (c) Executed clearance in closed loop, with boxes for quartiles and whiskers for the 5th and 95th percentiles. MS+R denotes CHOMP-MS+R.

![Fig. 20](Fig_20.jpg)

**Fig. 21. Failure causes of the three strongest planners.** The width of each band is proportional to the number of failed scenarios in the main benchmark. Collisions with moving obstacles are separated according to whether any obstacle in the scenario left its straight path.

![Fig. 21](Fig_21.jpg)

**Fig. 22. Distribution of computation time.** Cumulative distributions over 200 scenarios on two processor cores. The dotted vertical line marks the time that was reserved for computation during receding-horizon execution.

![Fig. 22](Fig_22.jpg)

**Fig. 23. Relation between computation time, success and smoothness.** Symbols show median time and success rate in the main benchmark. The area of a symbol increases with the median root-mean-square acceleration, so that small symbols denote smooth motion.

![Fig. 23](Fig_23.jpg)

**Fig. 24. Resolution of exported programs and of collision checking.** (a) Largest deviation of the tool centre point caused by linear joint interpolation between taught points, for 300 scenarios. (b) Share of collisions missed by coarse time grids relative to 1,025 checks per trajectory.

![Fig. 24](Fig_24.jpg)

