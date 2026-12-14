# @center=1.0,alpha=0.02,beta=0.0

Team optimum (finite-horizon value iteration, uniform start): 34.22
Args: {'map_size': 4, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'D', 'reward_shift': 0.0, 'slip': 0.0, 'hp': 'center=1.0,alpha=0.02,beta=0.0', 'seeds': 16, 'episodes': 20000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'hyst_b0.01', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp_loop2b', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| atfq_F@center=1.0,alpha=0.02,mate=mean | 10.06 ± 0.41 | 29% | 6.22 | 11.2 | 1.1 |
| atfq_F@center=1.0,alpha=0.02,beta_w=0.01 | 3.34 ± 0.38 | 10% | 7.75 | 20.7 | 17.4 |
| tfq_F@center=1.0,alpha=0.02 | 29.13 ± 0.51 | 85% | 21.85 | 36.9 | 7.7 |
| friendq@alpha=0.02,step=initfree | 15.81 ± 0.82 | 46% | 10.73 | 19.6 | 3.8 |
| atfq_F@alpha=0.02,step=initfree | 21.12 ± 0.42 | 62% | 23.31 | 27.1 | 5.9 |
| hyst_b0.01@center=1.0,alpha=0.02,beta=0.0 | 0.48 ± 0.26 | 1% | -0.47 | 8.6 | 8.1 |
