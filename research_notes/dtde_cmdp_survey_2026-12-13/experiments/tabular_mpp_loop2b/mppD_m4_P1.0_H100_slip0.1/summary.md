# @center=1.0,alpha=0.02,step=initfree

Team optimum (finite-horizon value iteration, uniform start): nan
Args: {'map_size': 4, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'D', 'reward_shift': 0.0, 'slip': 0.1, 'hp': 'center=1.0,alpha=0.02,step=initfree', 'seeds': 16, 'episodes': 10000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'friendq,tfq', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp_loop2b', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| atfq@center=1.0,alpha=0.02 | -24.49 ± 0.83 | - | -19.13 | 3.7 | 28.2 |
| atfq_F@center=1.0,alpha=0.02 | 20.39 ± 0.23 | - | 19.73 | 34.4 | 14.0 |
| friendq@center=1.0,alpha=0.02,step=initfree | 17.26 ± 0.24 | - | 9.46 | 27.1 | 9.8 |
| tfq@center=1.0,alpha=0.02,step=initfree | 5.74 ± 0.42 | - | -1.86 | 18.9 | 13.2 |
