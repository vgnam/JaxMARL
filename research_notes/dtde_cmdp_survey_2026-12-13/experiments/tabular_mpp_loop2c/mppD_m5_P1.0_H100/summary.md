# @center=1.0,alpha=0.02,step=initfree

Team optimum (finite-horizon value iteration, uniform start): 25.73
Args: {'map_size': 5, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'D', 'reward_shift': 0.0, 'slip': 0.0, 'hp': 'center=1.0,alpha=0.02,step=initfree', 'seeds': 8, 'episodes': 20000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'friendq,tfq', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp_loop2c', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| atfq@center=1.0,alpha=0.02 | 23.21 ± 0.36 | 90% | 18.24 | 27.4 | 4.2 |
| atfq_F@center=1.0,alpha=0.02 | 25.18 ± 0.27 | 98% | 24.07 | 30.0 | 4.8 |
| friendq@center=1.0,alpha=0.02,step=initfree | 20.03 ± 0.25 | 78% | 10.94 | 23.8 | 3.8 |
| tfq@center=1.0,alpha=0.02,step=initfree | 6.17 ± 0.87 | 24% | -0.02 | 12.2 | 6.1 |
