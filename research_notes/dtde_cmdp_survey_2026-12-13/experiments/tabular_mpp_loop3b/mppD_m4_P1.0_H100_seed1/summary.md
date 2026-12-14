# @center=1.0,alpha=0.02,step=initfree

Team optimum (finite-horizon value iteration, uniform start): 34.22
Args: {'map_size': 4, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'D', 'reward_shift': 0.0, 'slip': 0.0, 'hp': 'center=1.0,alpha=0.02,step=initfree', 'seeds': 16, 'seed': 1, 'episodes': 20000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'tfq', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp_loop3b', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| atfq@center=1.0,alpha=0.02 | 33.70 ± 0.32 | 98% | 32.00 | 40.9 | 7.2 |
| friendq@center=1.0,alpha=0.02,step=initfree | 33.33 ± 0.29 | 97% | 27.34 | 40.0 | 6.6 |
| tfq@center=1.0,alpha=0.02,step=initfree | 27.81 ± 0.47 | 81% | 20.98 | 35.9 | 8.1 |
