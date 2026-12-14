# @center=1.0,alpha=0.02,step=initfree

Team optimum (finite-horizon value iteration, uniform start): nan
Args: {'map_size': 4, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'std', 'reward_shift': 0.0, 'slip': 0.0, 'hp': 'center=1.0,alpha=0.02,step=initfree', 'seeds': 16, 'episodes': 10000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'friendq,tfq', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp_loop2b', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| atfq@center=1.0,alpha=0.02 | 28.30 ± 0.38 | - | 25.59 | 38.1 | 9.8 |
| friendq@center=1.0,alpha=0.02,step=initfree | 32.00 ± 0.26 | - | 22.63 | 38.5 | 6.5 |
| tfq@center=1.0,alpha=0.02,step=initfree | 21.85 ± 0.49 | - | 11.01 | 31.3 | 9.5 |
