# @center=1.0,alpha=0.02

Team optimum (finite-horizon value iteration, uniform start): nan
Args: {'map_size': 4, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'D', 'reward_shift': 0.0, 'slip': 0.2, 'hp': 'center=1.0,alpha=0.02', 'seeds': 16, 'seed': 0, 'episodes': 30000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'atfq_F', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp_loop3', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| friendq@center=1.0,alpha=0.02,step=initfree | 9.95 ± 0.17 | - | 6.01 | 22.5 | 12.6 |
| atfq@center=1.0,alpha=0.02,own=mode | 9.62 ± 0.25 | - | 8.18 | 28.7 | 19.1 |
| atfq@center=1.0,alpha=0.02,own=sym | 9.72 ± 0.19 | - | 8.07 | 24.6 | 14.9 |
| atfq_F@center=1.0,alpha=0.02 | 9.33 ± 0.28 | - | 9.53 | 28.8 | 19.4 |
