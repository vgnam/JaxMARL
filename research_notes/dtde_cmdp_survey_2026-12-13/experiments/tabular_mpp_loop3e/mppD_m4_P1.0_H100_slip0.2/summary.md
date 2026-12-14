# @center=1.0,alpha=0.02,step=initfree

Team optimum (finite-horizon value iteration, uniform start): 11.24
Args: {'map_size': 4, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'D', 'reward_shift': 0.0, 'slip': 0.2, 'hp': 'center=1.0,alpha=0.02,step=initfree', 'seeds': 16, 'seed': 0, 'episodes': 60000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'friendq', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp_loop3e', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| friendq@center=1.0,alpha=0.02,step=initfree | 10.26 ± 0.20 | 91% | 7.93 | 22.8 | 12.5 |
