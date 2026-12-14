# @center=1.0,alpha=0.02,step=initfree,follow=hit,prior=2.0

Team optimum (finite-horizon value iteration, uniform start): 34.22
Args: {'map_size': 4, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'D', 'reward_shift': 0.0, 'slip': 0.0, 'hp': 'center=1.0,alpha=0.02,step=initfree,follow=hit,prior=2.0', 'seeds': 16, 'seed': 1, 'episodes': 20000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'tfq', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp_loop3c', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| tfq@center=1.0,alpha=0.02,step=initfree,follow=hit,prior=2.0 | 32.77 ± 0.20 | 96% | 25.02 | 39.4 | 6.6 |
