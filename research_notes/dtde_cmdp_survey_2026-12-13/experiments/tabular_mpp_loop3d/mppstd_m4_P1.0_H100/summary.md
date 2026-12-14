# @center=1.0,alpha=0.02,follow=hit,prior=2.0

Team optimum (finite-horizon value iteration, uniform start): nan
Args: {'map_size': 4, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'std', 'reward_shift': 0.0, 'slip': 0.0, 'hp': 'center=1.0,alpha=0.02,follow=hit,prior=2.0', 'seeds': 16, 'seed': 0, 'episodes': 20000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'atfq', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp_loop3d', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| friendq@center=1.0,alpha=0.02,step=initfree | 33.36 ± 0.21 | - | 26.82 | 39.9 | 6.6 |
| atfq@center=1.0,alpha=0.02 | 29.26 ± 0.27 | - | 27.42 | 38.7 | 9.4 |
| atfq@center=1.0,alpha=0.02,follow=hit,prior=2.0 | 31.52 ± 0.33 | - | 29.15 | 39.8 | 8.3 |
