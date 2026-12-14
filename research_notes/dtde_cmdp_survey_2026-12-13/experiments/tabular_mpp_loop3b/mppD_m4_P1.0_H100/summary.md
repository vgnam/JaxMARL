# @center=1.0,alpha=0.02,drop=0.5,follow=hit,prior=2.0

Team optimum (finite-horizon value iteration, uniform start): 34.22
Args: {'map_size': 4, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'D', 'reward_shift': 0.0, 'slip': 0.0, 'hp': 'center=1.0,alpha=0.02,drop=0.5,follow=hit,prior=2.0', 'seeds': 16, 'seed': 0, 'episodes': 20000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'atfq_F', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp_loop3b', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| tfq@center=1.0,alpha=0.02,step=initfree,follow=hit,prior=2.0 | 32.72 ± 0.25 | 96% | 24.78 | 39.3 | 6.6 |
| atfq_F@center=1.0,alpha=0.02,drop=0.5,follow=hit,prior=2.0 | 30.89 ± 0.33 | 90% | 27.56 | 39.5 | 8.6 |
