# @center=1.0,alpha=0.02,own=mode,follow=hit,prior=2.0

Team optimum (finite-horizon value iteration, uniform start): nan
Args: {'map_size': 4, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'D', 'reward_shift': 0.0, 'slip': 0.1, 'hp': 'center=1.0,alpha=0.02,own=mode,follow=hit,prior=2.0', 'seeds': 16, 'seed': 0, 'episodes': 30000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'atfq', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp_loop3', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| friendq@center=1.0,alpha=0.02,step=initfree | 19.82 ± 0.25 | - | 15.52 | 29.6 | 9.8 |
| atfq@center=1.0,alpha=0.02 | 17.88 ± 0.28 | - | 15.69 | 31.7 | 13.8 |
| atfq_F@center=1.0,alpha=0.02 | 20.07 ± 0.26 | - | 20.10 | 34.2 | 14.1 |
| atfq@center=1.0,alpha=0.02,own=mode | 20.13 ± 0.22 | - | 18.99 | 34.2 | 14.1 |
| atfq@center=1.0,alpha=0.02,own=sym | 19.65 ± 0.25 | - | 17.59 | 31.3 | 11.7 |
| atfq@center=1.0,alpha=0.02,own=mode,follow=hit,prior=2.0 | 20.26 ± 0.25 | - | 18.86 | 34.2 | 13.9 |
