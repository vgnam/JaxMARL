# @center=1.0,alpha=0.02,follow=kl,kauto=True,prior=2.0

Team optimum (finite-horizon value iteration, uniform start): nan
Args: {'map_size': 4, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'D', 'reward_shift': 0.0, 'slip': 0.1, 'hp': 'center=1.0,alpha=0.02,follow=kl,kauto=True,prior=2.0', 'seeds': 16, 'episodes': 10000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'atfq', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp_loop2b', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| atfq_F@center=1.0,alpha=0.02 | 20.39 ± 0.23 | - | 19.73 | 34.4 | 14.0 |
| friendq@center=1.0,alpha=0.02,step=initfree | 17.26 ± 0.24 | - | 9.46 | 27.1 | 9.8 |
| tfq@center=1.0,alpha=0.02,step=initfree | 5.74 ± 0.42 | - | -1.86 | 18.9 | 13.2 |
| atfq[last-seen own displacement]@center=1.0,alpha=0.02 | -24.49 ± 0.83 | - | -19.13 | 3.7 | 28.2 |
| atfq@center=1.0,alpha=0.02 | 17.07 ± 0.29 | - | 13.25 | 30.9 | 13.9 |
| atfq@center=1.0,alpha=0.02,follow=kl,kappa=1.6 | 18.54 ± 0.25 | - | 14.67 | 31.8 | 13.3 |
| atfq_F@center=1.0,alpha=0.02,follow=kl,kappa=1.6 | 20.54 ± 0.20 | - | 19.36 | 34.4 | 13.8 |
| atfq@center=1.0,alpha=0.02,follow=kl,kauto=True,prior=2.0 | 18.48 ± 0.25 | - | 15.10 | 31.9 | 13.5 |
