# @center=1.0,alpha=0.02,follow=kl,kappa=1.6

Team optimum (finite-horizon value iteration, uniform start): nan
Args: {'map_size': 4, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'D', 'reward_shift': 0.0, 'slip': 0.2, 'hp': 'center=1.0,alpha=0.02,follow=kl,kappa=1.6', 'seeds': 16, 'episodes': 10000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'atfq,atfq_F', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp_loop2b', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| atfq_F@center=1.0,alpha=0.02 | 9.64 ± 0.32 | - | 9.16 | 28.8 | 19.2 |
| friendq@center=1.0,alpha=0.02,step=initfree | 5.98 ± 0.35 | - | 0.06 | 17.2 | 11.2 |
| tfq@center=1.0,alpha=0.02,step=initfree | -7.30 ± 0.39 | - | -11.47 | 11.2 | 18.5 |
| atfq[last-seen own displacement]@center=1.0,alpha=0.02 | -22.78 ± 0.72 | - | -20.03 | 2.5 | 25.3 |
| atfq@center=1.0,alpha=0.02 | 5.16 ± 0.38 | - | 2.23 | 22.7 | 17.6 |
| atfq@center=1.0,alpha=0.02,follow=kl,kappa=1.6 | 8.20 ± 0.29 | - | 4.75 | 24.5 | 16.3 |
| atfq_F@center=1.0,alpha=0.02,follow=kl,kappa=1.6 | 9.77 ± 0.26 | - | 8.86 | 28.7 | 19.0 |
