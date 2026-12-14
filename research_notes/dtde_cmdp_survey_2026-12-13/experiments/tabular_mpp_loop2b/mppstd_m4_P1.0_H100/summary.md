# @center=1.0,alpha=0.02,step=initfree,follow=kl,kappa=1.6

Team optimum (finite-horizon value iteration, uniform start): nan
Args: {'map_size': 4, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'std', 'reward_shift': 0.0, 'slip': 0.0, 'hp': 'center=1.0,alpha=0.02,step=initfree,follow=kl,kappa=1.6', 'seeds': 16, 'seed': 0, 'episodes': 10000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'friendq', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp_loop2b', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| friendq@center=1.0,alpha=0.02,step=initfree | 32.00 ± 0.26 | - | 22.63 | 38.5 | 6.5 |
| tfq@center=1.0,alpha=0.02,step=initfree | 21.85 ± 0.49 | - | 11.01 | 31.3 | 9.5 |
| atfq[last-seen own displacement]@center=1.0,alpha=0.02 | 28.30 ± 0.38 | - | 25.59 | 38.1 | 9.8 |
| atfq@center=1.0,alpha=0.02 | 28.59 ± 0.42 | - | 25.69 | 38.4 | 9.8 |
| atfq@center=1.0,alpha=0.02,follow=kl,kappa=1.6 | 31.35 ± 0.34 | - | 27.40 | 39.6 | 8.3 |
| atfq@center=1.0,alpha=0.02,follow=kl,kauto=True,prior=2.0 | 31.07 ± 0.26 | - | 27.41 | 39.5 | 8.4 |
| friendq@center=1.0,alpha=0.02,step=initfree,follow=kl,kappa=1.6 | 31.76 ± 0.31 | - | 22.42 | 38.2 | 6.5 |
