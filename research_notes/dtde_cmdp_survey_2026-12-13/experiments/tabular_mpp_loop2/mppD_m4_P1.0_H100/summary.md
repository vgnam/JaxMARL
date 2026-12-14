# @center=1.0,alpha=0.02,follow=kl,kauto=True,prior=2.0

Team optimum (finite-horizon value iteration, uniform start): 34.22
Args: {'map_size': 4, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'D', 'reward_shift': 0.0, 'slip': 0.0, 'hp': 'center=1.0,alpha=0.02,follow=kl,kauto=True,prior=2.0', 'seeds': 16, 'episodes': 20000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'atfq', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp_loop2', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| tfq | 28.76 ± 0.25 | 84% | 26.11 | 34.0 | 5.2 |
| atfq_F | 22.42 ± 0.26 | 66% | 23.15 | 26.0 | 3.5 |
| tfq_F | 19.22 ± 0.60 | 56% | 12.06 | 24.2 | 5.0 |
| atfq_F@center=1.0,alpha=0.02 | 33.70 ± 0.26 | 98% | 33.54 | 40.8 | 7.1 |
| tfq@center=1.0,alpha=0.02,step=initfree | 28.63 ± 0.55 | 84% | 20.86 | 36.2 | 7.6 |
| friendq@center=1.0,alpha=0.02,step=initfree | 33.29 ± 0.21 | 97% | 27.20 | 39.8 | 6.5 |
| iql@center=1.0,alpha=0.02,step=initfree | 7.96 ± 0.30 | 23% | 3.44 | 8.9 | 0.9 |
| hyst_b0.01@center=1.0,alpha=0.02,step=initfree | 2.85 ± 0.15 | 8% | 1.63 | 6.1 | 3.2 |
| atfq[before-fallback-fix] | 21.33 ± 0.66 | 62% | 21.64 | 25.3 | 4.0 |
| atfq[before-fallback-fix]@center=1.0,alpha=0.02 | 33.35 ± 0.27 | 97% | 31.56 | 40.7 | 7.3 |
| atfq@center=1.0,alpha=0.02 | 33.99 ± 0.21 | 99% | 32.09 | 40.9 | 6.9 |
| atfq_F@center=1.0,alpha=0.02,drop=0.5 | 26.85 ± 0.53 | 78% | 24.03 | 37.4 | 10.5 |
| atfq_F@center=1.0,alpha=0.02,follow=kl,kappa=1.6 | 33.22 ± 0.22 | 97% | 33.06 | 40.7 | 7.4 |
| atfq_F@center=1.0,alpha=0.02,drop=0.5,follow=kl,kappa=1.6 | 30.43 ± 0.26 | 89% | 27.41 | 39.4 | 9.0 |
| tfq@center=1.0,alpha=0.02,step=initfree,follow=kl,kappa=1.6 | 32.61 ± 0.23 | 95% | 24.22 | 39.2 | 6.6 |
| atfq@center=1.0,alpha=0.02,follow=kl,kappa=1.6 | 33.29 ± 0.28 | 97% | 31.61 | 40.6 | 7.3 |
| atfq@center=1.0,alpha=0.02,follow=kl,kauto=True,prior=2.0 | 31.81 ± 0.19 | 93% | 30.38 | 39.9 | 8.1 |
