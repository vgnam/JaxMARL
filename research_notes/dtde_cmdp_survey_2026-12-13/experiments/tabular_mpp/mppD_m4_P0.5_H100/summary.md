# mppD_m4_P0.5_H100

Team optimum (finite-horizon value iteration, uniform start): 38.13
Args: {'map_size': 4, 'penalty': 0.5, 'episode_limit': 100, 'dynamics': 'D', 'seeds': 16, 'episodes': 20000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'all', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| iql | 22.99 ± 0.24 | 60% | 18.47 | 25.5 | 5.0 |
| jal | 20.46 ± 0.45 | 54% | 15.99 | 21.6 | 2.3 |
| hyst_b0.01 | 29.81 ± 0.41 | 78% | 27.99 | 35.2 | 10.8 |
| hyst_b0.05 | 28.38 ± 0.39 | 74% | 25.19 | 32.0 | 7.3 |
| len_T50_d0.99 | 27.87 ± 0.37 | 73% | 25.82 | 33.4 | 11.1 |
| len_T50_d0.995 | 28.45 ± 0.40 | 75% | 26.68 | 34.5 | 12.1 |
| len_T50_d0.999 | 26.97 ± 0.73 | 71% | 27.03 | 33.5 | 13.0 |
| bql_l0.01 | 22.08 ± 0.44 | 58% | 19.21 | 27.1 | 10.0 |
| bql_l0.1 | 20.31 ± 0.29 | 53% | 17.32 | 24.2 | 7.8 |
| friendq | 32.89 ± 0.28 | 86% | 30.41 | 37.0 | 8.2 |
| friendq_inf | 32.02 ± 0.28 | 84% | 29.92 | 36.1 | 8.2 |
| tfq | 32.35 ± 0.34 | 85% | 29.79 | 36.4 | 8.1 |
| tfq_lex | 15.69 ± 0.77 | 41% | 12.29 | 18.4 | 5.4 |
