# mppD_m4_P1.0_H100

Team optimum (finite-horizon value iteration, uniform start): 34.22
Args: {'map_size': 4, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'D', 'seeds': 16, 'episodes': 20000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'all', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp'}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| iql | 7.47 ± 0.18 | 22% | 4.14 | 8.7 | 1.3 |
| jal | 11.02 ± 0.24 | 32% | 5.56 | 12.2 | 1.2 |
| hyst_b0.01 | 25.33 ± 0.44 | 74% | 22.85 | 34.6 | 9.3 |
| hyst_b0.05 | 17.10 ± 0.52 | 50% | 13.16 | 20.3 | 3.2 |
| len_T50_d0.99 | 22.73 ± 0.49 | 66% | 19.50 | 32.5 | 9.7 |
| len_T50_d0.995 | 22.95 ± 0.47 | 67% | 20.83 | 33.7 | 10.8 |
| len_T50_d0.999 | 22.11 ± 0.56 | 65% | 21.37 | 33.9 | 11.8 |
| bql_l0.01 | 10.65 ± 0.26 | 31% | 7.09 | 16.6 | 5.9 |
| bql_l0.1 | 8.52 ± 0.25 | 25% | 5.01 | 10.6 | 2.1 |
| friendq | 28.72 ± 0.36 | 84% | 25.91 | 34.3 | 5.6 |
| friendq_inf | 28.17 ± 0.23 | 82% | 25.65 | 33.3 | 5.1 |
| tfq | 28.76 ± 0.25 | 84% | 26.11 | 34.0 | 5.2 |
| tfq_lex | 14.05 ± 0.41 | 41% | 11.29 | 16.6 | 2.6 |
