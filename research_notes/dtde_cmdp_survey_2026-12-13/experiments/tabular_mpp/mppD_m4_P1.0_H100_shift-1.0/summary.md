# mppD_m4_P1.0_H100_shift-1.0

Team optimum (finite-horizon value iteration, uniform start): 34.22
Args: {'map_size': 4, 'penalty': 1.0, 'episode_limit': 100, 'dynamics': 'D', 'reward_shift': -1.0, 'seeds': 16, 'episodes': 20000, 'eps_start': 1.0, 'eps_finish': 0.05, 'eps_frac': 0.5, 'evals': 40, 'test': 32, 'algos': 'tfq,friendq_inf,friendq_inf_wm,friendq_inf_pess,friendq,hyst_b0.01,iql', 'out': 'research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp', 'resume': True}

| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |
|---|---|---|---|---|---|
| tfq | -29.94 ± 0.35 | -88% | -26.82 | 1.4 | 31.4 |
| friendq_inf | -26.93 ± 0.58 | -79% | -26.53 | 0.4 | 27.3 |
| friendq_inf_wm | -30.66 ± 0.51 | -90% | -29.93 | 0.2 | 30.8 |
| friendq_inf_pess | -7.37 ± 0.45 | -22% | -11.66 | 2.7 | 10.1 |
| friendq | -26.25 ± 0.64 | -77% | -21.33 | 2.9 | 29.2 |
| hyst_b0.01 | -22.79 ± 0.73 | -67% | -21.44 | 4.6 | 27.3 |
| iql | -26.15 ± 0.62 | -76% | -25.51 | 2.6 | 28.8 |
