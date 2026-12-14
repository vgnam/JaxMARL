# Deep ATFQ on modified predator-prey: first CPU runs

Code: `baselines/QLearning/atfq_ff.py`, config `baselines/QLearning/config/alg/atfq_ff_mpp.yaml`.
Server queue: `baselines/QLearning/scripts/run_mpp_atfq.sh` (not yet run on a GPU machine).

## Setting

- MPP 5x5, 2 predators, 1 random prey, penalty P = 1 for a sole hunt, 100-step episodes.
  MPP-D: a predator's move into the prey's cell is blocked (the afterstate assumption holds);
  "standard" is the unmodified environment. Exact optimum on MPP-D 5x5: 25.73 per episode.
- `obs_type=state`: each predator sees all positions, never the teammate's action. One value
  network and one model network per agent, no shared parameters, plain epsilon-greedy.
- Short budget: 400k environment steps (4000 episodes), epsilon decayed over 200k, 8 envs,
  32 gradient steps of 8 episodes per update, LR 0.001. The config default is 3.05M steps.
- Numbers are greedy test returns over 64 episodes, evaluated every 20k steps. "Last 5" is the
  mean of the last five evaluations of a seed. All runs use the same three seeds.

## Results (`python summarize.py`)

| run | seeds | final, per seed | last 5, per seed | mean | captures | sole hunts |
|---|---|---|---|---|---|---|
| ATFQ, ordered rule, MPP-D | 3 | 21.20 20.03 21.73 | 20.87 20.13 20.59 | 20.53 | 27.5 | 7.0 |
| ATFQ, friend rule, MPP-D | 3 | 21.80 22.64 20.70 | 20.67 20.08 21.18 | 20.64 | 27.4 | 6.8 |
| ATFQ, ordered rule, no reward centering, MPP-D | 3 | 22.72 20.00 18.47 | 19.95 20.37 20.26 | 20.19 | 27.4 | 7.3 |
| ATFQ, ordered rule, standard MPP | 3 | 17.94 20.81 20.91 | 18.56 20.47 20.87 | 19.96 | 27.2 | 7.3 |
| independent Q, same inputs / networks / budget, MPP-D | 3 | -0.97 -1.20 -0.92 | -1.45 -1.54 -1.31 | -1.43 | 0.9 | 2.4 |
| ATFQ, ordered rule, no offset features (`ENCODING=abs`), MPP-D | 1 | 5.12 | 6.31 | 6.31 | 10.6 | 4.3 |
| IQL (`iql_rnn.py`), same observation and gradient budget, standard MPP | 3 | -1.72 -2.59 -2.36 | n/a | n/a | 0.1-0.2 | |

Same-seed differences, ATFQ ordered MPP-D minus the other run (last 5, mean and standard error
over 3 seeds):

| other run | difference |
|---|---|
| friend rule | -0.11 +- 0.24 |
| no reward centering | +0.34 +- 0.34 |
| standard MPP | +0.56 +- 0.87 |
| independent Q, same inputs | +21.96 +- 0.19 |

## What the runs show

1. ATFQ reaches about 20.5, 80% of the optimum, in 4000 episodes. The seed-averaged
   curve is nearly flat over the last 140k steps (20.1 to 21.0), so the short budget does not
   show whether longer training closes the gap to 25.7; the full budget has not been run.
2. Independent Q with exactly the same inputs, networks, budget and centering
   (`alg.ABLATION_IQL=True`) stays near -1.4: it learns to keep away from the prey, the known
   failure under a sole-hunt penalty. So the gap to IQL is not an effect of the input encoding.
3. The relative-offset input features are needed at this budget: without them ATFQ reaches 6.3
   (1 seed). They are not sufficient: see point 2.
4. No detectable difference between the ordered and the friend action rule, with and without
   reward centering, or between MPP-D and standard MPP. Each difference is below one standard
   error or close to it, with 3 seeds.

## Caveats

- Three seeds, short budget, CPU. Nothing here has run at the config's full length.
- Noise of a single evaluation is large. `*_1seed.jsonl` are earlier single-seed runs with the
  same seed label as the first seed of the 3-seed files; they start identically and then drift
  apart numerically (batched versus unbatched execution), ending 17.70 against 21.80 (friend)
  and 20.31 against 17.94 (standard MPP). Read "final" columns with that spread in mind.
- The IQL row comes from the existing recurrent script on raw coordinates
  (`print_baseline_metrics.py` runs it unchanged and prints its metrics); its log holds only the
  final values read here. The same-input control is the cleaner comparison.
- ATFQ needs the teammate's position in the observation. It does not apply to `obs_type=dac`,
  so these numbers are not comparable with CAC / RAC runs on that observation.
- Point 4 means the tabular ordering result (follower predicts the leader) has no visible
  counterpart here yet; whether it matters at convergence or on a larger grid is open.
- The follower's prediction hit rate is about 0.81 in all ATFQ runs.
