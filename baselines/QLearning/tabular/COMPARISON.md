# Comparing IQL, Hysteretic Q-learning, BQL and OODQ

On Climbing, Hysteretic Q-learning (HQL) reaches the optimum in all 512
runs with per-episode exploration. Holding an action for 64 episodes shifts
the advantage to BQL. OODQ is the most reliable of the four on Penalty
across all three exploration schedules. These findings cover one-step games.

## Reading the results

Each cell gives **final expected payoff / percentage optimal / mean payoff
over training checkpoints**. Higher is better. For each replica, the evaluator
scores the joint greedy action using its exact expected payoff after every
64 episodes. Optimality counts every maximizing joint action at the last
checkpoint. The third metric averages all 128 checkpoints, excluding
exploratory actions. It measures learning speed as well as policy quality.

The main run pairs 512 replicas across methods, with 8,192 episodes per
replica and master seed 17. All agents start at zero, use independent tables
and break ties using a fixed random action order per agent. Each method gets
the same streams for tie breaking, exploratory choices and payoff coins
within a task and schedule. Only the simulator and evaluator use joint
actions. Each learner sees its own action and reward in a single terminal
decision problem. Interaction counts match. Update counts, compute and
replay memory vary by method.

Epsilon falls linearly from 1 to 0.05 in the first 102 blocks and stays
there. Each schedule has the same marginal exploration rate at the start
of a block. The schedules differ in temporal correlation and how soon
TD updates can affect behavior.

### Exploration every episode

Each agent samples an epsilon-greedy action each episode. IQL and HQL can
change their greedy choice immediately. BQL and OODQ update after each block.

| Task | IQL | HQL | BQL | OODQ |
|---|---:|---:|---:|---:|
| Coordination | 8.00 / 100.0% / 7.96 | 8.00 / 100.0% / 8.00 | 8.00 / 100.0% / 8.00 | 8.00 / 100.0% / 8.00 |
| Climbing | 5.10 / 0.0% / 5.04 | 11.00 / 100.0% / 10.73 | 8.88 / 59.8% / 6.14 | 7.76 / 20.1% / 6.02 |
| Penalty | 7.30 / 66.2% / 4.52 | 10.00 / 100.0% / 9.31 | 6.63 / 86.5% / 7.24 | 10.00 / 100.0% / 8.21 |
| Partially stochastic Climbing | 5.10 / 0.0% / 5.04 | 10.30 / 82.4% / 9.25 | 6.26 / 34.0% / 5.36 | 7.71 / 19.7% / 5.99 |
| Fully stochastic Climbing | 5.36 / 0.0% / 4.97 | 6.94 / 0.0% / 6.19 | 7.32 / 15.8% / 4.95 | 7.87 / 30.3% / 5.17 |
| Lottery | 1.99 / 99.4% / 1.85 | 0.00 / 0.0% / 0.00 | 0.00 / 0.0% / 0.10 | 1.75 / 87.3% / 0.80 |

### Persistent exploration with 5% random actions

Each agent independently chooses an anchor action at the start of the block.
The anchor is uniform with probability `(epsilon - 0.05) / 0.95` and greedy
otherwise. Each episode replaces the anchor with a uniform draw with 5%
probability. IQL and HQL still update after each sample.

| Task | IQL | HQL | BQL | OODQ |
|---|---:|---:|---:|---:|
| Coordination | 6.01 / 66.8% / 2.90 | 8.00 / 100.0% / 7.06 | 8.00 / 100.0% / 7.85 | 7.99 / 99.8% / 7.79 |
| Climbing | 5.64 / 3.3% / 4.51 | 6.99 / 5.5% / 4.26 | 11.00 / 100.0% / 10.25 | 10.67 / 91.8% / 7.84 |
| Penalty | 3.88 / 23.4% / 2.78 | 7.86 / 73.2% / 4.30 | -2.84 / 48.6% / -2.64 | 9.98 / 99.8% / 6.51 |
| Partially stochastic Climbing | 5.61 / 3.7% / 4.50 | 7.09 / 4.9% / 4.05 | 7.01 / 0.2% / 3.41 | 10.61 / 90.4% / 7.70 |
| Fully stochastic Climbing | 6.04 / 3.1% / 4.50 | 6.95 / 3.9% / 4.50 | 7.00 / 0.0% / 4.81 | 10.43 / 86.9% / 7.23 |
| Lottery | 1.90 / 95.1% / 1.77 | 0.00 / 0.0% / 0.01 | 0.00 / 0.0% / 0.07 | 1.78 / 88.9% / 1.68 |

### One fixed action per block

Each agent independently draws one epsilon-greedy action and repeats it for
64 episodes. This is the closest of these schedules to BQL policy epochs.
IQL and HQL still update after each sample.

| Task | IQL | HQL | BQL | OODQ |
|---|---:|---:|---:|---:|
| Coordination | 6.69 / 78.1% / 5.08 | 7.72 / 95.3% / 6.84 | 8.00 / 100.0% / 7.84 | 8.00 / 100.0% / 7.81 |
| Climbing | 5.66 / 1.6% / 4.13 | 5.67 / 1.6% / 4.03 | 10.89 / 97.3% / 10.40 | 10.67 / 93.0% / 7.63 |
| Penalty | 2.41 / 5.3% / 2.55 | 2.44 / 5.7% / 2.58 | -2.60 / 49.6% / -1.33 | 9.89 / 99.4% / 6.05 |
| Partially stochastic Climbing | 5.59 / 1.2% / 4.19 | 5.82 / 1.8% / 3.92 | 10.95 / 98.6% / 10.44 | 10.66 / 92.2% / 7.38 |
| Fully stochastic Climbing | 5.66 / 1.6% / 4.17 | 5.81 / 1.2% / 4.07 | 10.91 / 97.7% / 10.40 | 10.29 / 88.7% / 7.14 |
| Lottery | 1.98 / 99.0% / 1.85 | 0.00 / 0.0% / 0.02 | 0.41 / 20.5% / 0.73 | 1.97 / 98.4% / 1.80 |

## What changes the ranking?

- **Speed versus final payoff.** With per-episode exploration on fully
  stochastic Climbing, OODQ leads at the last checkpoint (7.87), while HQL
  leads on the average over training (6.19 versus 5.17 for OODQ).
- **Minimum samples matter.** With 5% per-episode randomization on fully
  stochastic Climbing, requiring five observations per local action per
  buffer raises BQL optimality from 0% to 93.4%. This variant scores
  9.49 on average at the end, below OODQ's 10.43 despite OODQ reaching
  the optimum less often (86.9%). A few severe failures affect the mean.
  The raw BQL comparison alone cannot isolate the effect of OODQ's backup.
- **Multiple optima.** In Penalty, agents can independently prefer actions
  from different optimal pairs. A mismatch can pay -15. Fixed-action BQL
  obtains 10 in about half the runs and averages -2.60 overall. Monotone
  maxima and independent tie breaking can preserve incompatible choices.
- **Noise without a teammate.** Lottery offers a sure +2 and a fair choice
  between -10 and +10. With per-episode exploration IQL chooses the sure
  action in 99.4% of runs, OODQ in 87.3%, HQL and BQL in 0%. Optimism can
  favor noise even when no teammate is learning. These tests do not establish
  that local observations identify the cause of distribution changes.
- **Payoff tables.** These runs use the repository's matrix definitions.
  The zero-based cell (2, 1) has mean 6 in fully stochastic Climbing and
  0 in the other Climbing variants. Comparisons across these games reflect
  differences in means as well as noise.

## Learners

- IQL takes a TD step of 0.1 on every sample. Following
  [Matignon et al. (2007)](https://gjlaurent.github.io/assets/papers/Matignon2007hysteretic.pdf),
  HQL uses 0.1 for nonnegative TD errors and 0.01 for negative errors.
  Equal rates recover IQL. All steps here are terminal.
- Matrix BQL adapts [Jiang and Lu, equations 7 and 8](https://arxiv.org/pdf/2302.01188)
  to terminal games. After each block each agent samples 16 buffers uniformly
  with replacement from all completed blocks, including the latest. It takes
  the maximum of its old Q and the empirical reward means for each observed
  action in the sampled buffers. A buffer stores exact per-action means.
  This benchmark uses its own exploration schedule and replay budget.
- [OODQ v1](README.md) mixes 20% current and 80% best eligible window
  mean over the last 16 blocks, with a minimum of five visits per action
  per window and pooled fallbacks. The relaxation rate is 1.
- Extra diagnostics in the output include `bql_supported` (five visits),
  `bql_sweep` (maximum over all completed buffers), and `cross_fit`
  (split each window for OODQ selection and evaluation).

## HQL sensitivity

Final mean payoff under per-episode exploration, keeping the positive rate at 0.1.
The default negative rate is 0.01.

| Task | 0.001 | 0.005 | 0.01 | 0.02 | 0.05 |
|---|---:|---:|---:|---:|---:|
| Climbing | 11.00 | 11.00 | 11.00 | 10.23 | 5.21 |
| Penalty | 10.00 | 10.00 | 10.00 | 10.00 | 10.00 |
| Partially stochastic Climbing | 7.00 | 8.05 | 10.30 | 9.12 | 5.22 |
| Fully stochastic Climbing | 7.00 | 7.00 | 6.94 | 6.56 | 5.69 |
| Lottery | 0.00 | 0.00 | 0.00 | 0.01 | 1.83 |

## Reproduce

Run from the JaxMARL root with the project dependencies installed.

```bash
python -m unittest discover -s baselines/QLearning/tabular -v
python baselines/QLearning/tabular/compare_tabular.py --seeds 512 --seed 17 --out results/tabular-main
python baselines/QLearning/tabular/compare_tabular.py --seed 1 --seeds 256 --methods iql hql bql oodq cross_fit --tasks climbing penalty partially_stochastic_climbing fully_stochastic_climbing --out results/tabular-check
python baselines/QLearning/tabular/compare_tabular.py --protocols step --methods hql --negative-lr 0.005 --out results/hql-005
```

Repeat the last command with each negative rate and a separate output directory.
Each run writes a `summary.json` containing means, standard errors, the mean
over the final 16 checkpoints at the default budget, and paired differences
when OODQ is included. Load a curve with
`np.load("results/tabular-main/step-climbing.npz")["hql"]`.
Axes are checkpoint and replica.

The 256-replica check with master seed 1 produced the same leaders by final
payoff on the four main games across all three schedules, including the tie
on Penalty with per-episode exploration. Its per-episode IQL, OODQ and
cross-fit final scores match the original OODQ runner replica by replica.
