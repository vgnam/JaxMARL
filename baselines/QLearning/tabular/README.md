# Tabular Optimistic Off-Dynamics Q-learning (OODQ)

This prototype tests two separate hypotheses. Can correcting pooled replay
reduce the error in estimating current teammate behavior? Does preferring a
historically good distribution help two independent learners coordinate?

See [the four-method comparison](COMPARISON.md) for IQL, Hysteretic Q-learning,
BQL and OODQ results under three exploration schedules.

## Run

From the JaxMARL root with the project dependencies installed:

```bash
python -m unittest discover -s baselines/QLearning/tabular -v
python baselines/QLearning/tabular/run_oodq.py --seed 0 --seeds 128 --out results/oodq-pilot
python baselines/QLearning/tabular/run_oodq.py --seed 1 --seeds 256 --out results/oodq-replication
python baselines/QLearning/tabular/run_oodq.py --seed 1 --seeds 256 --tasks probes climbing --beta 0.5
```

The learner and probes only require NumPy. Matrix runs import the repository's
payoff tables and simulate their one-step distribution in NumPy. The output
directory receives `summary.json` with the configuration, means, standard
errors and paired differences, and `scores.npz` with one value per replica
for each `task/method/metric` key. For example, read
`np.load("results/oodq-replication/scores.npz")["climbing/oodq/final"]`.
Use `--help` for overrides.

## What the agent learns

Each agent receives windows of local integer states, its own actions, rewards,
next states and terminal flags. Each row of the replica axis has separate Q
values and replay statistics. The algorithm uses no joint action or partner
policy. The simulator uses both actions to sample the common payoff.

For each local pair (s, a), a window k stores a count, a sum of rewards and
counts of nonterminal next states. Its empirical Bellman mean is

    G_k = (sum_r[k] + gamma * sum_x count_live[k,x] * max_b Q(x,b)) / count[k].

All windows use the same pre-update Q, including after a previous transition's
successor values change. The pooled mean weights windows by their counts for
this pair. With at least m visits in the last window, current is its mean,
otherwise current falls back to pooled. The optimistic score is the largest
G_k among windows with at least m visits, including the latest. If none
qualify, it falls back to pooled. Unseen pairs keep their previous value.

    target = (1 - beta) * base + beta * optimistic_score
    Q <- Q + alpha * (target - Q)

For the original OODQ operator, this computes the exact empirical expectation
of the replay TD target under the conditional density ratio
`((1-beta) P_current + beta P_best) / P_replay`, evaluated at (r, next state,
terminal) given (s, a). The selected distributions are supported by replay.
Full tabular sweeps can sum the counts directly. No density classifier,
importance clipping or transition synthesis is needed. This equality is for
the empirical windows. The latest window only approximates current dynamics.

| Method | Base | Optimistic term |
| --- | --- | --- |
| online_iql | Update the sampled pair after every step, LR 0.1 | None |
| replay_iql | Pooled replay | None |
| recent | Current | None |
| optimism_only | Pooled replay | Best window |
| oodq | Current | Best window |
| cross_fit | Current | Select on one half and score on the other, then swap and average |

The last row is a diagnostic added after the noise probe, disabled by default
in `OODQ`. It requires observations of the pair in both halves of each eligible
window. It can score below the base. It assumes comparable dynamics across
halves and does not guarantee independence under adaptive policies.

## Protocol

The main comparison uses 256 independent paired replicas (master seed 1),
after an initial 128-replica pilot (seed 0). The matrix games use 128 blocks
of 64 one-step episodes, 16 retained blocks, m=5, alpha=1, beta=0.8. Both
agents learn simultaneously. Exploration decreases linearly from 1 to 0.05
over the first 80% of blocks. Ties use independent fixed random action orders.
Methods reuse the same exploration uniforms, random actions, tie orders and
payoff noise. Each block method holds the greedy policy fixed within the block
and performs one synchronous sweep at its end. Online IQL changes policy after
each sample, so replay IQL is the matched ablation. All methods receive the
same number of environment steps.

Greedy scores are exact expected joint payoffs, without exploration. Final
uses the last block. Optimal rate is the fraction of replicas whose final
joint action maximizes expected payoff. Mean curve averages the greedy
scores after all blocks. SE is the sample standard deviation across replicas
divided by the square root of the replica count.

### Final greedy payoff on the replication set

| Game | Online IQL | Replay IQL | Recent | Optimism only | OODQ | Cross-fit | Optimum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Coordination | 8.00 | 8.00 | 8.00 | 8.00 | 8.00 | 8.00 | 8 |
| Climbing | 5.13 | 6.57 | 6.38 | 7.27 | 7.93 | 7.13 | 11 |
| Penalty | 6.72 | 2.00 | 7.69 | 10.00 | 10.00 | 9.97 | 10 |
| Partially stochastic climbing | 5.09 | 6.45 | 6.27 | 7.18 | 7.63 | 6.86 | 11 |
| Fully stochastic climbing | 5.32 | 6.39 | 6.38 | 6.93 | 7.95 | 7.76 | 11 |

Coordination uses the two-action payoff matrix `[[8,-4],[-4,2]]`. All
methods solve it. Climbing has a more informative separation. OODQ's final
payoff exceeds replay IQL by 1.36 ± 0.12 and optimism only by 0.66 ± 0.10
(paired SE). Optimal rates are 23.8%, 0% and 7.4%, respectively. Most OODQ
runs still miss the optimum. On Penalty, optimism alone also reaches 100%.
On fully stochastic climbing the higher final value does not translate to
higher mean curve performance (5.21 vs 5.27 for replay IQL).

### Controlled probes

The first probe uses the coordination payoffs delayed by one step (gamma
0.95). A scripted partner cooperates with probability 0.1, then 0.6, then
0.1, each for 16 windows. The first action is balanced, the second is
uniform random and has no effect on the terminal reward. Two sweeps per
window propagate the delayed payoff. The evaluator alone uses the known
values `0.95 * [12p-4, 2-6p]`. MAE averages over both actions and the first
four windows after each change. This measures tracking, a different goal
from predicting the best historical coordination.

The stationary probe compares a certain +2 with an equally likely +10 or -10
and no partner effect. Both actions are sampled equally. Risky rate counts
windows where the inferior lottery is scored strictly higher, after discarding
the first 16 of 48 windows. Bias is the mean estimate of its true value zero.

| Method | MAE improving ↓ | MAE declining ↓ | Risky rate ↓ | Lottery bias |
| --- | ---: | ---: | ---: | ---: |
| Replay IQL | 3.611 | 3.596 | 0.1% | -0.021 |
| Recent | 0.593 | 0.360 | 11.0% | -0.018 |
| Optimism only | 1.923 | 3.575 | 68.0% | +2.449 |
| OODQ | 1.717 | 3.027 | 65.5% | +2.450 |
| Cross-fit | 1.550 | 2.408 | 11.0% | +0.009 |

### Sensitivity to optimism

Re-run the final command above with each beta. All rows reuse the replication
streams. These are exploratory comparisons, not an independent tuning set.

| Beta | Climbing optimal rate | MAE declining | Risky rate |
| ---: | ---: | ---: | ---: |
| 0 | 1.2% | 0.360 | 11.0% |
| 0.25 | 0.8% | 1.010 | 18.8% |
| 0.50 | 15.6% | 1.920 | 29.9% |
| 0.80 | 23.8% | 3.027 | 65.5% |
| 1 | 37.1% | 3.771 | 83.5% |

The recent estimate tracks policy changes well here. Maximizing over noisy
window means produces selection bias even without any teammate changes.
Cross-fitting reduces this bias in the stationary probe but also reduces
deterministic Climbing success to 13.3%. These tests do not establish
convergence, identify the source of drift, or validate a deep implementation.
Dense transition counts cost O(windows × replicas × states² × actions).
