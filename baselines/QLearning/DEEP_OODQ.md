# Recurrent HQL and OODQ

Both learners use the IQL GRU, epsilon-greedy exploration, uniform trajectory
sampling, Double Q targets, target schedule, previous-action input and optimizer.
Each agent has its own Q parameters. As in this repository's independent IQL,
the optimizer clips the joint gradient norm. The learners use local inputs,
their own actions and rewards, the terminal mask and the local collection
clock. Neither learner needs a teammate action, joint state or policy label.

## Hysteretic Q-learning

For TD error `delta = y - Q(h,a)`, minimize the squared error with weight 1 for
nonnegative errors and `HQL_NEGATIVE_WEIGHT` (default 0.1) for negative errors.
This uses the ratio of the two tabular rates in [the matrix comparison](tabular/COMPARISON.md).
With RAdam this scales the gradient before the optimizer. It does not imply a
fixed ratio of parameter changes. A weight of 1 recovers IQL.

## Optimistic Off-Dynamics Q-learning

Each replay trajectory carries its collection update. Divide the occupied
replay span into `OODQ_WINDOWS` chronological bins (default 4, newest first).
Each training minibatch supplies an empirical sample of those bins. Compute
the following statistics separately per agent and exact local observation
and current action, excluding masked transitions. The GRU still sees the
history and the previous action. Only the grouping key omits them.

1. Compute all Double Q targets with the same online and frozen networks.
2. For a pair with N occurrences in the minibatch, compute the count n and
   mean target per bin. Bins with fewer than `OODQ_MIN_COUNT` samples
   (default 5) cannot be selected.
3. The current component assigns weight N/n to samples in the newest bin
   and zero elsewhere. Fall back to unit weights if that bin is ineligible.
4. The optimistic component applies the same rule to the eligible bin with
   highest mean target. Prefer the newest on ties. If no bin qualifies, use
   unit weights.
5. Mix the two weights with `OODQ_BETA` (default 0.8 on the optimistic
   component). Stop the gradient through the weights and target and
   minimize the weighted squared TD error.

The weights for each pair sum to N. Their weighted mean target agrees
with [the tabular operator](tabular/README.md) on the same empirical data.
The recurrent function approximator can predict different values for
histories with the same observation. Pooling such histories is an
approximation. The estimated bin means depend on the sampled trajectories
and the bins cover an expanding span until replay fills. With a single
bin or no recurring observations, weights reduce to 1. The metric
`td_reweighted_fraction` reports the fraction of transition slots whose
weights differ from 1, averaged over the update's epochs. Use it to check
support, particularly on high-dimensional or continuous observations.
This implements fixed optimism, without adaptive confidence or a causal
classifier for teammate changes.

## Running the learners

From the repository root, choose the MPP, matrix, LBF or SMAX preset.
The MPP preset inherits the original respawn behavior. The explicit Hydra
override below selects the no-respawn variant.

```bash
python baselines/QLearning/hql_rnn.py +alg=hql_rnn_mpp +alg.ENV_KWARGS.respawn_on_capture=false
python baselines/QLearning/oodq_rnn.py +alg=oodq_rnn_mpp +alg.ENV_KWARGS.respawn_on_capture=false
python -m pytest -q tests/test_modified_predator_prey.py baselines/QLearning/scripts/check_oodq_hql.py baselines/QLearning/scripts/check_bql_ma2ql.py
```

## Comparing algorithms on MPP

The comparison runner sets `respawn_on_capture=False` for all methods. A
capture leaves the prey in place. Keeping it surrounded earns another
reward each step. For the default two predators and one prey on a 5x5 map,
a joint capture earns 1 and a sole hunt costs 0.5. An episode lasts 100
steps. The runner checks the reward identity at each evaluation.

```bash
python baselines/QLearning/scripts/compare_no_respawn.py --pilot --out results/mpp-pilot
python baselines/QLearning/scripts/summarize_no_respawn.py results/mpp-pilot
python baselines/QLearning/scripts/compare_no_respawn.py --out results/mpp-full
```

The default method list is IQL, I2Q, RAC, HQL, OODQ and BQL. Select subsets
with `--methods`, `--seeds` and `--penalty`. The runner calls each original
training function with a direct PRNG key from the top-level run seed.
Different algorithms may split their keys differently. Each file records
the seed, composed configuration and all fresh greedy evaluation points.
Existing run files are protected against accidental overwrite.

| Setting | Pilot | Full MPP preset |
|---|---:|---:|
| Requested environment steps | 323,200 | 3,050,000 |
| Epsilon decay steps | 161,600 | 1,500,000 |
| Episodes per batch | 16 | 32 |
| Gradient epochs per rollout | 2 | 8 |

The MPP rollout collects 101 steps per environment for 100 TD transitions.
Training rounds down to whole rollouts. Evaluation reports the last
scheduled checkpoint, which may precede the final update in the full
preset. Each pilot run has 400 updates, 770 gradient steps and 20 greedy
evaluations of 64 episodes each. The final five evaluations span
258,560 to 323,200 environment steps. Treat the pilot as an early learning
comparison. It does not establish converged performance.
