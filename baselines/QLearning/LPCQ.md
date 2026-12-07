# LPCQ — Local Predictive Context Q-learning

Per-agent causal context for decentralised Q-learning, trained only from each
agent's own local data, with JaxMARL IQL's shared-Q convention. Three modes in
`lpcq_rnn.py` (`LPCQ_MODE`): **latent** (default, below), segment, parallel
(LILI/LIAM heads, documented further down). The CORRO version
(`ccrac_rnn.py`) is unchanged and stays the baseline.

## Latent mode: a discrete interaction mode in the value (no environment labels)

**Setting.** Agent i sees o_t, takes a_t, receives r_t and o_{t+1}. Its local
outcome distribution p(r_t, o_{t+1} | o_t, a_t) depends on what teammates and
opponents are doing, which i does not observe. We posit a latent discrete
interaction mode b ∈ {1..K} that explains this variation and is inferable from
i's own past transitions.

**Prior (context).** A per-agent GRU over past transitions only:
g_0 = 0, g_{t+1} = GRU_i(g_t, MLP_i([o_t, onehot a_t, r_t, o_{t+1}])),
c_t(b) = softmax(W_i g_t). Memory is cleared at an episode start and while the
focal unit is dead. c_t depends on transitions < t only (causal).

**Outcome model.** y_t = (r_t, Δo_t = o_{t+1} − o_t), normalised per agent with
stop-gradient batch statistics (std floor `LPCQ_NORM_EPS`). Per-agent decoder
p_θ(y | o, a, b): diagonal Gaussian, mean and log-variance (soft-clamped to
[`LPCQ_LOGVAR_MIN`, `LPCQ_LOGVAR_MAX`]) for each b. Deliberately **no history
input**: all history dependence must pass through b.

  L_model = − E_t[ log Σ_b c_t(b) p_θ(y_t | o_t, a_t, b) ] + λ · mean_i KL(c̄_i ‖ Uniform(K))

with c̄_i the agent's mean prior over its valid steps in the batch
(`LPCQ_KL_WEIGHT` = λ; prevents mode collapse across the batch without forcing
each c_t towards uniform).

**Posterior.** w_t(b) ∝ c_t(b) · p_θ(y_t | o_t, a_t, b)^{1/τ}
(`LPCQ_POST_TEMP` = τ), stop-gradient, used in training only (it sees the
outcome of step t).

**Value.** Q_ψ(h_t, a, b): CC-RAC's recurrent Q with the zero-delta
hypernetwork head evaluated on one-hot(b) for every b (K branches sharing the
recurrent core; at initialisation every branch equals IQL's head).
Acting: argmax_a Σ_b c_t(b) Q_ψ(h_t, a, b) over legal actions.

**TD.** a* = argmax_a Σ_b c_{t+1}(b) Q_ψ(h_{t+1}, a, b);
y_t = r_t + γ(1 − d_t) Σ_b c⁻_{t+1}(b) Q_ψ⁻(h_{t+1}, a*, b), with c⁻ from the
target context weights; d_t = episode end or focal death;

  L_TD = E_t[ Σ_b w_t(b) (Q_ψ(h_t, a_t, b) − y_t)² ].

TD trains ψ only; L_model trains the prior (GRU + W) and the decoder. Two
optimisers (Q: `LR`; prior/decoder: `LPCQ_AUX_LR`), clipped separately.

**Masks.** Reward is an outcome on every live step incl. the final one; Δo only
when o_{t+1} is stored, in t's episode, and the unit is alive at t+1 (the
auto-reset obs and a dead unit's zeroed obs are never outcomes); post-death
steps are excluded from TD and L_model.

**What it can and cannot claim.** With infinite capacity and prior weighting,
Σ_b c_t(b) Q_b is just another function of the history, so the expected-value
acting rule alone cannot beat a well-trained recurrent IQL. Any gain must come
from (i) posterior-weighted branch TD (hindsight credit to the mode that
explains the outcome) and (ii) the inductive bias of a small discrete
bottleneck learned from local outcomes. The ablations isolate these.
K = 1 is recurrent IQL with the same head (`LPCQ_K=1`).

**Ablations** (all `alg.` overrides of the preset):

| arm (run label) | override | isolates |
|---|---|---|
| `latent8` | (default) | full method |
| `latent1` | `LPCQ_K=1` | IQL with the same head |
| `noctx` | `LPCQ_USE_CONTEXT=False` | recurrent IQL with CC-RAC head |
| `latent8_unif` | `LPCQ_UNIFORM_PRIOR=True` | is the inferred prior needed |
| `latent8_tdprior` | `LPCQ_TD_WEIGHT=prior` | posterior vs prior credit |
| `latent8_tdmixture` | `LPCQ_TD_WEIGHT=mixture` | plain TD on the mixture value |
| `latent8_max` | `LPCQ_ACT=max` | max over b (DAC-like φ) vs expectation |
| `latent8_hist` | `LPCQ_DEC_HISTORY=True` | decoder may bypass b |
| `latent8` + `LPCQ_KL_WEIGHT=0` | | KL to uniform |

**Diagnostics** (logged every update; `eval_lpcq.py` on held-out episodes):
`latent_nll` under c_t vs `nll_uniform` vs `nll_marginal` (c̄) and
`latent_gain` = nll_marginal − nll (predictive gain of the context), mode usage
(`usage_max`), prior/posterior entropies, `post_agree`, `branch_spread` of
Q at the taken action; at eval, greedy flips under donor / uniform / one-hot
c = e_b, and paired win rates with the focal agent's c replaced.

Relation to DAC (arXiv 2509.15519): DAC learns m discrete contexts with a
Gumbel-softmax VAE over a k-step window of the full state, a context-
conditioned Q(s, a, c) and acts on max_c Q. Here the context is causal and
per-agent from local observations, the value is an expectation under the
inferred prior, credit goes through the posterior, and no full state is used.

## Files

| File | Role |
|---|---|
| `lpcq_rnn.py` | learner (`LPCQ` class: context GRU, Q, heads, losses, acting; `make_train`; save/load) |
| `lpcq_targets.py` | local target extraction, separate from the learner (SMAX unit-list adapter) |
| `config/alg/lpcq_rnn_smax.yaml` | SMAX `5m_vs_6m` preset (IQL `ql_rnn_smax` hyper-parameters) |
| `scripts/run_lpcq.py` | Hydra-free runner (Hydra's argparse breaks on Python 3.14): CSV metrics + inference weights |
| `scripts/verify_lpcq.py` | correctness checks (mapping, causality, rollout = replay, reload, locality, masks, latent) |
| `scripts/eval_lpcq.py` | held-out decoder comparison, donor-context flips, paired win rate |

## Parallel mode (LILI/LIAM heads, `LPCQ_MODE=parallel`)

* Context, per agent i: `c[i,0] = 0`; after each env step
  `c[i,t+1] = GRU_i(c[i,t], MLP_i([o, onehot(a), r, o']))`, raw local obs (no agent id),
  MLP 64, c 16. Memory (and the Q GRU state) is cleared at an episode start and
  while the focal unit is dead. Every stored rollout starts at an env reset
  (the learner resets the envs at each update, as `ccrac_rnn.py`), so the replay
  pass rebuilds the exact acting sequence; no sequence starts mid-episode.
* Acting: legal-action mask, `argmax_a Q(h, c, a)`, CC-RAC's zero-delta
  hypernetwork head. Exploration: IQL's epsilon schedule (no private ladder).
* TD: double Q; target contexts recomputed with the target context weights;
  terminal = episode end **or focal death** (no bootstrap, observed reward);
  transitions taken while the focal unit is already dead are masked; TD
  gradients stop at Q's context input. No return clamp in any arm.
* Heads read `(o_t, onehot(a_t), c_t)` only (two-layer MLPs, width 64).
  SMAX labels: reward (Huber), own health change (Huber), enemy visibility at
  t+1 (BCE); teammate attack class at t from the ally slot of o_{t+1}
  (cross-entropy, no-attack + one class per enemy, only for slots visible at t
  and t+1). Per-agent mean over each type's valid elements, then
  `w_r L_r + w_dyn mean(L_health, L_vis) + w_mate L_mate`.
* Masks: reward valid on every live step incl. the final one; next-obs terms
  masked at episode end (the auto-reset obs is never a label) and at the window
  end; on focal death the health term stays (health -> 0), visibility and
  teammate terms are masked; empty masks give zero loss and zero gradient.
* Two optimisers: Q (`LR`, clip `MAX_GRAD_NORM`) and context+decoders
  (`LPCQ_AUX_LR`, own clip), so auxiliary gradients never change Q's clipping.
* Context-free twin decoders `(o, a)` (`LPCQ_BASELINE_DECODERS`) trained on the
  same labels and masks, own parameters: the equally trained reference.
* Saved per seed: `<stem>.safetensors` (q, ctx, heads), `<stem>_config.yaml`,
  `<stem>_meta.json` (arm, dims, action layout, reward scale).

### SMAX attack-class mapping (validated by `verify_lpcq.py`)

Ally actions: 0-3 move, 4 stop, `5 + k` attack enemy k. SMAX stores the attack
action as the raw action if > 4 else 0, and exposes it in ally slot feature 5
as `prev_attack / (num_ally_actions - 1)`. Decode `idx = round(f * 10)` on
5m_vs_6m; class 0 if idx = 0 else `idx - 4`. Ally slots are the other allies in
increasing unit index; presence = any unit-type bit.

## Commands

Run from the repo root (WSL venv used here: `/root/jaxmarl_venv`, with
`XLA_PYTHON_CLIENT_PREALLOCATE=false`). On a 4 GB GPU use `alg.BUFFER_SIZE=640`;
the preset's 5000 rollouts need about 2 GB for observations alone.

Train (one arm; repeat with the arm overrides and several `--seed0`):

```
python baselines/QLearning/scripts/run_lpcq.py --preset lpcq_rnn_smax --seeds 1 --seed0 0 \
    --out results/lpcq/latent8_s0.csv --save models/lpcq
# latent ablations: see the table above (e.g. alg.LPCQ_K=1, alg.LPCQ_TD_WEIGHT=prior)
# other modes: alg.LPCQ_MODE=segment | alg.LPCQ_MODE=parallel
#   (parallel arms: alg.LPCQ_USE_CONTEXT=False | alg.LPCQ_LIAM=False | alg.LPCQ_LILI=False)
# Hydra entry point (Python <= 3.13): python baselines/QLearning/lpcq_rnn.py +alg=lpcq_rnn_smax
```

Verify (random weights, or saved weights; any mode via `alg.LPCQ_MODE=...`):

```
python baselines/QLearning/scripts/verify_lpcq.py
python baselines/QLearning/scripts/verify_lpcq.py alg.LPCQ_MODE=parallel
python baselines/QLearning/scripts/verify_lpcq.py --weights models/lpcq/HeuristicEnemySMAX_5m_vs_6m/<stem>
```

Evaluate (one stem per training seed):

```
python baselines/QLearning/scripts/eval_lpcq.py --episodes 256 --out results/lpcq/eval.json \
    --weights models/lpcq/HeuristicEnemySMAX_5m_vs_6m/<stem_seed0> [<stem_seed1> ...]
```

## MATE 4v2-9 camera adapter (mapping only — separate port)

Not implemented: the camera wrapper lives in the separate checkout
`RAC_code/src/envs/mate_env/mate.py` (PyMARL, NumPy), not in JaxMARL. A working
SMAX adapter is not a MATE implementation. Mapping for the port, from the
official layout (docs, observations page) and that wrapper:

* Wrapper order: `DiscreteCamera(levels)` -> `MultiCamera` -> optional
  `RelativeCoordinates` -> optional `RescaledObservation` -> optional
  repeated/coverage reward; frame skip summed in `step()`. Labels must be read
  from **this wrapped** observation.
* Camera obs (length `22 + 5 N_T + 4 N_O + 7 N_C`): preserved `[0:13]`
  (`[3]` = own camera index), own state `[13:22]`, targets 5 each (4 public +
  flag), obstacles 4 each (3 + flag), teammate cameras 7 each starting at
  `22 + 5 N_T + 4 N_O`: `x, y, r, R_s cos(phi), R_s sin(phi), theta, flag`.
  The camera list includes itself: exclude slot `obs[3]`.
* LILI head: reward = the scalar the wrapper delivers (in this wrapper the
  **team mean** of fragment rewards, summed over the frame skip, identical for
  all cameras: a shared team reward is a valid label, but it is not a
  per-camera reward); dynamics = own target-visibility flags at t+1
  (`obs[22 + 5k + 4]`, BCE).
* LIAM head: for a teammate camera d (not self) with flag 1 at t and t+1,
  heading change `wrap(atan2(s', c') - atan2(s, c))` from entries 3-4 (or the
  sin/cos pair of the change), optionally `theta' - theta` (entry 5). Labels
  span one decision interval including the frame skip.
* Open points to settle against the installed `mate` package before coding:
  whether `RelativeCoordinates` only translates or also rotates/changes the
  angle entries, and what `RescaledObservation` does to the cos/sin and theta
  entries (the docs give neither formula). Required test: a stationary
  teammate must give a zero heading-change label while the focal camera turns.
  If the wrapped observation does not expose the needed features, report it;
  substituting a teammate's private action changes the information protocol.

## Completed vs planned

Completed (latent mode, pipeline checks only, not evidence):

* `verify_lpcq.py`: 0 failures on random weights in all three modes and on the
  trained latent smoke checkpoint.
* Smoke train, SMAX 5m_vs_6m, 1 seed, 80 updates (164k env steps,
  `BUFFER_SIZE=640`, learning from update ~32), 527 s on a 4 GB GPU: all losses
  finite; over the learning updates `latent_gain` (NLL under c̄ minus under
  c_t) rose 0.03 -> 0.49 nats/step, max mode usage 0.16 -> 0.25, prior entropy
  2.06 -> 1.67 (of ln 8 = 2.08), branch spread 0.02 -> 0.35. Win rate 0 (far
  too short to learn 5m_vs_6m).
* `eval_lpcq.py` on that checkpoint (32-64 episodes): identity swap reproduces
  actions exactly; held-out NLL gain of c_t over c̄ 0.51; greedy flips under
  donor c 1.9 %, uniform c 7 %, one-hot c 9-33 % depending on b.

Planned, not measured:

* Latent ablation table (above), matched seeds and budget, several training
  seeds, full 1e7-step runs; the parallel-mode 4-arm comparison
  (no context / LILI / LIAM / both).
* Comparison with CORRO (`ccrac_rnn.py`) under the same shared-Q protocol.
  Note: `ccrac_rnn.py` treats terminal/death differently (it bootstraps
  through an episode end for units alive at the end, and does not mask
  post-death transitions), so a fair CORRO arm needs the LPCQ TD convention
  ported, or CORRO's context plugged into `lpcq_rnn.py`.
* Held-out decoder benefit, donor-context flips and paired win rates on
  trained policies (`eval_lpcq.py`), with seed variability.
* MATE port.
