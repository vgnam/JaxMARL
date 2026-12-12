# Audit of CC-RAC (CORRO version), 2026-12-13

Scope: `D:/JaxMARL/baselines/QLearning/ccrac_rnn.py` (branch `ccrac`, 1331 lines), presets
`config/alg/ccrac_rnn_{lbf,mpp}.yaml`, compared with `iql_rnn.py` and with CORRO (Yuan & Lu 2022,
arXiv 2206.10442). I only read code. I trained nothing. I also parsed the existing offline W&B logs (no
training) to check each claim against the logged diagnostics:

- `results/ccrac_kaggle/lbf_nam_corro-orig-3p`: CVAE negatives, older version without rounding,
  snapping or duplicate dropping, shared context network.
- `results/ccrac_kaggle/lbf_3p-corro`: reward-randomised negatives.
- `results/kaggle_lbf_5m_ccrac/*`: the current version, with KAPPA and ACT_MAX.
- `.claude/worktrees/approach-evaluation-25016f/results/own_ind_kaggle/hcrac-ccrac-lbf-10x10`: the
  current version, per agent, LBF 10x10-3p-3f.
- `results/ccrac_inference_pilot/*/inference.json`: the context-swap pilot.

The parser is in the scratchpad (`rd.py`). It is a minimal protobuf reader, because the wandb package
is not installed on this machine.

## TL;DR

1. **The context collapses, and the contrastive loss allows it (design flaw, confirmed by the code
   and the logs).**
   - All positives are real transitions and all negatives are CVAE samples.
   - No term in the loss pushes apart real transitions from *different* episodes.
   - So "z = v for every real transition, z = -v for every generated one" reaches loss
     log(1 + 16 e^{-20}) ≈ 3e-8 and 100% accuracy without encoding anything about teammates.
   - The logs show this collapse in every CORRO/LBF run: ||c_t|| = 0.82-0.96. That is the norm of
     an average of *unit* vectors, so the embeddings within an episode are nearly parallel. The
     batch std of c is only 0.03-0.09 per dimension, so contexts of different episodes have cosine
     ≈ 0.95+.
   - InfoNCE accuracy measures how well the encoder tells real from generated, not how much it knows
     about teammates.
2. **For most anchors the CORRO premise does not hold in LBF (design flaw, confirmed).**
   - p(r, o' | o, a) is a point mass whenever no teammate is near.
   - In the current version, after duplicates are dropped, every surviving negative of such an anchor
     is an *impossible* transition.
   - Log evidence: `ccrac_corro_neg_dup` reaches 0.85. On full-obs 8x8 only 30% of anchor rows keep
     any negative (`ccrac_corro_rows` 0.30).
3. **The negatives never carry an alternative reward (design flaw, confirmed).**
   - The CVAE is an unweighted unit-variance Gaussian over [r, o'] (19 dims), so the reward
     dimension's share of the ELBO is negligible.
   - `ccrac_corro_neg_r_std` = 0 to 0.02 in every run. With snapping it is exactly 0 in most runs.
   - The shared team reward, the main teammate signal in LBF (and the only one in MPP, where the
     teammate is not in the obs), is therefore absent from the contrast.
4. **The negative probe R^2 tells you nothing at this batch size (probe design flaw, confirmed by
   simulation).**
   - The probe is fitted on 16 episodes and scored on 16. For a null signal it gives -0.1 to -0.9.
   - It stays negative even when one context direction carries a deterministic signal as large as
     the nuisance (simulation below).
   - The logged -0.13 to -0.5 is what a collapsed, low-variance context produces.
5. **The context-swap symptom is misread (evidence correction).**
   - The pilot ran 160k steps (3% of the 5M budget), with greedy return 0.13 / 0.09.
   - The swap changes **40% of the actions** (`action_change` 0.400, CI [0.394, 0.406]) but not the
     return.
   - So Q does *not* ignore c. The residual variation of a collapsed context acts as an action
     perturbation among nearly tied Q-values. It is not evidence that the hypernetwork head is
     insensitive.
6. **PRIVATE_EPS cost is fully explained by its schedule.**
   - With the default `PRIVATE_EPS_ANNEAL: 0`, mean ε is 0.15 for the whole run (logged
     `ccrac_eps` 0.13-0.16) against 0.05 for the control.
   - During the ε = 1 phase, level-0 agents (1/8 of agent-episodes) act greedily and the mean ε is
     only 0.5.
   - The same-code control already isolates this cost: 0.848 → 0.730.
7. **No indexing or leakage bug.** I checked off-by-one, resets, masking, agent-id slicing, target
   contexts and the snap/duplicate shapes end to end; details in §4. Smaller fairness issues are in
   §3: the batch-dependent target clamp and the head init make the "context-off control" differ from
   `iql_rnn.py`; global grad-norm clipping is shared with the CVAE and InfoNCE gradients.

## 1. Evidence from the logs

Each value is from the end of training unless noted; the ranges span seeds.

| run group | ||c_t|| | std of c over batch (per dim) | NCE acc | neg_dup | rows kept | neg r std | probe mates R^2 |
|---|---|---|---|---|---|---|---|
| corro-orig, 3p full | 0.94 | 0.08-0.14 | 0.99 | n/a | 1.0 | 0.005-0.007 | -0.52 to -0.78 |
| corro-orig, 3p sight 2 | 0.95 | 0.024-0.034 | 0.994-0.997 | n/a | 1.0 | 0.015-0.019 | -0.17 to -0.19 |
| reward-neg, 3p sight 2 | 0.90-0.91 | 0.043-0.053 | 0.955 | n/a | 0.98 | n/a | -0.24 to -0.42 |
| current, 8x8-2p full obs (KAPPA+ACT_MAX) | 0.78-0.88 | 0.11-0.14 | 0.85-0.91 | 0.48-0.86 | **0.24-0.87** | **0** | n/a |
| current, 8x8-2p sight 2 (KAPPA+ACT_MAX) | 0.83 | 0.076-0.079 | 0.76-0.79 | 0.37-0.40 | 0.94 | 0.003-0.006 | n/a |
| current per-agent, 10x10-3p sight 2 | 0.82-0.86 | 0.053-0.091 | 0.58-0.65 | 0.25-0.40 | 0.96-0.98 | 0.002-0.010 | n/a |

Reading: in every version the context is a nearly constant vector, with ~5% residual variation. The
per-agent current version has a better CVAE (more duplicates, so fewer easy fakes), and its NCE
accuracy falls to 0.58-0.65. **Accuracy tracks CVAE quality, not teammate information.** The
0.93-0.999 in the symptom list comes from the older runs, whose CVAE produced unrounded and easily
spotted negatives.

## 2. Findings, most severe first

### F1. The InfoNCE has a zero-information global optimum: real-vs-generated detection
- **Severity:** design flaw. **Confidence:** high (follows from the loss; the logs confirm the
  collapse).
- **Where:** `corro_loss`, lines 523-603. Positive `xp = gather_steps(x, tp)` (real, same episode,
  l.550). Negatives `xn = [sa_k, gen]` (generated, l.559-560). Score cos/τ (l.590-591).
- **What is wrong:** each anchor's softmax contains one real candidate (the positive) and K generated
  ones. Nothing in the loss compares real transitions of episode A with real transitions of
  episode B. Uniformity is enforced only against the CVAE's outputs. Any encoder that maps the real
  support to one direction and generated samples elsewhere is optimal:
  L = log(1 + K e^{-2/τ}) ≈ 3e-8 with K = 16, τ = 0.1.
- **Why the CVAE samples are separable here:**
  - The decoder *mean* is used as the sample (`cvae_sample`, l.507-511; no observation noise).
  - The rounding is per dimension, so "missing entity" triplets (-1, -1, 0) get partially overwritten.
  - Rows, columns and levels of different modes get mixed.
  - Own-level and food-level fields can be altered.
  - None of this ever happens in real LBF transitions, so "is o' consistent with (o, a, r)" is a
    simple function of x.
- **Contrast with CORRO:** CORRO pre-trains the CVAE and freezes it (Algorithm 1, stage A) before
  training the encoder, on MuJoCo tasks where every transition's (r, s') depends on the task. Here
  the CVAE is trained concurrently (l.1075-1078) on the same minibatch. The negatives are a moving,
  imperfect generator that the encoder can chase.
- **Effect:** c_t = attention-weighted mean of nearly identical unit vectors ≈ v (||c|| ≈ 0.9).
  The probe finds no teammate level. Swapping contexts swaps two nearly equal vectors. The small
  residual variation is driven by whichever CVAE artefacts the encoder currently tracks. It is
  non-stationary input noise for the hypernetwork head, which plausibly explains part of
  "context variants < control" (first CORRO without PRIVATE_EPS 0.744 vs 0.848).
- **Correction to the hypothesis in the brief:** "per-episode constants solve the task" does **not**
  apply to the current loss.
  - The negatives share the anchor's o_t, so own level, food levels and food positions in o are
    identical across positive and negatives.
  - The CVAE copies them into o'* when it is accurate. When it is not, the mismatch is just one
    more real/fake cue.
  - The episode-constant shortcut becomes *the* shortcut as soon as real cross-episode negatives
    are added (the obvious fix). See §5 for why the fix must also strip those features.

### F2. Most anchors have a deterministic outcome: their negatives are impossible transitions
- **Severity:** design flaw. **Confidence:** high (code plus logs; the fraction is from a
  uniform-placement estimate).
- **Where:** `corro_loss` l.561-564 (`dup`, `neg_ok`) with `CCRAC_CVAE_DROP_DUP: True` in the LBF
  preset.
- **What happens:** in LBF the own move, the food layout and every non-teammate field of o' are
  deterministic given (o, a). o' and r become stochastic given (o, a) only through:
  - a teammate inside or entering the window (Chebyshev distance ≤ 3);
  - movement collisions;
  - teammates loading food elsewhere, which shows up in the shared reward.
- **How often:** under uniform placement on 10x10 with 3 agents, P(no teammate within distance 3)
  = 0.46 and P(a teammate in the 5x5 view) = 0.33 (scratch simulation).
- **Consequence:**
  - For the deterministic anchors, a good CVAE produces the real (r, o') (a duplicate, dropped), and
    every surviving negative is an impossible transition.
  - On those rows the loss is pure plausibility checking.
  - When all K are duplicates the row is removed. That is why `ccrac_corro_rows` falls to 0.24-0.47
    on full-obs 8x8-2p, where `neg_dup` = 0.77-0.86.
  - The rows that remain informative are the minority where teammates matter. Even there the
    positive is an unrelated transition of the episode, so the only usable signal is episode-level
    consistency of teammate behaviour. That signal is weak (F5).

### F3. The reward channel is missing from the negatives; the CVAE ignores r
- **Severity:** design flaw. **Confidence:** high (code plus logs).
- **Where:**
  - `cvae_loss` l.482: `recon = ((pred - target)**2).sum(-1)` gives unit variance and equal weight
    to r and to 18 obs dims whose values reach about 6.
  - `cvae_sample` l.514-520 snaps r* to the nearest batch reward value.
- **What happens:**
  - LBF rewards are ≤ ~0.33 and rare, so their squared error is ~1e-3 (logged `ccrac_cvae_r_mse`
    0.0003-0.0018) against an obs reconstruction error of ~1.
  - The 8 latent dims (free bits 0.5) are spent on o'.
  - r* is the conditional mean ≈ 0, and snapping makes it exactly the most common value.
  - Logged `ccrac_corro_neg_r_std`: exactly 0 in most current runs, at most 0.02 anywhere.
- **Consequence:** the contrast never asks "would a *different team reward* be plausible here?"
  Yet in shared-reward LBF the reward is the only way to sense teammates outside the 5x5 window.
  - **MPP is worse.** The teammate is absent from the `dac` obs, so its only footprint is r.
  - The MPP preset has `CVAE_ROUND_OBS: False`, `SNAP: False` and `FREE_BITS: 0`. Its negatives are
    continuous decoder means off the 0.2 obs lattice, which a linear feature detects.
  - `ROUND_OBS` cannot be switched on for MPP: it rounds to integers and would destroy the
    0.2-lattice obs.
  - On MPP, CC-RAC's contrast can therefore only learn "real vs generated".

### F4. The probe cannot detect a moderate signal; its negative values are expected
- **Severity:** diagnostic design flaw. **Confidence:** high (simulation).
- **Where:** l.1091-1107 and `ridge_r2` l.286-299.
- **What is wrong:**
  - The fit uses the first B/2 = 16 trajectories (≈ 16 episodes, because NUM_STEPS = 51 gives one
    episode per trajectory) and scores on the other 16.
  - The target (mean teammate ε-level) is constant per episode and c_t is a running mean, so the
    ~800 rows are 16 effective samples for 17 parameters.
  - The fit and test means differ by sampling noise alone, which costs about -2/16 even with zero
    features.
- **Simulation** (`probe2.py`): 16 + 16 episodes, 49 rows each, d = 16, λ = 1, nuisance std 0.1 per
  dimension.

  | setting | median held-out R^2 |
  |---|---|
  | null signal | -0.91 |
  | null signal, nuisance std 0.01 (collapsed context) | -0.09 to -0.18 |
  | one direction with signal std 0.1 (equal to the nuisance) | **-0.33** |
  | signal std 0.2 | +0.27 |

- The logged -0.13 to -0.19 for sight 2 matches a collapsed, low-variance context. The per-batch R^2
  is then averaged over batches, so the heavy negative tail dominates.
- The probe still cannot certify information when the context is *not* collapsed. Fix in §5 (P1).
- Nit: the intercept column is penalised by λ (l.292). Negligible with ~800 rows.

### F5. The latent the probe targets is barely identifiable even for a perfect encoder
- **Severity:** design flaw in the experiment. **Confidence:** medium (back-of-envelope).
- **No latent without PRIVATE_EPS:** with `PRIVATE_EPS: False` (the default and the best-scoring
  setting), teammates run the same network with the same ε in every episode. No per-episode
  teammate "task" exists apart from teammates' positions and levels, which are observable when in
  view and are partial-observability state that the GRU already tracks. The CMDP framing has no
  object here, which by itself makes a necessary context unlikely on this task.
- **Weak latent with PRIVATE_EPS:** the latent is the teammates' ε ∈ {0, …, 0.3}, with std 0.098.
  A random teammate action looks like a greedy one unless the agent can predict the teammate's
  greedy action.
  - Take an *oracle* that is told which visible teammate steps were random.
  - With ~16 visible steps per episode (33% of 50) it estimates ε with variance ε(1-ε)/16, giving
    R^2 ≤ 0.57.
  - At a typical prefix (~8 visible steps) the bound is R^2 ≤ 0.40.
  - A real encoder without a model of the teammate policy gets far less.
- So "probe R^2 should rise" was an unrealistic success criterion for this benchmark, independently
  of F1-F4.

### F6. The context-swap pilot does not show that Q ignores c
- **Severity:** evidence correction. **Confidence:** high
  (`results/ccrac_inference_pilot/*/inference.json`).
- **Facts:** `train_steps` 159936, own return 0.133 (baseline) and 0.092 (TD-encoder), paired
  difference 0.0017 [-0.003, 0.007], `action_change` 0.400 / 0.390.
- **Reading:** the context moves 40% of greedy decisions, so the hypernetwork head is sensitive to c.
  Early in training the Q-gaps are tiny, so a perturbed argmax costs little return. The pilot says
  "c acts as noise at 3% of training". It does not say "Q is insensitive to c".
- **Related, and dropped:** I checked whether the zero-delta init (`w_delta`, `b_delta` = 0,
  l.174-176) blocks the TD gradient to the aggregator.
  - dq/dc is exactly 0 at step 0.
  - `w_delta` gets a nonzero gradient ∝ relu(Dense(c)) ⊗ h ⊗ δ from the first update, so the path
    opens within a few steps.
  - The 40% action change confirms it is open. Not a cause.

### F7. PRIVATE_EPS changes the exploration schedule, not just its distribution
- **Severity:** design flaw / unfair control. **Confidence:** high (code plus logged `ccrac_eps`).
- **Where:** l.923-925: `eps = level/(K-1) * max(eps_s, cap)`, with `PRIVATE_EPS_ANNEAL: 0`
  (the preset default), so cap = 0.3 for the whole run.
- **What happens:**
  - Mean ε is 0.15 for the whole run (logged 0.13-0.16), against 0.05 for the control.
  - With 3 agents, P(all act on their policy at a step) ≈ 0.875^3 = 0.67 against 0.96^3 = 0.88,
    counting a random action as off-policy with probability 5/6.
  - During the ε = 1 phase the ladder gives mean ε 0.5, and level-0 agents act fully greedily, so
    early exploration is halved.
- That is the 0.848 → 0.730 drop of the context-off + PRIVATE_EPS control. A fair ladder must match
  the control's mean-ε schedule: scale the levels so that E[ε_i] = eps_s(t).

### F8. Context-off control ≠ `iql_rnn.py`
- **Severity:** unfair comparison (nit for within-file claims, real for claims against IQL).
- **Confidence:** high (code).
- **Differences:**
  - `TWIN_TARGET_CLAMP: True` (l.1059-1060) clips every TD target to
    [min(0, min G), max(0, max G)] of the realised discounted returns-to-go *in the current batch*.
    `iql_rnn.py` has no clamp. When no episode in a batch succeeds, the upper bound falls below the
    true value of good states (a pessimistic, batch-dependent bias). When Q overestimates, the clamp
    acts as a regulariser.
  - Head init: `w_base` uniform ±1/√H (l.170-175) against orthogonal(1.0) in `RNNQNetwork`.
  - The LBF preset decays ε over 10% of updates (500k steps). `ql_rnn_lbf.yaml` uses
    `EPS_DECAY_STEPS: 50000`, so check that the W&B IQL baselines were rerun with matching flags.
- **Consequence:** 0.848 (the control) cannot be compared with external IQL numbers (0.764
  per-agent Adam, 0.478 jax_lbf full obs). Every "context helps / hurts" claim has to use the
  in-file control with identical flags, which the user already does for LBF sight 2.

### F9. One global grad-norm clip over Q, encoder, aggregator and CVAE
- **Severity:** possible confound. **Confidence:** low-medium (not measurable without logs).
- **Where:** `make_optimizer` l.649-659 is applied to the whole `{"q", "ctx"}` tree with one
  `clip_by_global_norm(10)`.
- **What can happen:**
  - The CVAE reconstruction (squared error summed over 19 dims, with values up to 6) and the τ = 0.1
    InfoNCE produce gradients that are large compared with the LBF TD gradient (td_loss ~1e-3).
  - When they exceed the norm, Q's step is scaled down on those updates.
  - RAdam normalises per parameter, so only the *fluctuation* of the clip factor matters, which
    limits the effect.
- **Fix:** log the per-group norms, or use `optax.multi_transform` with separate clips. This is
  cheap to rule out.

### F10. Nits
- **KAPPA bank:** `ctx_state["bank"]` holds *online* contexts that are pushed (l.1112) and then
  evaluated by the *target* Q head (l.1028-1031). The bank term `v_opt` is a plain max (not
  double-Q), so with an uninformative c it is pure overestimation. This explains the KAPPA/ACT_MAX
  failures (0.014 on 8x8 full obs).
- **Shaped reward:** the acting context at test uses unshaped `rew` (l.1216), while training uses
  shaped rewards (l.936). This matters only when reward shaping is on.
- **Reward randomisation:** `CCRAC_CORRO_NEG=reward` (l.570-587) has the same structure as F1, with
  real positives and fake negatives (implausible r for (o, o')).

## 3. Code paths verified correct (no bug)

- **c_t uses only s < t:**
  - In training, the scan emits `(n_sum, d_sum)` *before* adding step t (l.444).
  - When acting, `ctx_carry_step` adds transition t-1 → t, then returns c (l.851-863).
  - Both reset at `ep_dones[t]` and give c = 0 at an episode start.
- **Last transition of an episode** (o' = reset obs): it is marked invalid (l.421-425) and never an
  anchor, positive or CVAE target. It enters the running sum but the sum is cleared at the next
  step, both when acting (`push = has_prev & ~ep_start`) and in training.
- **Agent id:** `CTRolloutManager._preprocess_obs` appends the id *after* the obs, so `[..., :core_dim]`
  removes it. The ctx input is built from raw obs before the last action is appended.
- **Target network:** `target_contexts` come from `tp["ctx"]` and are used with `tp["q"]`, so the
  target is self-consistent (l.1004-1009). Dropout uses one mask per (agent, trajectory), shared by
  online and target.
- **TD indices:** `_rewards[:, :-1] + (1 - _dones[:, 1:]) γ v_next[:, 1:]` with the double-Q argmax
  from online Q. This is identical to `iql_rnn.py` with `CORRECT_DONE_INDEX=True`.
- **InfoNCE masking:** anchors and positives are restricted to valid steps of the same segment with
  t' ≠ t. Rows without a positive or without any negative are excluded. The -inf handling is right.
- **Shapes:** checked `gather_steps`, the snap broadcast (`values[lead]` → (N, 1, 1, 1, U)), the
  `dup` comparison and the first-occurrence logic of `reward_values`.
- **Acting vs training transitions:** same action (the chosen one, not the env-coerced NONE), same
  scaled and shaped reward, same obs slice.

## 4. Why TD gains nothing from c, and why the variants lose

1. c is ≈ constant (F1-F3). The little it varies is CVAE-artefact noise that moves over training, so
   at best Q learns to ignore it and at worst it perturbs actions (F6, 40%).
2. **Redundancy.** Even an informative c_t is a function of the history the GRU already reads (CAC
   theory, see 00_context). One exception: c sees past *rewards* and the Q input does not
   (`with_last_action` appends only the action). This reward channel is exactly what F3 removes from
   the contrast. CORRO conditions a *Markov* policy π(a | s, z), so there z is the only memory. Here
   the GRU subsumes it.
3. **Accounting for the gap to the control** (0.848):
   - ≈ 0.12 from the PRIVATE_EPS schedule (F7);
   - ≈ 0.10 from the context path itself (CORRO without PRIVATE_EPS 0.744), plausibly from
     non-stationary context noise and possibly from shared clipping (F9);
   - the KAPPA/ACT_MAX variants add pure max-over-noise optimism (F10).

## 5. Fixes

Each fix comes with the smallest ablation that tests it. Run them in order: each step's diagnostic
decides whether the next is worth running.

### D0. Free diagnostics on existing runs or checkpoints (no new training)
- **Collapse check.** Report the ratio ||std of c over episodes|| / ||mean c||. It is ≈ 0.05-0.15 in
  all current runs; anything below ~0.3 means collapsed.
- **Shortcut test.** Recompute NCE accuracy with the positive replaced by a real transition from a
  *different* episode. If accuracy stays ≈ the same, the encoder is a real/fake detector (F1).
- **Retrieval test.** Rank, for each anchor, its same-episode real transitions against real
  transitions of other episodes. Chance-level retrieval means no episode information.
- **Swap pilot at convergence.** Rerun the swap pilot on the 5M checkpoints rather than at 160k
  steps, and report action change *and* return.

### C1. Make the contrast solvable only with teammate information (core fix)
1. **Real negatives from other episodes.** Add the (B-1) other trajectories' real transitions to each
   anchor's softmax (in-batch negatives). Keep CVAE negatives only as optional extra hard negatives.
   This removes the zero-information optimum of F1, because real data of different episodes must now
   be pushed apart.
2. **Teammate-only view to block the episode-identity shortcut** that step 1 creates (own level,
   food levels and positions, own window coordinates are all per-episode constants). Feed the encoder:
   - for each teammate slot visible in both o and o': its displacement Δ(row, col) and its level;
   - appear/disappear flags of teammates at the window edge;
   - flags for foods that vanished while the agent did not load;
   - the reward residual r − r̂_own(o, a), where r̂_own is a small regressor on (o, a) trained on the
     agent's own data.
   Leave out absolute positions, food levels and own level.
   - Teammate levels are episode constants, but they are *teammate* information. Keep them in one
     arm and drop them in another, to see whether the context only memorises who the teammates are.
3. **Positives with more signal.** Use window-level embeddings (k = 5-10 consecutive transitions,
   with the teammate view) as anchor and positive units, from disjoint windows of the same episode.
   Single transitions where no teammate is visible carry nothing, so mask anchors with no teammate
   feature (no visible teammate and zero reward residual).
4. **"Same teammate configuration across episodes".** In DTDE the agent has no label for it, and
   using the teammates' private ε as a label would leak. The only label-free substitute is temporal
   (disjoint windows of the same episode, item 3). This is why the benchmark itself needs persistent
   per-episode teammate types (see 5.4).
5. **If CVAE negatives stay:**
   - pre-train and freeze the CVAE as CORRO does, or update it slowly with a lagged copy;
   - sample o' from the decoder with noise rather than the mean;
   - give r its own likelihood term (categorical over the batch's reward values, or a learned σ_r);
   - drop the per-dimension rounding;
   - add a **real-vs-generated control**: a linear classifier on frozen z separating real from
     generated transitions. If it is near 100% while cross-episode retrieval is at chance, the
     shortcut is active.
- **Minimal ablation, on LBF 10x10-3p sight 2 with PRIVATE_EPS on and a matched-mean ladder (5.3):**
  - (a) current loss;
  - (b) in-batch real negatives, full x;
  - (c) (b) + teammate view;
  - (d) (c) + window units.
- **Expected:**
  - (b) gives high accuracy and high retrieval, but a probe for own level or food levels lights up
    (episode-constant shortcut);
  - (c) gives lower accuracy, and only teammate probes should be above the null;
  - (d) improves on (c).

### C2. Make TD depend on c
- **Predictive auxiliary that gives c an identifiable target**, in place of or in addition to the NCE.
  - From [c_t, o_t, a_t], predict next-step teammate quantities that the agent observes: Δ of
    visible teammates, teammate appear/disappear, and the reward residual sign.
  - Train it on the encoder and aggregator, not on Q. Because it conditions on (o_t, a_t), own
    behaviour cancels out, and c must carry teammate tendencies.
  - It also shows directly whether c helps (prediction NLL with c against with c = 0).
- **Necessity by architecture.**
  - Q(o_t, a_{t-1}, c_t) with an MLP and no GRU (CORRO-faithful), against GRU-IQL and against the
    MLP with c = 0.
  - A softer variant keeps the GRU but truncates its memory (reset every k = 5 steps) while c spans
    the episode.
  - If c is informative, the MLP+c arm must beat MLP+0 by a wide margin and approach GRU-IQL. If not,
    CORRO-c carries no value-relevant information, whatever the NCE says.
- **Context dropout (already implemented)** makes Q robust to a *missing* c. It does not create
  dependence, so do not use it as the necessity test.
  - Better: train with c taken from another episode with probability p (a "wrong-context" input)
    plus an auxiliary loss that penalises a Q head that cannot tell matched from mismatched c.
  - Or simply report the swap gap at convergence (D0).
- **Reward in the Q input as a confound control.** Give the context-off control the previous reward
  in its input, as CAC does. A context arm that wins only because c carries past rewards is not a
  context effect (the CAC lesson).

### 5.3 Fair controls
- **Matched ladder.** Scale the levels so that E_k[ε_k] = eps_s(t) at every update, for example
  ε_k = 2k/(K-1) · eps_s clipped to 1, or set `PRIVATE_EPS_ANNEAL` > 0. Compare it with the control
  under the identical mean schedule.
- **Separate gradient clipping** per parameter group (`optax.multi_transform`), or log the global
  norm split by group to rule F9 out.
- **Clamp switched off in both arms** when comparing with `iql_rnn.py`; better, report the in-file
  control only.

### 5.4 Benchmark
LBF without PRIVATE_EPS has no per-episode teammate latent, and with it the latent is nearly
unidentifiable (F5). A necessary context needs persistent, unobserved, *behaviourally distinct*
teammate types per episode. Examples:
- a teammate that commits to the nearest vs the highest-level food for the whole episode;
- a "loader" vs "scout" role;
- in MPP, a teammate that waits vs one that rushes.

These should be visible in the agent's local stream (teammate displacement, reward) within a few
steps. Without this, any context method on LBF can at most match the control.

### P1. Probe fix (cheap, do first)
- Accumulate (c_t at a fixed prefix length, e.g. t = 20, label) pairs over ≥ 1000 episodes, in a
  host-side buffer or offline from checkpoints.
- Fit a 5-fold cross-validated ridge or logistic probe on episode-level rows.
- Report it against a shuffled-label null and against an oracle feature, e.g. the count of visible
  teammate moves that deviate from the teammate's greedy action computed with the teammate's own
  network (allowed for a diagnostic).
- A binary probe of extreme levels (0 vs 7) is more sensitive than R^2 on the mean.

## 6. Files
- Code: `D:/JaxMARL/baselines/QLearning/ccrac_rnn.py` (cited lines), `iql_rnn.py`,
  `config/alg/ccrac_rnn_lbf.yaml`, `ccrac_rnn_mpp.yaml`, `jaxmarl/environments/lbf/lbf.py` (obs
  layout l.20-23, l.308-345), `jaxmarl/wrappers/baselines.py` l.346-470 (id appended last).
- Logs: listed in the scope paragraph at the top.
- Scratch: `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\rd.py` (offline
  .wandb reader), `lbf_vis.py` (visibility fractions), `probe2.py` (probe power simulation).
