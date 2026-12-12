# Code audit: CAC and HC-RAC (and the RAC baseline they share code with)

Date: 2026-12-13. Read-only audit. No training or JAX code was run. The only computation was one
scipy check of copula information rates, which was not needed for any finding below.
Scope: `baselines/QLearning/cac_rnn.py`, `cac_model.py`, `test_cac.py`, `iql_rnn.py`, `rac_rnn.py`
(RAC + `CONTEXT_LABELER: corac`), and the presets `config/alg/{cac,hcrac,rac,ql}_rnn_*.yaml`.
Line numbers refer to this worktree at commit 66f72a9.

Items already listed in `00_context.md` or in the CAC memory notes are not repeated as findings:
- the belief cannot change the TD target;
- reward>0 lumps the -P step with 0;
- previous reward reveals partner adjacency on MPP;
- CAC starts learning at update ~6 while IQL starts at ~31;
- CAC's train metrics are unmasked;
- the twin's hindsight context makes its value nearly action-independent.

Each finding below was re-traced end to end through the code.

Severity scale: **bug** = code does something other than intended, or invalidates a result.
**design flaw** = works as written but undermines the method's claim. **nit** = small, or affects
fairness only.

---

## A. Findings, most severe first

### A1. RAC's teacher takes the max over never-visited return bins, whose heads are random and never trained — bug (affects the RAC baseline and the HC-RAC vs RAC claim). Confidence: high

- `rac_rnn.py:1263-1268` and `1409-1413`: with `return_bins`, the teacher's bank is `eye(SLOT_NUMBER)`
  and `bank_valid` is **all ones**. Every bin enters the max (`select_teacher_q` with
  `action_max`, `:374`), whether or not any episode ever landed in it.
- The RAC presets use `TWIN_HYPER_HIDDEN: 0`. With that setting, `TwinRNNQNetwork` (`:256-268`) has:
  - `z = c` (a one-hot), so `Q(tau, e_k, a) = h·W_base + b_base + h·W_k + b_k`;
  - `W_k` initialised **lecun_normal**, non-zero (`:258`). Fan-in = K gives std ≈ 1/sqrt(10) ≈ 0.32 per entry.
  - The TD gradient on `W_k` is `z_k · (...)`, which is **exactly zero for any bin k that never occurs**.
    The KL teacher is stop-gradient, so it does not train `W_k` either.
- Result: for an unvisited bin, `Q = base(h) + h·W_k^random`. The random term is about N(0, (0.32·|h|)^2) per action. It is
  O(1) for a 64-unit GRU output, and it drifts as `h` is trained by the visited bins. The per-action max over
  several such heads adds positive noise of about 1–1.5 sigma that is **independent per action**. The
  teacher's argmax is therefore partly random. `TWIN_TARGET_CLAMP` is `False` in every `rac_rnn_*` preset, so
  nothing bounds this.
- Concrete cases:
  - **Climbing** (`rac_rnn_matrix.yaml`, 6 bins over [-30, 11], width 6.83): payoffs {-30, 0, 5, 6, 7, 11}
    fill only bins 0, 4 and 5. **Bins 1–3 can never be visited.** The teacher always maxes over 3 random heads.
  - **LBF** ([0, 1], 10 bins): returns sit in a few discrete values. Early in training only bin 0 is
    visited, so the teacher is a max over ~9 random heads of magnitude ~1, while true Q values are ≤ 1. The
    teacher is noise, and the KL (weight 0.5) pulls the behaviour Q toward it.
  - **StagHunt** ([-200, 50], width 25): the bins below about -100 are essentially never visited.
- Why it matters: HC-RAC's bank contains only contexts that actually occurred, and its hypernet delta starts at zero
  (`TWIN_HYPER_HIDDEN: 64`, `TWIN_TARGET_CLAMP: True`). So "HC-RAC 35.8 vs RAC 22.9" on Pursuit and "RAC < IQL"
  on LBF may come from this RAC defect, not from the trajectory context. The `return_slot_{i}_fraction`
  logs show which bins are empty.
- Fix: set `bank_valid[k] = (visit count of bin k in the replay > 0)`, or zero-init the delta
  (`TWIN_HYPER_HIDDEN > 0`), or both. Rerun RAC before quoting it as a baseline.

### A2. In per-agent mode the HC-RAC context labeler is shared across agents — protocol violation, unfair for the per-agent DTDE claim. Confidence: high

- `rac_rnn.py:1173-1179`: only `agent`, `twin` and `pteacher` get per-agent parameters (`param_sharing.init_agents`).
  `ctx_state = labeler.init_state(_rng)` (`:1207`) is **one** object: one TCL encoder, one EMA target,
  one Adam state, one set of return stats and one `bank_count`.
- `contrastive_loss` (`:692-734`) puts the windows of **all agents** into one softmax and one gradient step.
  The easy negatives for agent i's anchor include agent j's windows from other episodes (`:709-711` only
  masks rows of the same trajectory).
- So agent i's context encoder is trained on agent j's local observations, actions and rewards. That is
  parameter sharing (inter-agent information flow during training), which the per-agent setting forbids. The
  Pursuit p=-1 per-agent result (35.8, 5/5) was produced in this configuration.
- Fix: vmap the labeler state and `label()` over agents when `PARAM_SHARING=False`. Each agent keeps its own
  encoder, optimizer, bank and stats, and contrastive rows come from the agent's own windows only.

### A3. `CAC_CONTEXT_BALANCE` divides by |NLL|, which crosses zero in continuous mode — bug (continuous outcome + balance: MPE, robotarium). Confidence: high on the mechanism

- `cac_rnn.py:234-238`: `weight = w * sg(td / max(|context|, 1e-8))`.
  - In binary mode the NLL is always ≥ 0, so this is fine.
  - In continuous mode `context` is a negative log *density* (`cac_model.py:146`). It falls through zero
    (the memory notes MPE reaching -5.5).
- Near the crossing, the context gradient is multiplied by `td/|NLL|`, which grows without bound. Global-norm
  clipping (`MAX_GRAD_NORM`) then rescales the whole update, so the **TD gradient is suppressed to about 0** for
  the steps around the crossing. After the crossing the weight keeps changing in an uncontrolled way.
- Scenario: MPE spread with balance on. The NLL decreases monotonically from about +2 to -5.5, so it passes through
  zero once per run. During those updates the Q-network learns nothing, and the trunk is moved only by the
  context loss.
- Fix: normalise by a running mean of |NLL − NLL_ref|. Better, use the context *information gain*
  `NLL(K=1 model) − NLL(K)` as the loss/metric, which is ≥ 0 and scale-free. Or clip the ratio.

### A4. HC-RAC's teacher queries the twin only off-diagonal, where it is never trained, and TCL makes those contexts maximally out-of-distribution — design flaw. Confidence: medium-high

This differs from the known "hindsight makes the twin action-independent" note:
- **Training (diagonal):** the twin is trained only on pairs (tau from episode e, c_e from the same
  episode e) (`:1498-1510`).
- **Teacher (off-diagonal):** the teacher evaluates Q_twin(tau_e, c_e', a) for 64 *other* episodes e'
  (`:1433-1439`).
- TCL's objective (`:692-734`) is to make u_e' **distinguishable from every other episode** (InfoNCE
  accuracy is logged as `corac_nce_accuracy`). A high-accuracy u is an episode fingerprint, so (tau_e, u_e')
  is an input the twin has never seen. The zero-delta hypernet gives
  `Q = base(h) + z(c)·(hK) + z(c)·Kb` (`:266-268`). For OOD z the delta term is unconstrained, and the
  per-action max over 64 entries selects the largest extrapolation error.
- What u actually encodes makes this worse:
  1. **Own actions** are in the TCL features (`step_features`, `:574-581`). Episodes collected at different
     times differ in own epsilon and own policy version, which is the easiest episode signature. u therefore
     encodes "when in training this episode was collected" for the agent itself, as well as for teammates.
  2. **Environment noise:** the hard negatives (`:628-690`) swap in outcomes (r, P·Δo) of same-agent,
     same-action, nearest-obs neighbours. On MPP the main source of outcome variation for fixed (o, a) is the
     **uniformly random prey move**. TCL is therefore explicitly trained to make u sensitive to environment
     luck. A max over u is then optimism about environment noise, which is the same failure FOQ had on
     fully-stochastic climbing.
- `TWIN_TARGET_CLAMP` bounds the teacher to the batch's realisable discounted return-to-go. That limits the
  damage but does not remove the bias toward the clamp ceiling.
- Diagnostic that is already logged: if `teacher_agree_twin` is near chance while `teacher_adv_std` is
  much larger than `twin_adv_std`, the teacher is mostly extrapolation.

### A5. The KL includes unavailable actions in every preset (`KL_MASK_UNAVAILABLE: False`) — bug-level design flaw, possible confound for the Pursuit win. Confidence: high that it happens, impact unmeasured

- `rac_rnn.py:1551-1557`: unless `KL_MASK_UNAVAILABLE`, both softmaxes run over all actions.
  `select_teacher_q` with `action_max` (`:374`) does not mask actions. The twin's Q for an unavailable action is
  never trained by TD, because the double-Q argmax masks it (`:1516`). Its value is pure extrapolation, and the
  per-action max over the bank (64 contexts, or 10 bins) takes the most optimistic extrapolation.
- StagHunt (`stag_hunt.py:358-378`):
  - CATCH is unavailable unless a prey is adjacent.
  - Frozen agents can only STAY.
  - In all those states the teacher assigns CATCH (and every move, for frozen agents) a max-over-garbage value.
  - In the coupled mode used by all presets, the KL is the **only** force on the behaviour Q's CATCH logit in
    those states, and it pulls that logit up toward the teacher value. The CATCH row of the shared output
    layer and the GRU features carry this into states where CATCH *is* available. The result is a generic
    "catch more" bias, which on Pursuit is exactly the behaviour that escapes the never-catch equilibrium.
    It is unrelated to context.
- SMAX: out-of-range attack actions and dead agents (no-op only) are affected the same way.
- Ablation: HC-RAC and RAC on Pursuit p=-1 with `KL_MASK_UNAVAILABLE=True`. If the 35.8 drops, part of the
  win is this artifact.

### A6. Unfinished episodes give truncated hindsight labels that the twin is trained on — design flaw. Confidence: high (occurrence), impact moderate

- Every rollout starts at a reset (`:1333-1349`), and the last segment of a rollout is cut at `NUM_STEPS`.
  `label()` computes `seg_ret` over that partial segment (`:830-847`). The docstring calls it "the partial return
  observed so far". u is likewise computed from the partial windows.
- The twin's TD for those steps (`:1528-1537`) bootstraps **past** the cut. The target estimates the full
  continuation, but the context says "return = partial R". Under phi(R_small) the twin therefore learns
  values typical of complete episodes, which corrupts what "low-return context" means.
- How often this happens:
  - **MPP / StagHunt:** fixed episode length plus `NUM_STEPS = limit + 1`. The trailing segment is one step,
    and it is dropped by `[:, :-1]`, so there is no effect.
  - **LBF** (episodes end when all food is collected, `NUM_STEPS 51`): a competent pair finishes in about
    15–25 steps, so about 20–40% of transitions belong to a truncated episode.
  - **SMAX** (`NUM_STEPS 128`, fights of 20–60 steps): the share is similar. The truncated segment also lacks
    the win bonus, so its partial return is systematically too low.
- The bank avoids partial episodes (`:897-908`), but the twin does not. RAC is affected the same way.
- Fix: mask transitions of incomplete segments out of the twin TD (and out of the bank, as already done), or
  label them with a learned "unknown" context.

### A7. Return ranges saturate or are too coarse for the regimes actually run — config flaw. Confidence: high

- `hcrac_rnn_mpp.yaml` `CORAC_RETURN_RANGE: [-50, 40]` and `rac_rnn_mpp.yaml` `RETURN_MAX: 40`. On the
  **no-respawn** variant, good pairs score 76–95. `return_features` clips at 1 (`:741`) and `return_bin_contexts`
  clips to the top bin (`:356`). So every episode ≥ 40 has the same phi(R) and the same bin, and the return
  part of the context cannot tell a mediocre success from an optimal one.
- `hcrac/rac_rnn_staghunt.yaml` `[-200, 50]`: the maximum return is 8 stags × 10 = 80, and the observed range
  is 0–36. RAC's bins are 25 wide, so the whole relevant range is 2 bins. This compounds A1, since 7 of 10
  bins are useless.
- Check whether the no-respawn MPP runs overrode the range. If they did not, phi was saturated at the top.

### A8. CAC: the outcome gate and the copula never see terminal transitions — design flaw / nit. Confidence: high

- `cac_model.py:155` masks the **whole** NLL on done steps, because `obs changed` crosses the auto-reset. The
  reward component is valid at done steps but is thrown away too.
- Consequences:
  - **Matrix games** (every step is terminal): the context loss is identically 0 (the preset comment admits
    this). `attainable = sigmoid(margins[...,1])` (`:141`) is an untrained head (≈ 0.5), so the
    "outcome" gate is `1 - exp(-100·0.5) = 1`. **`CAC_LENIENCY_GATE=outcome` silently equals constant
    leniency** on all matrix games.
  - **LBF:** the last food pickup is terminal, so its reward never trains the emission model or the gate.
  - More generally, with `TRIES=100` the gate is about 1 whenever p > 0.03. It is only active for actions the
    model believes are almost never rewarded.
- Fix: mask only the `changed` coordinate on done steps (use a marginal-only likelihood there).

### A9. CAC: shared marginals rule out exactly the effect a teammate context should capture — design flaw (sharper form of a known point). Confidence: high (logic)

- `cac_model.py:121-146`: the marginals P(changed | h, a) and P(r>0 | h, a) come from the trunk h and are
  **shared across contexts**. A context owns only one scalar rho_k, which does not depend on state or action.
- "Partner cooperative vs not" acts on P(r>0 | h, a): on MPP, moving next to the prey pays +1 only if the
  partner is adjacent. That is a **shift of a marginal**. The model class can absorb it only into h (which
  then makes the belief redundant) and can never express it through k.
- So the belief can only track how correlated "something moved" and "got reward" are, which is not a quantity a
  policy should condition on. This is a structural reason for the K=1 ≈ K=3 ablation, independent of the
  "belief cannot change the target" argument.

### A10. CAC continuous mode: an unbounded density objective competes with TD for the trunk — design flaw. Confidence: medium

- Logistic marginals with scale floor 1e-3 (`cac_model.py:40`). The context gradient reaches the GRU by
  default (`CAC_DETACH_CONTEXT` is off in the presets). Coordinates that are near-deterministic given (h, a)
  keep paying off as the scale shrinks, so the NLL has no useful floor.
- This fits the logged MPE behaviour: NLL keeps falling to -5.5 while the TD loss is 4–10× IQL's. The trunk is
  being spent on dynamics prediction.
- Fix: detach by default in continuous mode, raise the scale floor (e.g. 0.05 of the coordinate's std), or
  use the information-gain loss from A3.

### A11. Comparison and fairness nits

| Where | What differs from IQL | Effect |
|---|---|---|
| `cac_rnn.py:87`, all `cac_rnn_*.yaml` | `CAC_DOUBLE_Q` defaults to False and no preset sets it. IQL is hard-wired to double-Q (`iql_rnn.py:457-461`). The memory says the tabulated runs used DQ, but **any run launched from a preset without the override is plain-max (more optimistic)**. | Hazard for future tables. Make DQ the default. |
| `cac_rnn.py:207-217` | CAC trains on all T transitions, the last one bootstrapped from `obs[T]`. IQL/RAC drop the last transition (`[:, :-1]`). | Negligible (1/101). |
| `cac_rnn.py:322` vs `param_sharing.py` | Per-agent CAC has one optimizer and one clip per agent. Per-agent IQL/RAC use one optimizer with **global-norm clipping across all agents** and the loss averaged over agents. | Small. Strictly, the clip factor couples agents' updates in IQL/RAC, which a DTDE reviewer may flag. |
| `rac_rnn.py:947,1201` | RAC/HC-RAC clip **behaviour Q + twin (+ pteacher) jointly**. Large twin-TD gradients (off-diagonal or unclamped RAC) shrink the behaviour-Q step. | Behaviour Q learns slower than IQL even with KL = 0. Use separate optimizers or separate clipping. |
| `rac_rnn.py:1551-1552` | KL at temperature 1 in raw Q units (`KL_LOGIT_TEMPERATURE_FRAC: 0`) with the same `KL_WEIGHT 0.5` on LBF (Q ≤ 1) and StagHunt/MPP (Q ~ 10–60). The softmax saturates differently, so the stiffness of the pull differs by orders of magnitude between envs. | Untuned across envs. Report the temperature or use the fraction option. |
| `rac_rnn.py:897-908` | The bank holds contexts from **replay minibatches** (uniform over up to 5000 episodes), not recently collected episodes as the docstring says. | Teacher can pick contexts from old, high-eps policies. |
| `rac_rnn.py:706-711` | Easy negatives include other agents' rows, which the agent-id one-hot in obs makes trivially separable. | Wasted negatives; effective negatives ≈ B-1. |

### Checked and found correct (no finding)

- CAC filter chronology: Q at t reads b_t, built from outcomes ≤ t-1. There is no future evidence in
  acting (also covered by `test_cac.py:42-67`).
- Hidden, belief, previous action and previous reward reset at done (`cac_model.py:149-154`).
- The target network replays its own filter. Double-Q (when on) picks with online Q and evaluates with target.
  The leniency weight is stop-gradient.
- `available[1:]` masks the next state.
- RAC/HC-RAC:
  - segment ids (`episode_segments`): reward t belongs to obs t's episode;
  - `segment_returns` and `gather_segments`;
  - the terminal index (`_dones[:, 1:]`);
  - twin double-Q uses the online twin under the same context;
  - the target twin reads the same context;
  - the bank picks complete episodes;
  - window validity never spans a reset;
  - the TCL positive pair is disjoint and from the same episode;
  - `contexts[:, t_pick, arange(B)]` indexing;
  - acting and evaluation use only the behaviour Q (no hindsight in execution).
- Learning start, target update phase, epsilon schedule and test metric match IQL in RAC. In CAC they match
  apart from the known learning-start difference.

---

## B. Improvement suggestions

### CAC

1. **Let the context own the marginal it is meant to explain.** Make P(r_class | h, a, k) context-specific,
   for example a per-k logit offset on the reward head, with r_class ∈ {+, 0, −} (fixes the lumping as well).
   Train per-context Q heads Q_k(h, a) with TD weighted by the **smoothed** (forward-backward)
   posterior over k. That posterior uses future evidence, which is legitimate as a training label. Act with the
   filtered belief, optimistically, e.g. max_k over contexts with b_k > ε, or an upper quantile.
   This is the only route by which the belief changes the TD target: the Q_k are fitted to different subsets
   of data.
   - Expected effect: context matters when partner behaviour persists within an episode.
   - Minimal test: MPP no-respawn P=1 with a *random-partner-mode* episode variant (the partner is either a
     scripted chaser or random, fixed per episode). Compare against IQL + previous reward + leniency 0.5.
     Success means K=2 > K=1 under identical code.
2. **Replace the balance rule (A3)** with the information-gain loss `NLL_K − NLL_{K=1}` computed from a K=1
   twin emission head that shares the trunk. Log it as the primary "is the context doing anything" metric. A
   value near 0 means the context is useless. That is a direct, reviewer-proof answer to the necessity question.
3. **Unmask the reward channel on terminal steps (A8)**, and gate leniency with a model that is actually trained.
   Or drop the gate and report constant leniency honestly, since on matrix games it already is constant.
4. **Hygiene:** make `CAC_DOUBLE_Q` default True. Add `OBS_LAST_REWARD` to IQL. Align the learning start
   (`LEARNING_STARTS` = IQL's can_sample point). Then rerun the K=1 ablation. Expected result: "IQL + previous
   reward ≈ CAC(K=1)", which settles the attribution.

### HC-RAC

1. **Restrict the teacher to contexts consistent with the current history.**
   - Score each bank context by a learned posterior p(c | tau_t), e.g. TCL similarity between the prefix
     window embedding and the bank embedding, calibrated with a softmax temperature.
   - Maximise only over contexts in the top-q posterior mass: an upper quantile *under the posterior*, not a
     max over everything.
   - Optionally train the twin on off-diagonal pairs whose prefix similarity is high, so that the queried
     region is in-distribution.
   - Expected effect: removes the A4 extrapolation optimism. Optimism remains only over plausible
     teammate behaviours.
   - Ablation: q ∈ {1.0 (current), 0.25, own-context only}.
2. **Make u encode teammates, not self or environment luck.** Remove own actions from the TCL features (keep o,
   r, Δo) and condition the negatives on own (o, a), as CORRO does with CVAE negatives. Drop the
   outcome-swapped hard negatives in envs with strong environment noise (MPP prey).
   Probe: linear R² of u for (i) the collection env_step of the episode, (ii) the partner's action
   histogram, (iii) the prey RNG. The current design should predict (i) and (iii) best.
3. **Fix the protocol and labels:** per-agent labeler (A2); mask truncated segments out of the twin TD (A6);
   `KL_MASK_UNAVAILABLE=True` (A5); return range set from data (A7); default `DECOUPLED_ACT_HEAD=True`, so
   TD stays IQL's and only the acting offset carries the teacher.
4. **Attribute the Pursuit win** with a ladder on Pursuit p=-1, per-agent, 5 seeds:
   1. RAC with bins masked to visited ones + zero-delta init (A1 fix);
   2. step 1 + `TWIN_TARGET_CLAMP`;
   3. HC-RAC with `CORAC_USE_TRAJECTORY=False` (phi only);
   4. full HC-RAC;
   5. full HC-RAC + `KL_MASK_UNAVAILABLE`;
   6. full HC-RAC with the teacher restricted to its own context (no max). This isolates optimism from
      context.

   If steps 1–3 already reach about 35, TCL is not the source of the gain.

### RAC baseline (needed for fair tables)

- Mask unvisited bins in the teacher (or zero-init the heads) and enable the clamp. Without that, RAC numbers on
  climbing, LBF and StagHunt partly measure random-head noise (A1).
