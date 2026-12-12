# Adversarial theory review: SCQ (Stationarizing-Context Q-learning)

*Reviewer stance: strict ICML theory reviewer. Scope: Section 1 and Section 4 of `scq_proposal.md`, plus the theoretical claims made in Sections 2 and 3. I ran no training or JAX code. The numerical checks are pure numpy toys in `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\scq_checks.py` and `...\scratchpad\p8b.py`. Every number quoted below comes from those scripts.*

---

## 0. Summary verdict

The algebra mostly holds up: the contraction arguments, the simulation-lemma constants and the W* minimisation are fine. The problems are in what the statements *mean*:

1. **Thm 6 is trivial in the setting where it is proved, and an overclaim in the setting where it matters.** With tabular Q and distinct era labels, the operator decouples into one independent Q-learning problem per era. The slice `c_now` is fitted only on data from the current era, which is exactly IQL with a buffer of one era. The big buffer contributes **nothing** to `Q(·, c_now, ·)`. Any benefit from old data has to come from generalisation across c. That is the regime of Prop 8, where the bias comes back as `C_γ ρ` and, under monotone drift, SCQ is at best equal to recency weighting. "The replay/non-stationarity dilemma is resolved; the buffer can be large without bias" does not follow.
2. **Remark 11 is contradicted by the proposal's own Example 3b.** Idealised SCQ is simultaneous best-response dynamics with lag. In the 3-action coordination game of Ex 3b it cycles forever at reward −20: (x,y) → (y,x) → (x,y) → .... The context-free replay mixture is fictitious play, and FP *converges* in identical-interest games (Monderer & Shapley 1996); here it goes to (z,z) in two steps. The claim that SCQ "removes the miscoordination cycles created by the replay mixture" therefore gets the example backwards.
3. **Prop 7 ("context is necessary") is false as stated.** IQL with a one-era buffer, or no replay at all, has population fixed point `Q*_now` with no context.
4. Several claims depend on hidden assumptions:
   - Ex 3b: equal own-action frequencies across eras;
   - Prop 3: a frozen buffer, i.e. weights that do not depend on Q;
   - Thm 6: renormalised slice weights, and a context that *forecasts* the current kernel;
   - Prop 8: an oracle metric;
   - Prop 10: c already exactly sufficient.
   Each one has a concrete counterexample below.
5. **Novelty.** Lemmas 1–2, Prop 3, Prop 4, Prop 5 and Prop 9 are known results or direct instances of known results:
   - Lemmas 1–2: best-response POMDP (JESP);
   - Prop 3: fitted-Q on a mixture plus the simulation lemma, which here is fictitious play;
   - Prop 4: the tower rule;
   - Prop 5: return-conditioning bias;
   - Prop 9: the sliding-window rate for non-stationary bandits and RL.

   What is new is conceptual: the explicit `ω_k(h,a)` description of the IQL+replay fixed point, the era-consistent bootstrap as a design rule, and the "kernel-metric pooling under recurrence" idea. None of these is yet a theorem that separates SCQ from a well-tuned baseline.

---

## 1. Ranked list of the most serious problems

| # | Problem | Where | Severity |
|---|---|---|---|
| 1 | Thm 6 is proved only in a regime (tabular, distinct labels) where SCQ = bank of per-era IQLs = IQL with A=1. "Regardless of buffer size" is vacuous there. Where the buffer would help (function approximation, pooling across c), bias–variance comes back and there is no proof. The headline "dilemma resolved" is unsupported. | Thm 6(b), the "Direct comparison" paragraph, Cor 3a | Fatal for the main claim as written |
| 2 | Idealised SCQ = lagged simultaneous best response, which cycles in the Ex 3b game at −20 forever. Context-free replay = fictitious play, which converges (to (z,z), reward 5). SCQ can *create* miscoordination cycles that replay averaging removes. | Remark 11, Ex 3b motivation | Fatal for the co-learning story |
| 3 | Prop 7 is false: context-free IQL with a small/1-era buffer or on-policy updates reaches `Q*_now`. What is actually shown is that a context-free estimator *trained on the same mixed buffer* is biased, which is tautological. | Prop 7 | Major |
| 4 | (A1) with ε_suf = 0 requires `c_k`, built from eras k−W..k−1, to determine `P_k`, the kernel of era k. That is perfect *forecasting* of teammates' next policy, which is incompatible with any unpredictable drift (ε_suf ≥ Ω(δ)). (A1) is also stronger than needed: in tabular Thm 6 the labels only have to be *consistent* (equal label ⇒ equal kernel). | (A1), Thm 6(b,c) | Major (assumption confusion) |
| 5 | Prop 8's "SCQ never worse" compares *upper bounds* under an *oracle* metric `d = d_P`. With a learned, noisy metric it is false. Numbers: monotone drift, label noise 0.05: MSE 0.0077 vs recency 0.0045. Even with the oracle metric, a time window can beat the kernel ball: 0.00027 vs 0.00092. `d_P` (sup-TV over histories) is also the wrong metric: it is degenerate, and the TD-trained encoder targets value-equivalence, not `d_P`. | Prop 8 | Major |
| 6 | Prop 3 is a fixed point of the *population operator for a frozen buffer* only. When ω depends on the current greedy policy, the coupled map can have **no** fixed point. Counterexample: greedy x→z→x, and simulated IQL chatters between x and z. "Converges" is an overclaim. | Prop 3 | Major |
| 7 | Ex 3b's conclusion depends on unstated equal own-action visitation across eras. If the agent tracked the convention, `Q̄ = (8.42, 8.42, 5)` and the agent does **not** pick z. The title ("not a best response to any teammate") is false: z is the best response to the teammate mixture ½x+½y. | Ex 3b, Prop 7 | Moderate |
| 8 | Thm 6 operator as written uses unnormalised ω_k. Its fixed point is then not `Q*_{M_k}`. Also, Thm 6(c) is off by a factor 2: the correct bound is `2 C_γ ε_suf`. | Thm 6 | Moderate (fixable) |
| 9 | Prop 10 is false unless c is already exactly sufficient. In co-learning the agent's own μ (e.g. its ε schedule) is a perfect proxy for the era, so encoding μ *does* reduce `L_pred`. The guard against the CC-RAC-type shortcut is exogeneity, not Lemma 2. | Prop 10, Cor 2a | Moderate |
| 10 | The §3.5 optimistic extension: "c is exogenous, so the max does not chase luck" is false at finite sample. A max over B per-era estimates has a winner's curse ≈ σ√(2 ln B / n). Numbers: B=100, n=10 gives +0.79σ. | §3.5 | Moderate |
| 11 | Era ≠ episode: with mid-episode updates (JaxMARL rollouts of NUM_STEPS that do not align with episodes), the sampling kernel of a transition is `P_{k_0..k_t}`, not `P_k`. Lemma 1 and Thm 6(a) need "teammate parameters frozen within an episode". | Setup, Lemma 1, Thm 6(a) | Moderate (hidden assumption) |
| 12 | All bounds use sup-TV over an infinite history space with `C_γ = 2R_max/(1−γ)^2`. At γ = 0.99 they beat the trivial bound 2V_max only if Σω·TV < 0.01. They are illustrative, not quantitative. | Prop 3, Thm 6(c), Prop 8 | Minor but should be stated |
| 13 | Prop 9's error decomposition uses the wrong objective. For labelling and pooling, a uniform lag cancels: distances between equally lagged labels track distances between kernels. The real W trade-off is label noise vs temporal blurring. The drift-forecast claim is conditional (variance ×≈4). | Prop 9 | Minor |

---

## 2. Per-claim review

### Setup (§1)

- **Typo in the kernel formula.** The sum over `s'` is missing: it should read `Σ_{s'} P(s'|s,a) O_i(o_{t+1}|s')`, with `a = (a_t, a_{-i})`. Also, `π_{-i}(a_{-i}|h^{-i})` assumes teammates act on their own histories with independent randomness (a product of `π_j(a_j|h^j)`).
- **Constant.** `C_γ = 2(R_max + γV_max)/(1−γ) = 2V_max/(1−γ) = 2R_max/(1−γ)^2`, because `R_max + γV_max = V_max`. Writing it this way makes the vacuity at γ = 0.99 visible (`C_γ = 2·10^4 R_max`).
- **Hidden assumption H0 (era constant within an episode).** `P_k` is defined with the posterior `b_k` computed as if teammates used `π^k` for the whole prefix of the episode. If parameters update mid-episode, the true sampling kernel at step t depends on the whole sequence of eras along the prefix. This is common in JaxMARL-style Q-learning, where rollouts are NUM_STEPS long, episodes cross update boundaries, and the "episodes completed before k" were generated by several policies. Then `E[r + γ max Q(h') | h, a, era k] ≠ T_k Q`. The gap is bounded by `C_γ δ · (number of updates the prefix spans)`. This must be either assumed away (episodes aligned to updates) or added to every bound.
- **The history MDP is infinite and essentially never revisited.** Every "tabular" fixed-point statement below concerns a regime in which no (h, a) pair gets more than O(1) samples. The fixed points are therefore not reached by any finite-data algorithm without generalisation. That is the regime the theory never analyses.

### Lemma 1 (local value equivalence)

**Verdict: correct with stated assumptions; known.**

- The proof uses Lemma 2: the factorisation `∏ μ P_k` needs `P(o_{t+1}, r_t | h_t, a_t)` to be a kernel that does not depend on μ, otherwise `M_k` is not well defined. Swap the order of the two lemmas, or merge them.
- Assumptions needed:
  - (i) agent i observes r, so r is part of h (standard for IQL, not for Dec-POMDPs in general);
  - (ii) the best response is over **all** history-dependent policies (with a finite-memory GRU, `Q*_{M_k}` is not the best response within the class);
  - (iii) H0 above;
  - (iv) `P_k` is defined only on histories reachable under some full-support μ.
- **Myopia.** `π^k_{-i}` is the teammates' policy *frozen* at era k. Across eras, teammates learn from data containing agent i's actions, so `P_{k+1}` depends on `μ^{≤k}`. `Q*_{M_k}` is therefore a *myopic* best response: it ignores i's influence on teammates' learning (the LILI "reactive partner" setting). This is fine, but it should be said, because it is exactly what lets lagged best-response cycles exist (Problem 2).
- **Known result.** "Best response to fixed teammates in a Dec-POMDP is a POMDP over (s, h^{-i})" is JESP (Nair et al., 2003); see also Oliehoek & Amato (2016), Ch. on best responses. Cor 1a ("teammates matter only through `P_k`") follows immediately. The conclusion that agent i "does not need to model teammates, only `P_k`" is a restatement, not a reduction: `P_k` over histories is at least as complex as the teammates' policies restricted to what i can see.

### Lemma 2 (kernel invariant to own policy)

**Verdict: correct for the *current* policy; standard.**

- The cancellation argument is right. Every factor `μ(a_τ|h_τ)` depends only on a prefix of `h_t`, so it factors out of the sum over `(s, h^{-i})`. The same holds if μ uses private randomness z independent of everything else, because `Σ_z p(z) ∏ μ(·|·, z)` still factors out. Teammates' histories depend on i's past actions only through env and observations, and those actions are all in `h_t`.
- **When it fails.**
  - Agent i's action randomness is correlated with teammates' or env randomness: common seeds, correlated exploration, communication of logits.
  - Teammates observe something about μ that is not in `h_t`.
  - H0 fails.
- **What it does not say.** `P_k` *does* depend on the agent's own past policies `μ^{<k}`, through teammates' learning. The visitation weights `d_k` depend on `μ_k`. Both matter: see Prop 3 (ω depends on μ) and Prop 10.
- This is the standard fact that POMDP belief updates do not depend on the policy (e.g. Kaelbling, Littman & Cassandra, 1998).

**Cor 2a.** Overstated.
- The CC-RAC shortcut audited earlier was a *hindsight* shortcut: the context contained the current episode. What removes it in SCQ is construction (A2, exogeneity), not Lemma 2.
- Lemma 2 says the *target* `P(o', r | h, a)` does not depend on μ. It does not say the learned context gains nothing by encoding μ. See Prop 10.

### Proposition 3 (mixture fixed point)

**Verdict: correct as a statement about the population operator of a frozen buffer in tabular Q. "IQL with replay converges" is an overclaim. The constant is correct and can be tightened.**

What is right:
- With data `(h,a) ~ Σ_k w_k d_k` and `(r,o') ~ P_k`, the squared-loss population minimiser is `E[y|h,a] = Σ_k ω_k(h,a) T_k Q` with exactly the stated ω_k. This uses the max-target; the Double-Q target gives the same tabular fixed point.
- An (h,a)-dependent convex combination of γ-contractions is a γ-contraction. Its fixed point is `Q*` of the MDP with kernel `P̄(·|h,a) = Σ ω_k(h,a) P_k(·|h,a)`, because `T_k Q` is affine in `P_k`.
- The bound is right: `|(T_k − T_now)Q| ≤ TV · span(r + γ max Q) ≤ 2 TV · V_max` for rewards in [−R_max, R_max], which gives `C_γ`. For non-negative rewards the span is `V_max` and the factor 2 drops.

Problems:
1. **Frozen-buffer assumption.** `ω_k` depends on `d_k`, and for recent eras `d_k` depends on the current ε-greedy policy, i.e. on Q. The learning dynamics are a fixed point of `Q ↦ T̄_{ω(Q)} Q`, which may not exist because argmax is discontinuous.

   **Counterexample P3-b (no self-consistent fixed point).** Matrix game of Ex 3b. The buffer holds 50% old-era data (teammate plays x; agent actions uniform) and 50% current-era data (teammate plays y; agent acts ε-greedy, ε = 0.1, w.r.t. `Q̄`).

   | current greedy | Q̄(x) | Q̄(y) | Q̄(z) | new greedy |
   |---|---|---|---|---|
   | x | −12.11 | −17.27 | 5 | z |
   | y | 7.27 | 2.11 | 5 | x |
   | z | 7.27 | −17.27 | 5 | x |

   No action is a self-consistent greedy choice. A tabular Q-learning simulation with this buffer (old half frozen, new half FIFO) chatters: 68 greedy switches in the last 5000 steps, with greedy z 92% and greedy x 8% of the time. The mechanism is that an action the agent stops playing is evaluated mostly on old-era data. SCQ's slice `c_now` fixes this case in tabular (it sees only current-era data and settles on y), which is a genuine point in SCQ's favour worth stating.
2. **Function approximation.** "Fitted Q on replay" with a function class: the projected operator `Π_{L2(Σ w_k d_k)} T̄` is not a contraction in general. The proposition is tabular-only and should say so.
3. **The fixed point is a fictitious-play best response.** This interpretation is missing and changes the narrative. Suppose agent i's behaviour policy was the same in all buffered eras. Then `d_k(h,a) ∝ Pr_k(h) μ(a|h) / E_k[L]`, μ cancels, and `ω_k(h,a) = P(k | h)` under the prior `π_k ∝ w_k / E_k[L]`, i.e. proportional to the number of *episodes* from era k. Hence **`Q̄` is the Bayes-optimal best response to a teammate whose era is drawn at the start of each episode in proportion to its episodes in the buffer.** That is exactly a best response to the empirical mixture of past opponents, the defining step of fictitious play, and the reason NFSP keeps a reservoir buffer. Read this way, the replay "bias" is a stabiliser in identical-interest games, not only a defect (see Remark 11).
4. **The bound is vacuous at realistic γ.** It beats the trivial `2V_max` only when `max Σ ω TV < 1−γ`. A tighter, occupancy-weighted version (via the performance-difference lemma, with `E_{d}[TV]` instead of `sup_{h,a}`) is needed for the bound to say anything.

**Corrected statement (Prop 3').** Assume tabular Q over reachable (h,a), a frozen buffer (`w_k`, `d_k` fixed) and `Σ_k w_k d_k(h,a) > 0`. Then the population regression operator is `T̄` as stated; it is a γ-contraction; its fixed point is `Q*_{M̄}`; and

`||Q̄ − Q*_now||_∞ ≤ (1/(1−γ)) · max_{h,a} Σ_k ω_k(h,a) · TV(P_k, P_now)(h,a) · span(r + γ V*_now) ≤ C_γ · max Σ ω TV`.

If μ was identical across buffered eras, `Q̄` is the best response to the episode-level era mixture. If the current era's `d` depends on greedy(Q), the coupled map may have no fixed point (P3-b).

### Corollary 3a (dilemma)

**Verdict: correct with fix.**
- `C_γ δA/2` holds only if `ω_k(h,a) = w_k` is uniform over k. The exact average age over A eras is (A−1)/2. Because ω is state-dependent, it can concentrate on old eras at histories the agent no longer visits, so the worst case is `C_γ δ (A−1)`.
- It is an upper bound. "Has order" needs a lower-bound instance; Ex 3b gives one with constant bias.
- "Does not decrease with more data": correct at the population level.

### Example 3b

**Verdict: arithmetic correct; framing wrong in three places.**
- With ω = ½: `Q̄ = (−5, −5, 5)`. Verified.
- **Title is false.** z *is* a best response, to the teammate mixture ½x + ½y. The correct statement is "not a best response to any teammate policy *present in the buffer*". In a one-step game with action-independent ω, `Q̄` is always the best response to the mixed teammate (see the FP point above).
- **Hidden assumption: equal own-action frequencies in both eras.** In co-learning the agent was probably coordinated with the old convention. Take `d_old = (.9, .05, .05)`, `d_new = (.05, .9, .05)`, w = ½. Then **`Q̄ = (8.42, 8.42, 5)`**: the agent does not choose z. It ties between x and y, and x miscoordinates. The phenomenon is a self-confirming bias ("whatever I did in an era worked in that era"), not risk aversion. The example should fix `d_k` explicitly.
- **"Playing z pushes the teammate toward z" is not implied.** With common payoff `r(·, z) = 5`, the teammate's targets for *all* its actions become 5 when the agent plays z. That makes the teammate indifferent; it does not push it toward z.

### Proposition 4 (within-episode contexts)

**Verdict: correct; trivial (tower property).**
- Add "in the realisable/tabular setting". With function approximation, a feature `f(h)` changes the projection and can change the fixed point.
- Counterpoint: since `Q̄` is conditioned on the full h, it already contains the Bayes posterior over eras (Prop 3' point 3). At histories where the era is identifiable (long, interactive episodes), `ω_k(h,a)` concentrates and `Q̄ ≈ Q*_now`. "Powerless" is correct; "the problem persists" is only true where `I(k; h)` is small.

### Proposition 5 (hindsight contexts)

**Verdict: correct with fix (qualitative).**
- "≠" should read "in general ≠". Equality holds if the context is independent of the transition's noise, e.g. deterministic env and teammates.
- The size of the bias under max-over-bank is not "the value of perfect information". VPI is `E_c max_a − max_a E_c`. RAC's per-action `max_c Q(h,c,a)` is an upper-envelope optimism, which is a different quantity.
- "Return bins mix all eras with equal return" is too strong. Return bins are *correlated with era* (high-return bins fill up as teammates improve), so RAC's context is a contaminated era proxy, not era-blind.
- Known: return-conditioning is biased in stochastic environments (Paster et al. 2022, "You Can't Count on Luck"; Štrupl et al. 2022; Yang et al. 2022, "Dichotomy of Control").

### The fingerprint paragraph

Under monotone drift, `c_now` is also at the frontier of c-space. The criticism that fingerprints "must extrapolate at the data boundary" applies equally to SCQ. SCQ only avoids it when kernels *recur*.

### Theorem 6 (SCQ fixed point)

**Verdict: correct with fixes in the tabular case, and then trivial. Overclaimed as the resolution of the dilemma.**

Defects in the statement:
1. **Normalisation.** As written, `(TQ)(h,c,a) = Σ_{k: c_k = c} ω_k(h,a) [T_k Q](h,a)` uses the global ω_k, whose sum over the slice is < 1. With injective labels this gives `(TQ)(h,c_k,a) = ω_k T_k Q`. For example, with two eras and ω = ½, the fixed point solves `Q = ½(r + γPQ)`, which is not `Q*_{M_k}`. Use `ω^c_k = w_k d_k / Σ_{j: c_j = c} w_j d_j`.
2. **(c) is off by a factor 2.** Under (A1), two eras sharing label c are each within ε of `G(c)`, so they are within 2ε of each other. The slice fixed point is `Q*` of `P̄_c` with `TV(P̄_c, G(c)) ≤ ε` (by convexity), while `Q*_now` has `TV(P_now, G(c_now)) ≤ ε`. Hence `||Q(·, c_now, ·) − Q*_now|| ≤ 2 C_γ ε_suf`, unless `Q*_now` is redefined as `Q*_{G(c_now)}`.
3. **(A1) is the wrong assumption.** For the fixed-point statement, labels only need *consistency*: (A1′) `c_k = c_{k'} ⇒ sup TV(P_k, P_{k'}) ≤ ε_lab`. Injective labels satisfy (A1′) with `ε_lab = 0` for free. (A1) additionally requires `c_k`, a function of eras k−W..k−1, to *predict* `P_k`. With non-zero, unpredictable drift (minibatch noise, teammates' private data) this forces `ε_suf ≥ Ω(δ)`, plus the lag `δ(W+1)/2` if c averages the window. "(A1) with ε_suf = 0" is then essentially "no non-stationarity".
4. **(A2) is not a real assumption.** Given the realised era policies, the transition's noise is fresh, so past episodes are independent of it; this is just the Markov property. The real risks are elsewhere:
   - (i) H0 (mid-episode updates);
   - (ii) the encoder ψ is trained *on* the transition. Each `W_k` is a unique set, so an expressive encoder can turn `c_k` into an era ID and `Q(h, c_k, a)` can fit era-specific realised noise. That is unbiased per c but high-variance, and it creates the winner's curse in §3.5;
   - (iii) online vs target encoder: "the same `c_k` on both sides" does not hold exactly when the bootstrap uses the target encoder.

**The core problem: what Thm 6 really says.** With tabular Q and injective labels, slices decouple, because the era-consistent bootstrap never mixes slices. Slice `c_k` is fitted *only* on era-k transitions. Therefore:
- SCQ (tabular) is exactly a bank of independent per-era IQLs. `Q(·, c_now, ·)` is IQL trained on the current era's data alone, i.e. IQL with A = 1.
- "Regardless of buffer size" is vacuous: the extra buffer contributes zero samples to `Q(·, c_now, ·)`.
- The variance has *moved* to per-slice estimation, where each slice has `n_u` transitions (one update's worth). Cor 3a's dilemma is a finite-sample bias/variance trade-off. A population (infinite-data-per-era) statement cannot resolve it. At the population level, IQL with A = 1 also has zero bias.
- **The comparison with IQL is not like for like.** It compares SCQ's population bias at infinite data per slice with IQL's population bias at a fixed mixed buffer. The fair comparison is at equal data. IQL with recency window A has bias `≈ C_γ δA/2` and variance `σ/√(A n_u)`. SCQ with pooling bandwidth ρ has bias `C_γ ρ` and variance `σ/√n_P(ρ)`. Under monotone drift with no recurrence, `n_P(ρ) = n_u ρ/δ`, which gives **exactly the same trade-off as recency weighting** (confirmed numerically, see Prop 8).
- **Acting with `c_now` = `c_K` at the start of era K.** The slice `c_K` has no era-K data yet, so action selection relies entirely on interpolation in c, i.e. on unproven generalisation.

**Corrected statement (Thm 6′).** Assume tabular Q over (h, c, a), a frozen buffer, slice weights `ω^c_k`, H0, and (A1′) with `ε_lab`. Then:
- (a) the population regression target is `E[y | h, a, c] = Σ_{k: c_k = c} ω^c_k(h,a) T_k Q(·, c, ·)(h,a)`;
- (b) slices decouple, each slice operator is a γ-contraction, and `||Q^c − Q*_{M_k}|| ≤ C_γ ε_lab` for every k with `c_k = c`. With injective labels, `Q^{c_k} = Q*_{M_k}` exactly;
- (c) under (A1) instead, `||Q^{c_K} − Q*_{M_K}|| ≤ 2 C_γ ε_suf`.

*Remark.* In this regime, slice `c_K` uses only era-K data. The sample efficiency of SCQ relative to IQL with A = 1 is determined entirely by generalisation across c (Prop 8), which this theorem does not address.

### Proposition 7 (context is necessary)

**Verdict: false as stated; true but tautological after the fix.**
- **Counterexample.** IQL with a buffer of one era, or on-policy Q-learning with no replay, has population fixed point `Q*_now`. No exogenous context is needed. In Ex 3b with A = 1: `Q = (−20, 10, 5)`, best response y.
- **What is actually shown.** *For a fixed buffer containing eras whose kernels differ at some (h,a) with positive ω, every context-free population estimator has fixed point `Q̄ ≠ Q*_now`.* That is Prop 3 restated. In tabular, SCQ "keeps" old data while not using it for `c_now`, which is operationally the same as discarding it. Necessity of context in the sense "context changes what is achievable" is **not established**. It would need a statement at matched sample size, showing that pooling through c beats every context-free estimator, including small-buffer IQL.
- **Wrong numbers.** "The gap is 5 at the chosen action" is incorrect:
  - at the chosen action z, `Q̄(z) = Q*_now(z) = 5`, so the gap is 0;
  - the policy *regret* is 5 (z vs y);
  - the sup-norm Q-gap is 15, at both x and y.

  For reference, the Prop 3 bound with γ = 0 and R_max = 20 gives 40 · 0.5 = 20. The span version (span 30 · 0.5) gives 15, which is tight.
- Under a converged joint policy and a FIFO buffer, IQL's buffer eventually holds only limit-era data. Its rest points therefore coincide with SCQ's (see Remark 11). The "fixed point changes" claim only concerns transients.

### Proposition 8 (kernel-metric pooling)

**Verdict: heuristic, not rigorous. "Never worse" is wrong for a learned metric and is a comparison of bounds, not errors.**

The simulation-lemma step is correct: `||Q*_k − Q*_{k'}|| ≤ C_γ sup TV(P_k, P_{k'})`, with the same constant as above. The rest has these problems:
1. **`err(ρ) ≲ C_γ ρ + σ/√n_P(ρ)` is not derived.**
   - The bias part is rigorous via Prop 3, using sup TV within the ball.
   - The variance part ignores bootstrapping error amplification (factors of `1/(1−γ)`) and per-(h,a) coverage (concentrability). n has to be counted per (h,a), and in history space that count is about 1.
   - "A Lipschitz class in c with `d ≍ d_P` does this implicitly" is not a theorem. A Lipschitz class does not perform ball averaging; the effective bandwidth depends on regularisation and data.
2. **Oracle metric.** "`n_P(δA) ≥ n_time(A)`, so SCQ is never worse" assumes the ball is taken in the true `d_P`. With a learned label `c_k = c*_k + η_k`, the ball's bias becomes `C_γ(ρ + 2η)`. Under monotone drift, the time ball *is* the kernel ball, so SCQ can only be worse.
3. **Bounds are not errors.** A time-window estimator's actual bias can be far below `δA`, for example through cancellation under oscillation. Comparing upper bounds does not order the estimators.
4. **Wrong metric.** `sup_{h,a} TV` over an infinite history space is close to 1 for almost any teammate change, so it is degenerate. The tightest metric for which pooling bias is controlled is `d_Q(k, k') = ||Q*_k − Q*_{k'}||`, and `d_P` only upper-bounds it. §3.3 trains the encoder with TD gradients (value-equivalence), which pushes the learned metric toward `d_Q`, not `d_P`. The proposition and the method are inconsistent. A reasonable fix is to state Prop 8 with `d_Q` or an occupancy-weighted TV.
5. **Lag does not appear but noise does.** This is fine but should be said. If all labels lag uniformly, `d(c_k, c_K) ≈ d_P(P_{k−L}, P_{K−L}) ≈ d_P(P_k, P_K)` under smooth drift. What hurts pooling is label noise and blurring, not lag.

**Numerical counterexample** (`p8b.py`, `scq_checks.py`). Setup:
- 1-D kernel parameter `θ_k`; each era gives a sample mean with noise σ/√20, σ = 1;
- learned label `c_k = θ_k + N(0, s²)`;
- estimator at "now" = mean of per-era means inside the ball (kernel) or the last A eras (recency);
- each method uses its own MSE-optimal ρ or A (oracle tuning); 300–400 replications.

| drift | label noise s | best recency MSE | best kernel-ball MSE |
|---|---|---|---|
| monotone, δ = 0.005, K = 200 | 0 (oracle) | 0.00445 | 0.00446 (tie, as predicted) |
| monotone | 0.05 | 0.00445 | **0.00766** |
| monotone | 0.15 | 0.00445 | **0.0275** |
| recurrent sin, at a peak (K = 212) | 0 | 0.00893 | **0.00159** (SCQ 5.6× better) |
| recurrent, at a peak | 0.15 | 0.00893 | **0.0171** (SCQ worse) |
| recurrent, at a zero crossing (K = 225) | 0 (oracle) | **0.00027** | 0.00092 (oracle kernel ball loses) |

Reading:
- Pooling by kernel metric helps only with recurrence *and* low label noise.
- Under monotone drift it is at best a tie.
- Even the oracle metric is not uniformly better than a time window.

**Corrected statement (Prop 8′, honest version).** Suppose labels satisfy `|d(c_k, c_{k'}) − d_Q(k, k')| ≤ η` for all k, k'. Then the pooled slice fixed point at radius ρ has bias `≤ C' (ρ + 2η)`, where C′ is the constant of `d_Q` (or `C_γ` if `d_Q` is replaced by sup-TV). Under monotone drift (`d_Q` increasing in |k − k'|), the set of eras in any kernel ball equals a recency window when η = 0. Kernel pooling then has the same bias–sample trade-off as recency, and is strictly worse in its bias bound when η > 0. It can strictly improve when `{k : d_Q(k, now) ≤ ρ}` contains eras outside every recent window (recurrence).

### Proposition 9 (window W)

**Verdict: algebra correct (constant omitted); objective misspecified; forecast claim conditional.**
- `f(W) = √(d/(W n_u)) + δW/2` gives `W* = (√(d/n_u)/δ)^{2/3}` and `f(W*) = (3/2)(δ d/n_u)^{1/3}`. Numerical check with d = 50, n_u = 1000, δ = 1e-3: grid minimiser W = 36.84 = formula; f = 0.05526 = 1.5 (δd/n_u)^{1/3}.
- **Known.** This is the sliding-window rate for non-stationary bandits and RL: window ∝ (variation)^{−2/3} (Garivier & Moulines 2011; Besbes, Gur & Zeevi 2014; Cheung, Simchi-Levi & Zhu 2020). It should be cited as such.
- **Wrong objective.** For Thm 6′ the labels need only be consistent. For Prop 8′, uniform lag cancels (point 5 above). The lag term `δW/2` matters only for (A1)-style forecasting and for acting before the slice is fitted. For the pooling metric, the real trade-off is label noise `√(d/(W n_u))` vs temporal blurring: a window of W smooths away kernel differences on time-scales shorter than W.
- **Drift forecast.** A first-order extrapolation `c_K + η(c_K − c_{K−Δ})` increases variance:
  - for the two-point form, the factor is `(1+η)² + η²`;
  - for least-squares extrapolation over W points, predicting one step ahead costs ≈ 4× variance.

  With bias `O(δ̇ W²)`, the optimum is `W* ∝ (√(d/n_u)/δ̇)^{2/5}` with error `∝ δ̇^{1/5} (d/n_u)^{2/5}`. That beats the zeroth-order rate only when `δ̇ ≲ δ^{5/3} (d/n_u)^{−1/3}` (up to constants). "W* larger and error smaller" therefore holds only under that condition.

### Proposition 10 (invariance to own exploration)

**Verdict: false unless c is already exactly sufficient; then trivial.**
- **Counterexample.** In co-learning, the agent's own policy `μ_k` changes with training: its ε schedule, its greedy policy. Era k is a deterministic function of training time. So any statistic of μ (e.g. the agent's own action entropy in `W_k`) is a near-perfect proxy for k, and hence for `P_k`. Suppose the kernel signal in `W_k` is weak, e.g. teammate changes affect only rarely visited histories. Then encoding μ strictly reduces `L_pred`. A bottleneck that removes μ-information *loses* sufficiency. This is the fingerprint effect: SCQ's encoder will rediscover the fingerprint.
- **Formally.** If several eras share a context c, the population minimiser is `p(·|h,a,c) = Σ_k P(k|h,a,c) P_k` with `P(k|h,a,c) ∝ w_k d_k^{μ_k}(h,a)`. That depends on μ through `d_k`, which is the same mechanism as ω in Prop 3. "Independent of μ" holds only when c identifies `P_k`, and only on `supp(d_k)`.
- None of this harms exogeneity. Encoding μ from *past* episodes is not hindsight. Prop 10 is simply not needed for the method's correctness, and should be dropped or restated as: *if c is sufficient, μ-information is redundant.*

### Remark 11 (all agents use SCQ)

**Verdict: the Nash statement is conditional and near-tautological; the "removes cycles" claim is wrong.**
- **What survives.** "If the joint policy converges, each Q converges to a best response to the limit, so rest points are Nash." This needs exact sufficiency, tabular Q, and the history-policy class. With ε-greedy, the rest points are best responses to ε-perturbed teammates, i.e. Nash of the perturbed game. The same conclusion holds for IQL with a *finite FIFO buffer*: once the joint policy is stationary for A updates, the buffer is single-era and `Q̄ = Q*_now`. So SCQ and IQL have the same rest points, and the remark does not distinguish them.
- **Counterexample (lagged best response cycles).** Idealised SCQ acts greedily w.r.t. `Q(·, c_now)`, i.e. it best-responds to the teammate's latest (lagged) policy. In the Ex 3b game, starting from (x, y), with ε-greedy perturbation ε = 0.1:

  ```
  SCQ (lagged BR):   yx, xy, yx, xy, yx, xy, ...   (reward −20 forever)
  IQL+replay (FP):   yx, zz, zz, zz, zz, ...       (reward 5)
  ```

  With lag L (`c_now` built from W updates), `a_1(t) = a_2(t−L)` and `a_2(t) = a_1(t−L)`, so from any miscoordinated start the agents swap every L eras and never coordinate. The drift forecast does not help: each agent forecasts that the other is moving to the other's old convention. Fictitious play converges in identical-interest games (Monderer & Shapley 1996), and the replay mixture is FP (Prop 3′ point 3). **The averaging that SCQ removes from the value fixed point is exactly what stabilises co-learning.**
- **"Q learning rate faster than δ" is the wrong regime.** Fast best responses plus moving teammates is best-response dynamics, the regime that cycles. Convergence results in identical-interest games come from *slow policy* adaptation: smooth FP, log-linear learning, inertia.
- **Suggested fix (theory and method).** Keep era-consistent *values*, but add inertia at the *policy* level. Examples:
  - act with a softmax or a mixture over `Q(·, c_k)` for recent k;
  - act on a slowly averaged context;
  - use the §3.5 bank with an averaging rather than max operator.

  Then prove a smooth-FP-style result. This is where a genuine new theorem could be.

### §3.5 optimistic extension (theoretical claim)

"Because c is exogenous, the max does not chase luck" is false at finite sample. Each `Q(h, c_k, a)` is estimated from about `n_u` transitions of era k and contains that era's realised luck, including teammates' realised exploration noise. Even with identical kernels in every era, `E[max_{c ∈ B} Q̂] − Q ≈ σ √(2 ln B / n)`. Simulated with σ = 1:

| B | n per era | bias |
|---|---|---|
| 10 | 10 | +0.49 |
| 100 | 10 | +0.79 |
| 100 | 100 | +0.25 |
| 1000 | 50 | +0.46 |

Exogeneity removes *population* hindsight bias, not the order-statistics bias.

---

## 3. Novelty assessment

| Piece | Status |
|---|---|
| Lemma 1, Cor 1a | Known: JESP best-response POMDP (Nair et al. 2003); Oliehoek & Amato 2016 |
| Lemma 2 | Standard policy-independence of belief/observation kernels |
| Prop 3 | Fitted-Q on a mixture plus the simulation lemma (Kearns & Singh 2002). The explicit `ω_k(h,a)` form for the MARL replay is useful exposition. Its correct reading is fictitious play / NFSP (Heinrich & Silver 2016), which the proposal does not mention. |
| Cor 3a | Known qualitatively (Foerster et al. 2017) |
| Prop 4 | Tower property |
| Prop 5 | Known return-conditioning bias (Paster et al. 2022; Štrupl et al. 2022; Yang et al. 2022) |
| Thm 6 | Contextual / HiP-MDP fixed point (Hallak et al. 2015; Doshi-Velez & Konidaris 2016). In the proven regime it reduces to per-era Q-learning. |
| Prop 7 | Restatement of Prop 3 |
| Prop 8 | Kernel-smoothing bias–variance; the *recurrence* argument for co-learning is the one potentially new idea, but is unproven |
| Prop 9 | Sliding-window non-stationary rate (Garivier & Moulines 2011; Besbes et al. 2014; Cheung et al. 2020) |
| Prop 10 | Incorrect as stated |
| Remark 11 | Conditional and shared with IQL-FIFO; the cycle claim is reversed |

**What could become a real contribution:**
- (a) A matched-sample-size theorem showing that pooling by a learned value-equivalent metric beats every recency or fingerprint scheme under a *recurrence* condition, with explicit label-noise tolerance (Prop 8′ made rigorous, e.g. in a linear or kernel FQI setting).
- (b) A co-learning result: era-consistent values plus policy-level inertia converges in identical-interest Dec-POMDPs (smooth-FP style), while lagged best response (plain SCQ) and value-mixing (IQL) each fail on explicit instances. P3-b and the cycle above are candidate separating examples.
- (c) The occupancy-weighted version of the bias bound, so the numbers are not vacuous at γ = 0.99.

As written, describing "Lemmas 1–2, Props 3–5, 7–8" as "the strongest part of the contribution" (§5.5) would not survive review. Most of these are known, and the two that carry the SCQ-vs-IQL comparison (Thm 6, Prop 7) are trivial or false in their current form.

---

## 4. Minimal edit list (if the authors keep the current structure)

1. Add `Σ_{s'}` to the kernel formula. State H0 (era constant within an episode) or bound its effect.
2. Lemma 1: merge with Lemma 2. Assumptions: reward observed, unrestricted history policies, independent action randomness. Cite JESP.
3. Prop 3: tabular, frozen buffer, population operator. Add the FP interpretation and counterexample P3-b. Use span instead of 2·V_max.
4. Cor 3a: replace δA/2 with δ(A−1)/2 under uniform ω and δ(A−1) in the worst case.
5. Ex 3b: fix `d_k`; correct the title; drop "pushes teammate toward z".
6. Thm 6: renormalise ω within the slice; replace (A1) by (A1′) for (b); fix the factor 2 in (c); add the remark that slice `c_K` uses only era-K data. Remove "regardless of buffer size" and "dilemma resolved".
7. Prop 7: restate as "with the same mixed buffer, every context-free estimator is biased". Correct "gap 5" to "regret 5, sup-gap 15".
8. Prop 8: oracle-metric caveat; label-noise term; `d_Q` instead of sup-TV `d_P`; equality under monotone drift.
9. Prop 9: constant 3/2; cite sliding-window literature; reframe W as noise vs blurring; condition for the forecast.
10. Prop 10: drop, or restate conditionally on sufficiency.
11. Remark 11: shared rest points with IQL-FIFO; lagged-BR cycle counterexample; propose policy-level inertia.
12. §3.5: winner's curse ≈ σ√(2 ln B / n).
