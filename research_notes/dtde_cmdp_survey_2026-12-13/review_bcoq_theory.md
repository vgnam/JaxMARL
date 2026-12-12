# Adversarial theory review: BCO-Q (Belief-Credible Optimistic Q-learning)

*Reviewer stance: strict ICML theory reviewer. Scope: §2–§4 of `bcoq_proposal.md` (method as it bears on the theory, Props 1–6, the κ gate, the toy). I ran no RL training and no JAX code. All numbers below come from CPU-tiny numpy scripts in the scratchpad:*

- `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\toy_bco.py` (the proposal's toy, unchanged)
- `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\toy_bco_infovariant.py` (the toy with action-dependent information, plus the Bayes-optimal policy)
- `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\bcoq_props.py` (Prop 1 under misspecification, Prop 3, Prop 5, Prop 6, bootstrap VPI)
- `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\bcoq_colearn.py`, `bcoq_colearn_extra.py`, `bcoq_colearn_extra2.py` in the same folder (tabular co-learning of two independent agents in repeated climbing games; 60–100 seeds; about 1 min)

Constraints respected throughout: per-agent networks and local data only, standard shared ε-greedy, RAC untouched.

---

## 0. TL;DR verdict

**Reject in current form; one salvageable core.**

1. **The (1−κ) branch is not IQL.** The mode-consistent bootstrap `y_t(c) = r + γ Σ_{c'} ξ(c'|c) max_{a'} Q(τ', c', a')` is a γ-contraction. Its fixed point is the value of a **mode-clairvoyant** agent, one that sees the teammate's mode at every future step. `Σ_c b(c) Q(τ,c,a)` is then the classic **QMDP** upper bound (Littman, Cassandra & Kaelbling 1995). It is not `E[G | τ, a]`. Prop 1 is false for the method as specified, so "κ → 0 ⇒ IQL" fails. The optimism baked into the target is the expected value of mode information: γ·6.33 per step against a uniform teammate in the climbing payoffs.
2. **The κ gate measures separability, not attribution.** `x_t` contains `r_t`. If the HMM's modes absorb environment outcomes, which the likelihood cannot rule out and the anti-collapse prior favours, then `I(c;x)` is maximal, κ ≈ 1, and the credible max chases luck. In tabular co-learning on the stochastic climbing games, the luck-absorbing variant converges to (b,b) at 7.3 against an optimum of 11, exactly like hysteretic Q. "Never worse than IQL" is not guaranteed by anything in the proposal.
3. **Prop 4 does not hold by the stated mechanism.** BCO-Q does escape relative overgeneralisation (RO) in my simulations: 11.0/11.0/11.0 on the deterministic, partially stochastic and fully stochastic climbing games, against IQL ≈ 5.1–5.4 and hysteretic 10.7/9.6/7.0. But the escape comes from **per-step modes equal to the partner's observed action**, i.e. an *optimistic joint-action learner*, with the ε schedule acting as an implicit leniency schedule:
   - T = 1 works, so no within-episode stickiness is needed;
   - δ = 0 and δ = 0.2 give the same result, so credibility is irrelevant;
   - there is no SPRT anywhere in the mechanism.

   The sticky-mode version in Prop 4 contradicts §5.1, which concedes that ε does not create sticky modes. With hidden teammate actions, the debate's twin-games lemma makes it impossible for any local operator to guarantee the escape.
4. **Props 2, 3, 5 and 6 need fixes, and most are trivial.**
   - **Prop 2:** correct and trivial, but one-sided. The credible max can be *pessimistic* relative to the belief mean.
   - **Prop 3:** has a sign error. It fails, with linear regret, for any switching rate ρ > 0: with ρ = 0.2, c⁺ is credible on 121 of 200 steps. It also needs an action-independent KL lower bound, which partial observability breaks exactly while the agent acts optimistically.
   - **Prop 5:** a capacity bound that RAC's K-bin label satisfies equally. It is vacuous if ρ is learned.
   - **Prop 6:** Bayes-risk optimality plus wrong rates. A tuned window is within 15–22% of the filter.
5. **Timing bug.** The filter `b_t` uses `x_t = φ(o_t, o_{t+1}) ⊕ r_t`, which is not available when `a_t` is chosen. Acting must use the predictive `b_{t|t−1}`.
6. **What is valuable.** Three things:
   - (i) A clean **soft-label lemma.** Under a correctly specified latent-state model, smoother-weighted regression gives `E[y | τ, a, c_t = c]` with **no** hindsight bias. That is a principled line between latent-state hindsight and RAC-style outcome hindsight.
   - (ii) **Optimism over teammate-attributable observations** is robust to environment stochasticity where leniency and hysteresis are not.
   - (iii) A **possibility/impossibility pair** that could make context provably necessary. See §3.

---

## 1. Ranked findings

| # | Finding | Where | Severity | Confidence |
|---|---|---|---|---|
| F1 | Mode-consistent bootstrap ⇒ fixed point is the mode-clairvoyant Q. The belief mean is QMDP, not IQL. Prop 1 is false for the method; κ→0 does not recover IQL. | §2.2, Prop 1, κ claim | **Fatal** for "the (1−κ) part is exactly IQL" | High |
| F2 | κ = Î(c;x)/log K is high exactly when modes encode env outcomes (x ∋ r_t). The gate opens on luck. "Never worse than IQL" is unsupported. | §2.3, §5.4 | **Fatal** for the safety claim | High (mechanism); medium that a deep HMM lands there in practice |
| F3 | Prop 4 is inconsistent with §5.1. The demonstrated escape is optimistic JAL on observed partner actions; stickiness, δ and SPRT play no role. With hidden partner actions the twin-games lemma forbids a guarantee. The credible set excludes rare modes, the opposite of what RO escape needs. | Prop 4, §4 reading | **Major** (headline) | High (sim + argument) |
| F4 | Hindsight dilemma: `Q(τ,c,·)` differs across c **only if** the training weights carry information beyond τ_t. Under correct specification that is fine (F-S1). Under misspecification, smoothing over `x_t ∋ r_t` builds luck labels: Q(high) = 0.623 vs truth 0.5 on pure i.i.d. noise. | Prop 1, §2.2 | **Major** | High |
| F5 | Timing: `b_t` conditions on `o_{t+1}`, `r_t`. Prop 1 with this b is false (it conditions on the outcome). Acting needs `b_{t|t−1}`. | §2.1, §2.3, Prop 1 | **Major**, fixable | High |
| F6 | Prop 3: sign error in the prior term. Linear regret for ρ > 0 (filter floor). Needs conditional KL ≥ D under the *actions taken*, which fails when the teammate is out of view. Regret accounting ignores MAP-type disagreement with the belief mean. | Prop 3 | **Major** | High |
| F7 | Credible max is not an upper bound on the belief mean (truncation can be pessimistic). Prop 2 is one-sided and trivial, and its stated consequence holds for any δ. | Prop 2, §2.3 | Moderate | High |
| F8 | Prop 5 is a capacity bound: (i) RAC's K-bin label satisfies the same bound; (ii) vacuous when ρ is learned; (iii) averages over c, while optimism takes the max; (iv) units and constant factor wrong; (v) the return-level bias does not vanish (≈ 0.8 sd of G at every T). | Prop 5 | Moderate | High |
| F9 | Prop 6 is trivial under the correct model and false under misspecification. Rates are wrong: the window error decays exponentially, the optimal window is ≈ log(1/ρ)/D (not 1/ρ), and a tuned window is within 1.15–1.22× of the filter. Known quickest-detection results. | Prop 6 | Moderate | High |
| F10 | B1 as used in the toy: "belief-mean = IQL with memory" holds only because information is free in the toy. With action-dependent information, a converged recurrent IQL (= Bayes-optimal policy) gets 50.7 > credible max 50.5 > belief mean 50.0. For a fixed teammate population, BCO-Q can never beat a converged recurrent IQL. | B1, §4 | Moderate | High |
| F11 | Small issues: `ξ(c'|c) = ξ(c,c')/γ_t(c)` is undefined at γ_t(c)=0; T_ψ should condition on a_{t−1}; the H_ρ formula does not match the defined T; the DAC limitation is unverified (the authors say so). | §2, Prop 5 | Minor | High |

---

## 2. Per-claim review

### 2.0 Method-level issues that the theory inherits

**Timing (F5).** The filter is written `b_t(c) ∝ p_ψ(x_t | c, h_t, a_t) Σ T b_{t−1}`, with `x_t = φ(o_t, o_{t+1}) ⊕ r_t`. Computing `b_t` needs `o_{t+1}` and `r_t`, which arrive after `a_t`. At decision time the only causal belief is the predictive `b̂_t = Σ_{c'} T_ψ(· | c', h_{t−1}) b_{t−1}(c')`. Everything in §2.3 and Props 1–3 must use `b̂_t`. With the posterior `b_t`, the Prop 1 identity becomes `Σ_c P(c_t=c | τ_t, x_t) Q(τ_t,c,a)`. That conditions on the outcome of the very action being evaluated, so it is not `E[G | τ_t, a]`. At inference it is not computable at all.

**ξ conditional.** `ξ_t(c'|c) = ξ_t(c,c')/γ_t(c)` is undefined when the smoother rules c out. In the loss the term is multiplied by γ_t(c) = 0, so it is harmless, but write the loss as `Σ_{c,c'} ξ_t(c,c')[Q(τ,c,a) − r − γ Q̄(τ',c',·)]²` (same population minimiser, no division).

**Transition model.** `T_ψ(c_t | c_{t−1}, h_{t−1})`: if teammates react to agent i's last action, `h_{t−1}` must contain `a_{t−1}`. Otherwise the model assumes modes ignore i and is misspecified in exactly the reactive-partner case that motivates the method.

### 2.1 Proposition 1 (belief mean ≡ IQL), point (a)

**What is right.** The tower property is right. If `Q(τ,c,a) = E[G | τ, a, c_t = c]` and `b̂_t(c) = P(c_t = c | τ_t)` with `c_t ⟂ a_t | τ_t`, then `Σ_c b̂_t(c) Q(τ,c,a) = E[G | τ, a]`.

**Is `c_t ⟂ a_t | τ_t` plausible?** Yes, for simultaneous-move environments (LBF, Pursuit, MPE, SMAX, matrix games), provided c_t is the teammate's latent state *at decision time* and own action randomness is private. Teammates reacting to agent i's *past* actions is harmless, because those actions are in τ_t. A reaction to `a_t` shows up in `c_{t+1}`, which is fine as long as T_ψ conditions on `a_t` (see above). The assumption fails if:
- teammates see `a_t` before acting in the same step (turn-based games, e.g. Hanabi);
- exploration randomness is correlated across agents (shared seeds);
- the "mode" is defined by the within-step response to `a_t`.

**Does conditioning the smoother on future own actions bias the target?** No, under a correctly specified model. Own-policy factors `μ(a_s | h_s)` cancel in `p(c_t | x_{1:T}, a_{1:T})`: this is policy-invariance of the local kernel, SCQ Lemma 2. BCO-Q's policy is a function of h, through b and Q, so it qualifies.

**Smoothed-hindsight targets: the soft-label lemma (salvageable, F-S1).** The population minimiser of `Σ_c γ_t(c)[Q(τ,c,a) − y]²` is

`Q(τ,c,a) = E[γ_t(c) y | τ, a] / E[γ_t(c) | τ, a]`.

Suppose (i) γ_t is the *true* posterior `P(c_t = c | F_T)` and (ii) y is F_T-measurable. Then `E[γ_t(c) y | τ,a] = E[1{c_t=c} y | τ,a]` and `E[γ_t(c) | τ,a] = P(c_t = c | τ, a)`, so

`Q(τ,c,a) = E[y | τ, a, c_t = c]` **exactly**.

So, unlike RAC, there is **no information-relaxation bias at the population level when the latent model is correct**. Smoothing is the EM-style soft label of a genuine latent variable. A true teammate state at time t is independent of *future exogenous* noise given τ_t, so `max_c` is optimism about the teammate's hidden state (intended), not about luck. This is the cleanest positive result in the proposal and should be stated as a lemma.

**The dilemma (F4).** The same calculation shows why everything hinges on specification. If the weights were τ_t-measurable (for instance the predictive `b̂_t`), every head would get the same target `E[y | τ, a]`, so `Q(τ,c,a)` would be equal for all c and the optimism would be zero. **For the heads to differ, γ_t must contain information beyond τ_t: either the outcome of step t (x_t) or the future.** Whether that information is "teammate state" or "luck" is decided entirely by the emission model's attribution, and the model is always misspecified: teammates are GRU policies, not K-mode HMMs. Under misspecification, the martingale property `E[γ_t | τ_t] = b̂_t` fails, Prop 1 fails, and the smoother turns realised rewards into labels.

*Counterexample (`bcoq_props.py`).*
- **Truth:** `x_t ~ Bern(0.5)` i.i.d.; there are no modes at all.
- **Model:** a 2-mode sticky HMM with emissions 0.3/0.7 and ρ = 0.05.
- **Target:** `y_t = r_t ∈ x_t`.
- **Learned values:** smoother-weighted regression gives Q(low) = 0.377 and Q(high) = 0.623; the truth is 0.5 for both.
- **Belief mean:** 0.500 on average, but 0.584 at histories with b̂(high) > 0.7.
- **Credible max:** picks 0.623 whenever "high" is credible. That is +25% of the reward range, pure luck.

**Corrected statement (Prop 1′).** Assume: a correctly specified latent model; the predictive belief `b̂_t`; `c_t ⟂ a_t | τ_t`; tabular/realisable Q; and the *policy-consistent* bootstrap of §2.2 below. Then `Σ_c b̂_t(c) Q^π(τ,c,a) = Q^π(τ,a)`. With the bootstrap as written, the identity is false (F1).

### 2.2 The mode-consistent bootstrap, point (b)

**Operator.** Using the soft-label lemma on pairs `ξ_t(c,c')`, the population target is

`(𝒯Q)(τ,c,a) = E[ r_t + γ max_{a'} Q(τ_{t+1}, c_{t+1}, a') | τ_t = τ, a_t = a, c_t = c ]`.

**Contraction.** Yes. 𝒯 is the Bellman *optimality* operator of the process on the augmented state (τ, c). Its kernel `P(τ', c' | τ, c, a)` is policy-invariant by the SCQ Lemma 2 argument. The max is non-expansive and conditional expectation averages, so `‖𝒯Q − 𝒯Q'‖_∞ ≤ γ‖Q − Q'‖_∞`. This is tabular/realisable only; with function approximation the projected operator need not contract.

**Fixed point.** `Q^or(τ,c,a)`: the optimal value of an agent that **observes the teammate mode `c_s` at every future step s > t** before choosing `a_s`. That is neither:
- the POMDP-optimal value (what a converged recurrent IQL learns, see F10), nor
- the value of the deployed policy (ε-greedy on `Q_act`, which does not see c).

**Belief-mean branch = QMDP.** We have

`Σ_c b̂(c) Q^or(τ,c,a) = E[r + γ E_{c'|τ'} max_{a'} Q^or(τ',c',a')] ≥ E[r + γ max_{a'} Σ_{c'} b̂'(c') Q^or(τ',c',a')]`.

The gap at each step is the expected value of perfect mode information (EVPI), compounded through γ. This is exactly QMDP. QMDP is known to be optimistic and to never take actions *for* information (Littman et al. 1995; Hauskrecht 2000). Numbers in the climbing payoffs, with the next mode distributed as the teammate's action (`bcoq_props.py`):

| next-step teammate distribution | `E_{c'} max_{a'} Q` | `max_{a'} E_{c'} Q` | built-in optimism per bootstrap |
|---|---|---|---|
| uniform (ε = 1) | 8.00 | 1.67 | γ·6.33 |
| ε-greedy on b, (0.05, 0.9, 0.05) | 7.15 | 5.10 | γ·2.05 |

Consequences:
- the "(1−κ) = IQL" claim is false;
- at κ = 0 the agent is a QMDP agent with an optimistic target;
- the optimistic branch adds a second layer of optimism on top.

**Which policy does it evaluate?** None that is ever executed. The target policy is "per-mode greedy with clairvoyance". The behaviour policy is "ε-greedy on a κ-mixture with a common action across modes". This is off-policy control toward an unreachable comparator.

**Fix (policy-consistent bootstrap).** Use `a'^* = argmax_{a'} Q_act(τ', a')`, one action for all modes since the agent cannot see c', in

`y_t(c) = r + γ Σ_{c'} ξ(c'|c) Q̄(τ', c', a'^*)`.

At κ = 0, aggregating with `b̂` and using the tower rule gives

`Σ_c b̂(c)(𝒯Q)(τ,c,a) = E[r + γ max_{a'} Σ_{c'} b̂'(c') Q(τ',c',a')]`.

The aggregate `Q̄ = Σ b̂ Q` then follows **exactly IQL's optimality operator**, which is a γ-contraction. Prop 1 becomes true, and the per-mode heads are mode-conditional evaluations of the IQL-greedy policy. For κ > 0, the aggregate follows `T^{π(Q)}` with π = greedy(Q_act). Whether that map contracts or converges is open. *That is a real theorem to prove* (see §3).

### 2.3 Proposition 2 (optimism clamp)

- **Algebra.** Correct. With `c* = argmax_{c ∈ C_δ} Q(τ,c,a)`, `Q(c*) − E_b Q = Σ_c b(c)(Q(c*) − Q(c)) ≤ (1 − b(c*)) span ≤ (1 − δ b_max) span`.
- **The stated consequence is mis-attributed.** Optimism does not need δ → 1 to vanish. For *any* δ > 0, once `b_max > 1/(1+δ)` the credible set is the MAP mode alone and the gap is `≤ (1 − b_max) span → 0`. The bound as written gives `(1−δ) span` there and is loose.
- **One-sided (F7).** `Q_opt` is **not** an upper bound on the belief mean, because modes outside `C_δ` are truncated. *Counterexample:* b = (0.85, 0.15), δ = 0.2, so mode 2 is not credible (0.15 < 0.17). With Q(·, a) = (0, 100): `E_b Q = 15` but `Q_opt = 0`. The correct two-sided statement is

  `−m_out · span ≤ Q_opt − E_b Q ≤ (1 − b(c*)) · span`,

  with `m_out = Σ_{c ∉ C_δ} b(c) ≤ min(1 − b_max, (K−1) δ b_max)`.

  The rule is "MAP plus nearby alternatives". It is optimistic only among modes that are already likely. In the RO regime the good mode is the *rare* one (see Prop 4).
- **Triviality.** This is a one-line convexity bound and should be a remark, not a proposition. Also, `span_c Q` must be per action, `span_c Q(τ,·,a)`.

### 2.4 Proposition 3 (bounded per-episode cost, SPRT), point (c)

1. **Sign error.** The log-ratio `log b(c⁺)/b(c⁰)` starts at `log b_0(c⁺)/b_0(c⁰)` and drifts by −D per step. c⁺ leaves `C_δ` when it falls below `log δ`, so

   `E[τ_exit] ≈ (log(1/δ) + log(b_0(c⁺)/b_0(c⁰))) / D`.

   The proposal has `b_0(c⁰)/b_0(c⁺)`. With b_0(c⁺) = 0.9, δ = 0.2 and D = 0.339 nats, the correct formula gives 11.23 steps (simulated: 11.58), while the proposal's formula gives **−1.73**.
2. **The sticky prior creates a floor, so regret is linear in T.** With `T = (1−ρ)I + ρπ`, the predictive belief satisfies `b̂(c⁺) ≥ ρ π(c⁺)` at every step. The LLR fluctuates, so c⁺ keeps *re-entering* `C_δ`. Simulated with the true mode fixed (`bcoq_props.py`; T = 200, δ = 0.2, D = 0.339, posterior belief, which is less credible than the predictive one the agent would act on):

   | ρ | E[# steps c⁺ credible], b_0 = 0.5 | E[first exit] |
   |---|---|---|
   | 0 | 5.9 | 4.0 (Wald 4.75) |
   | 0.01 | 19.4 | 4.2 |
   | 0.05 | 56.6 | 4.4 |
   | 0.1 | 95.2 | 5.6 |
   | 0.2 | 121.4 | 5.6 |

   For any ρ > 0, the number of optimistic steps grows linearly in T. Wald bounds the *first* exit, not the occupation time. "Bounded per episode, vs DAC's linear" holds only with ρ = 0 in the filter. That contradicts the adaptive-memory selling point of Prop 6 and §2.1: one cannot have both.
3. **Action-dependent evidence.** The emission is conditioned on `a_t`, so the per-step KL is `D(h, a) = KL(p(x | c⁰, h, a) ‖ p(x | c⁺, h, a))` and depends on the action taken, which is the optimistic action. Two regimes:
   - *Good case:* the optimistic action is the revealing one (a miscoordination is visible). Then credible max does active information gathering. In the info-dependent toy below it nearly matches the Bayes-optimal policy.
   - *Bad case:* typical for LBF with sight 2 and for Pursuit. Acting on "teammate heads to food F" takes agent i toward F, while the teammate is elsewhere and **out of view**. Then φ ≡ 0, D = 0, the LLR stops moving and drifts toward π under ρ > 0, and c⁺ stays credible indefinitely.

   The assumption must be `E[log-LR increment | F_{t−1}] ≥ D` **under the actions the optimistic policy takes**. That is an identifiability-under-own-policy condition (cf. partial monitoring), not a property of the emission model alone.
4. **The model must be right.** The LLR uses `p_ψ`. Its drift under the *true* law is `E_true[log p_ψ(x|c⁰)/p_ψ(x|c⁺)]`, which can be ≤ 0 under misspecification. Then there is no supermartingale and no bound.
5. **Regret accounting.** By the performance-difference lemma, regret against the belief-mean policy is `Σ_t E_{π_opt}[A^{π_bm}(τ_t, a_bm) − A^{π_bm}(τ_t, a_opt)]`. Two corrections:
   - "span" must be the action gap of `Q^{π_bm}` under the true mode, not `span_c Q`;
   - actions also differ when c⁺ is *not* credible, because the singleton credible set gives MAP-greedy behaviour, not belief-mean behaviour (F7).

   So the regret is not supported only on "c⁺ credible" steps.
6. **"Needs a rigorous proof" is easy once the assumptions are fixed.** Assume ρ_filter = 0 (or a floor condition), a correct model, conditional KL ≥ D under the executed actions, and LLR increments bounded by L. Optional stopping on `S_t + tD` gives `E[τ] ≤ (log(1/δ) + log(b_0(c⁺)/b_0(c⁰)) + L)/D`. This is standard (Wald; Lai, sequential analysis; Tartakovsky et al. 2014) and gives no novelty.

### 2.5 Proposition 4 (escape from relative overgeneralisation), point (d)

**Internal inconsistency.** Prop 4 posits a teammate with two sticky modes, "coordinate" and "other", where "coordinate" is rare early "because of ε". §5.1 concedes that ε exploration is i.i.d. per step and **does not create sticky modes**. Early in co-learning, teammates' greedy policies have no persistent intention, so there is no sticky coordinate mode. Then either:
- the HMM collapses, κ ≈ 0, and we get QMDP/IQL, which suffers RO; or
- it becomes a per-step mixture with ρ → 1.

Modes form only *after* coordination has emerged, which is circular.

**Credible sets exclude rare modes.** With prior π(coop) small, coop is credible at episode start only if `π(coop) ≥ δ π(other)`, i.e. `π(coop) ≥ δ/(1+δ) = 0.167` for δ = 0.2 and K = 2. Below that, BCO-Q acts on Q(other) (MAP) and is *more* conservative than the belief mean. That is the opposite of lenient learning, which is optimistic precisely about rare good outcomes.

**What actually happens: tabular co-learning.** Setup (`bcoq_colearn.py`):
- repeated climbing games from `jaxmarl/environments/matrix_game/matrix_game.py`;
- T = 5, state = previous joint action, partner action visible after the step, as in the proposal's toy;
- two independent learners, α = 0.1, γ = 0.5, ε linear 1 → 0.05 over 60% of 3000 episodes;
- 100 seeds; small random Q init to break ties. With zero init, argmax ties favour action "a", which is the optimum, and that confounded a first run.

For BCO-Q, the mode is the partner's realised action (perfect separation, oracle smoother), the predictive belief is an EMA partner model, and the bootstrap is mode-consistent.

| greedy reward/step (opt = 11) | climbing | partially stoch. | fully stoch. |
|---|---|---|---|
| IQL | 5.13 | 5.12 | 5.35 |
| hysteretic (β = 0.1) | 10.67 | 9.59 | 6.98 (→ bb) |
| BCO κ=0 (QMDP) | 6.61 | 5.80 | 6.25 |
| **BCO κ=1, δ = 0.2** | **11.00** | **11.00** | **11.00** |
| BCO κ=1, δ = 0.05 | 11.00 | 11.00 | 11.00 |
| BCO "luck" (mode = partner action × env coin) | 11.00 | **7.30 (→ bb)** | **7.31 (→ bb)** |

Ablations (`bcoq_colearn_extra*.py`, 60 seeds):
- **T = 1** (no within-episode structure at all): BCO 11.00, IQL 5.05. *Stickiness is irrelevant.*
- **δ ∈ {0, 0.05, 0.2}** gives the same or nearly the same result everywhere: 11.0 with ε₀ = 1 (δ = 0 also checked on climbing and fully stochastic); 8.1–8.2 with ε₀ = 0.3 and 3000 episodes; 10.0 (δ = 0) vs 9.6 (δ = 0.2) with ε₀ = 0.3 and 6000 episodes. *Credibility is irrelevant, or slightly harmful.* δ = 0 is plain max over all partner actions, i.e. distributed/optimistic JAL.
- The belief mean over the same mode-conditioned Q (QMDP) fails like IQL. *The optimism matters, the belief does not.*

**Interpretation.**
- With per-step modes equal to the partner's action, BCO-Q is an **optimistic joint-action learner**: Claus & Boutilier 1998 JAL plus Lauer & Riedmiller 2000 distributed-Q optimism, gated by the predicted partner policy.
- The **ε schedule is the leniency schedule.** A non-greedy partner action is credible iff `ε/|A| ≥ δ(1 − ε + ε/|A|)`, i.e. `ε ≥ δ|A| / (1 + δ(|A|−1))` (= 0.43 for |A| = 3, δ = 0.2). While ε is above that, the agent maxes over all partner actions; below it, it best-responds to the partner's greedy action. So "no leniency schedule needed" is false: the schedule is ε, with the same fragility. When ε₀ is low and coverage poor, the escape degrades (8.1 with ε₀ = 0.3).
- The robustness to env noise (11.0 on fully stochastic, where hysteretic gets 7.0) comes from **conditioning on the partner's observed action**, not on reward. As soon as the mode also absorbs the env coin ("luck" row), BCO-Q fails exactly like hysteretic, while κ would read ≈ 1.

**Hidden teammate actions.** With hidden actions and reward-only emissions (e.g. MPP with `dac` observations), the debate's twin-games lemma applies:
- **Game A:** deterministic climbing, teammate plays a or b with probability ½ (exploration).
- **Game B:** own action a pays 11 or −30 by an env coin, teammate irrelevant.

Both games produce the same law of `(h, a_i, r)`, so BCO-Q behaves identically in both. Optimism is right in A and is luck-chasing in B. **No local operator, BCO-Q included, can guarantee the escape without teammate-attributable observations.**

**Comparison with OFU.** BCO-Q's optimism is over *aleatoric* uncertainty about the teammate's state, and it shrinks with within-episode evidence, not with visit counts. RO is not an epistemic problem: it persists with infinite data. So OFU/UCB does not fix it, while leniency, hysteresis and distributed Q (optimism over teammates' stochasticity) do. BCO-Q belongs to the leniency family. Its only potential edge over leniency is attribution: optimism conditioned on teammate features rather than on reward, which is robust to env noise. The sticky-HMM, SPRT and credible-set machinery do not contribute to that edge in any instance I could construct.

**Closest prior art to discuss.**
- **I2Q** (Jiang & Lu 2022). Q over (o, o′) with a max over next observations is "max over all modes" with mode = next local observation, and that observation includes env noise.
- **FMQ** (Kapetanakis & Kudenko 2002).
- **Lenient learners** (Panait et al. 2008; Wei & Luke 2016).
- **Distributed Q** (Lauer & Riedmiller 2000).
- **Hysteretic Q** (Matignon et al. 2007).
- **JAL** (Claus & Boutilier 1998).

### 2.6 Proposition 5 (luck-induced optimism bounded by stickiness), point (e)

- **Entropy bound.** `I(c_{1:T}; noise) ≤ H(c_{1:T}) ≤ log K + (T−1)·H(c_t | c_{t−1})` is correct. For the T defined in §2.1, `H(c_t|c_{t−1}) ≤ h(ρ) + ρ H(π) ≤ h(ρ) + ρ log K`, not `ρ log(K−1)`. The proposal mixes bits and nats. Because ρ = ρ_ψ(h) is learned and history-dependent, the bound needs `sup_h ρ(h)`. **If ρ can reach 1, the bound is T log K, and the Pinsker step gives `span·√(2 log K) ≥ 1.18·span`: vacuous.**
- **Pinsker step.** Per step, `|E[f|c] − E f| ≤ span(f)·TV ≤ span(f)·√(KL/2)`. Averaging, using independence of the noise across steps (`Σ_t I(c_{1:T}; ε_t) ≤ I(c_{1:T}; ε_{1:T})`) and Jensen, gives an *average* per-step bias `≤ span·√(I/(2T))`. The proposal's `√(2I/T)` is 2× loose. It is valid if "span" is replaced by sup|f|.
- **Average vs max.** The bound averages over c weighted by b. Optimism takes the **max over the credible set**. For a single credible c, `KL(P(ε|c) ‖ P(ε)) ≤ log(1/b(c)) ≤ log(K/δ)`, which does not shrink with T.
- **The return-level bias does not vanish.** Q estimates a return over the horizon, so the relevant bias is T times the per-step bias, `≈ span_r √(T·I/2)`. That is the same order as the return's standard deviation. Check (`bcoq_props.py`): G = Σ of T i.i.d. ±1, label c = sign(G). This is a legal ρ = 0, K = 2 sticky label:

  | T | E[G | c=+] | sd(G) | corrected Pinsker bound | proposal's bound |
  |---|---|---|---|---|---|
  | 10 | 3.27 | 3.2 | 3.72 | 7.45 |
  | 100 | 8.66 | 10.0 | 11.77 | 23.55 |
  | 1000 | 25.84 | 31.6 | 37.23 | 74.47 |

  The corrected bound is nearly attained (88% at T = 10), and the luck lift stays ≈ 0.82 sd(G) at every T.
- **No separation from RAC.** sign(G) **is** RAC's 2-bin return label. Any episode-level K-valued label, RAC's included, satisfies the same capacity bound. The comparison "RAC encodes the noise directly" is therefore not supported by Prop 5. What separates the methods is **what** the label encodes (attribution), not **how much** (capacity). The soft-label lemma (F-S1) is the right tool: if c is a true teammate latent state, the luck bias is exactly 0, a much stronger and cleaner statement than a capacity bound.

### 2.7 Proposition 6 (adaptive memory vs fixed window)

- **Triviality.** "Filter risk ≤ any window estimator" is Bayes-risk optimality of the posterior under the true model: a window estimator is a measurable function of a subset of the same data. Under misspecification (a learned ρ_ψ that is wrong) there is no guarantee.
- **Wrong rates.** "Window variance ~1/(kD)" is a Gaussian-mean heuristic. For discrete modes, the window's misclassification decays like `exp(−k·C)` (Chernoff), so the optimal window is `k* ≈ log(1/ρ)/D` and its risk is `≈ ρ log(1/ρ)/D`. That is the same order as the Bayes filter. The filter's effective memory is the *detection delay* `≈ log(1/ρ)/D` (Shiryaev 1963; Lorden 1971), not `1/ρ`. Simulation (`bcoq_props.py`, D = 0.339):

  | ρ | filter error | best window k, error | ratio | log(1/ρ)/D | 1/ρ |
  |---|---|---|---|---|---|
  | 0.02 | 0.134 | k = 15, 0.154 | 1.15 | 11.5 | 50 |
  | 0.005 | 0.061 | k = 21, 0.074 | 1.22 | 15.6 | 200 |

- **Known.** Window-limited GLR/CUSUM with window ≳ log(1/α)/D is asymptotically optimal (Lai 1998). The real advantage over DAC is "no tuning, and h-dependent ρ", a constant-factor engineering gain, not a rate.

### 2.8 The κ gate, point (f)

`κ = Î(c;x)/log K` cannot guarantee "never worse than IQL":
1. **κ = 0 does not give IQL.** It gives QMDP with a clairvoyant target (F1).
2. **κ is high in the dangerous case.** In the fully stochastic climbing game, an HMM whose modes are reward-outcome classes has `I(c;x) = H(c)`, so κ = 1, and the credible max picks the lucky outcome per action. All partner actions credible: a → 12, b → 14, c → 12, so it picks b. With the partner on b, credible classes {14, 0}: a → 5, b → 14, c → 12, so b is self-consistent. Result: (b,b), mean 7, against an optimum of 11, as in the simulated "luck" row.
3. **The likelihood does not break the tie, and the prior pushes the wrong way.** With ρ allowed to reach 1, "c ignores r-noise" and "c = per-step outcome class" can have equal likelihood: a mixture with ρ = 1 reproduces the marginal. The Dirichlet anti-collapse prior on mode usage breaks the tie **toward** using modes.
4. **Scale mismatch.** κ is one global scalar from held-out data. It is non-stationary (it depends on current policies) and it is shaped by the agent's own optimistic behaviour, a feedback loop. It does not say whether evidence is informative *at the current history*, which is what Prop 3 needs.
5. **Mixing can go below both components.** Because `Q_opt` can sit below `E_b Q` (F7), a κ-mixture is not an interpolation between IQL and "optimism".

A "never worse than IQL" guarantee needs a **return-based** safe-improvement test (SPIBB- or HCOPE-style, from the agent's own episode returns), not a statistic of the HMM. Alternatively, drop the claim.

### 2.9 The toy, point (g)

**Verified exactly** (`toy_bco.py`):

| rule | coop | other | avg |
|---|---|---|---|
| belief mean | 84.9 | 48.0 | 66.4 |
| max (DAC/RAC) | 89.5 | −279.5 | −95.0 |
| credible max | 89.3 | 11.4 | 50.3 |
| oracle | 89.5 | 50 | 69.7 |

The memoryless IQL row (50) is also right. These numbers match the table in the proposal.

Comments:
- **Acting rules only.** The toy uses known mode-conditional one-step values; no learning is involved.
- **Information is free in this toy.** The teammate's action is seen whatever the agent does, so the myopic belief mean *is* Bayes-optimal and any optimism is a pure cost. Credible max (50.3) ≈ memoryless (50).
- **Overshoot dominates.** The "other" cost of 36.6 is about 1.11 extra steps × 32.95. The Wald term is log 5 / 2.65 = 0.61 steps; the O(1) overshoot (c⁺ is always credible at t = 1) dominates.
- **Action-dependent information** (`toy_bco_infovariant.py`; the teammate's action is seen only when the agent plays a; c pays 5 and reveals nothing):

  | rule | coop | other | avg |
  |---|---|---|---|
  | myopic belief mean (QMDP) | 50.0 | 50.0 | 50.0 |
  | credible max | 87.7 | 13.4 | 50.5 |
  | **Bayes-optimal (belief-MDP DP)** | 86.2 | 15.2 | **50.7** |

  Credible max is a decent heuristic for information gathering. But the Bayes-optimal policy is what a *converged recurrent IQL* learns against a fixed teammate population (the RL² / BAMDP argument). **Therefore B1's "belief mean = IQL with memory" is true only when information is free, and BCO-Q can never beat a converged recurrent IQL for a fixed teammate distribution.** Any gain must come from co-learning dynamics, and for those the proposal has only the conjectural Prop 4.

---

## 3. Salvageable results and theorems that could be true and non-trivial

**S1 — soft-label (latent-hindsight) lemma.** Statement: if γ_t is the true posterior of a latent `c_t` given F_T and the target is F_T-measurable, the smoother-weighted regression minimiser equals `E[y | τ_t, a_t, c_t]`. Corollary: if `c_t` is conditionally independent of future exogenous noise given τ_t (true for a teammate's latent state), the per-mode values contain **no luck**. RAC's return-bin label violates this hypothesis. This gives a principled taxonomy: hindsight on latent states is fine, hindsight on outcomes is biased. It is short but genuinely clarifying, and it replaces Prop 5.

**S2 — policy-consistent BCO-Q.** Use the common greedy action `argmax Q_act(τ', ·)` in the bootstrap. Then κ = 0 is *exactly* IQL (the aggregate follows IQL's optimality operator, a contraction), and Prop 1 becomes a theorem. Open and worth proving: for κ > 0, the aggregate evolves by `T^{greedy(Q_act)}`. Show existence of a fixed point and characterise it as the value of the credible-max policy.

**S3 — possibility/impossibility pair (makes context *necessary*).**
- *Impossibility.* If an agent's local data is reward-only, i.e. φ carries no teammate-attributable signal, then for every local operator there exist twin games with identical local laws in which it either suffers RO (deterministic game with an exploring teammate) or chases luck (stochastic game). This is the debate's lemma, formalised.
- *Possibility.* In a repeated cooperative game with a unique optimal joint action, where each agent observes a teammate-attributable statistic `φ_t` that determines the teammate's action (or its effect) and is independent of env noise, consider tabular optimistic JAL: per-step mode = φ, max over modes with predictive probability ≥ δ·max, shared ε schedule starting at 1. Under standard step sizes and a slow-enough ε decay relative to coverage, it converges to the optimal joint action **for every reward-noise distribution**. Hysteretic and lenient Q fail on the fully stochastic climbing game (sim: 7.0).

The two halves together prove that a teammate-attributable context is *necessary and sufficient* for noise-robust escape from RO. That is exactly the user's goal: context provably necessary, not an add-on. The proof of the possibility half can follow distributed-Q (Lauer & Riedmiller) plus a two-timescale argument for the ε-gated credible set, using the credibility threshold `ε ≥ δ|A|/(1+δ(|A|−1))`.

**S4 — corrected Prop 3** (bounded optimistic occupation time). Assume ρ_filter = 0 or a floor condition, a correct model, conditional KL ≥ D *under executed actions*, and bounded LLR increments. Then `E[# optimistic steps] ≤ (log(1/δ) + log(b_0(c⁺)/b_0(c⁰)) + L)/D`. Add the ρ > 0 lower bound (linear occupation) as a counterpoint.

**What does not survive:** Prop 6 as a selling point (constant factor, known); Prop 2 as a proposition; Prop 5 as a capacity bound; the stickiness/SPRT story as the reason for escaping RO.

---

## 4. Recommended fixes

1. **Timing.** Act with the predictive `b̂_t = Σ T b_{t−1}`. Restate Props 1–3 with `b̂`.
2. **Bootstrap.** Switch to the policy-consistent target (S2). If the mode-consistent target is kept, rename the (1−κ) branch "QMDP", drop Prop 1, and drop the "falls back to IQL" claim.
3. **Emissions.** Remove `r_t` from `x_t`. Use only teammate-attributable features φ (teammate displacement, appearance, object changes not caused by i), with emissions conditioned on the own transition. Report a probe showing modes predict teammate features and **not** env-noise channels (e.g. the reward residual given own transition). Cap ρ, or fix it small, if Prop 3 is wanted. Condition T_ψ on `a_{t−1}`.
4. **Gate.** Replace MI-κ with (a) an attribution test, and (b) a return-based safe-improvement check on the agent's own episode returns, if "never worse than IQL" is to be claimed. Otherwise drop the claim.
5. **Prop 4.** Rewrite as the S3 pair. Drop "sticky coordinate mode created by ε". State the ε-as-leniency threshold.
6. **Baselines** that must appear, given the simulations:
   - optimistic JAL / distributed Q on the same φ with δ = 0 and no HMM;
   - QMDP (κ = 0);
   - hysteretic;
   - FMQ;
   - I2Q;
   - "Q(τ, φ̂, a) with max over predicted φ" without any belief network.

   If the HMM adds nothing over δ = 0 with observed φ (as in my simulations), the belief network is not the contribution.
7. **Prop 3.** Fix the sign. Add the floor/linear-regret statement for ρ > 0, the informative-action assumption, the model-correctness assumption, and performance-difference accounting.
8. **Prop 5.** Replace with S1. If kept, fix units, the constant and the sup-ρ requirement, note that the bound is identical for RAC, and note the √T return-level bias.
9. **Prop 6.** Demote to a remark citing quickest detection (Shiryaev; Lorden; Lai 1998). State a constant-factor gain over a tuned window.
10. **Toy.** Add the action-dependent-information variant with the Bayes-optimal row. Drop the memoryless-IQL row as a comparator: it is optimal for its information.

---

## 5. Reproduction

All scripts are numpy-only and finish in seconds to about one minute on CPU:

```
python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\toy_bco.py
python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\toy_bco_infovariant.py
python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\bcoq_props.py
python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\bcoq_colearn.py        (~1 min)
python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\bcoq_colearn_extra.py
python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\bcoq_colearn_extra2.py
```

Run the last two from the scratchpad folder: they import `bcoq_colearn`.
