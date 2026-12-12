# Review r1 (theory): TEB-Q v1, Teammate-Engagement Belief Q-learning

*Reviewer T (theory), round 1 of the propose–review–revise loop. Scope: §1–§4 of `teb_q_v1.md` (motivation M1–M4, setting and assumptions A1–A4, method as it bears on the theory, Bổ đề 1, Mệnh đề 2, Định lý 3, Định lý 4, Mệnh đề 5, Mệnh đề 6). I checked the fixes against `review_bcoq_theory.md`, `review_bcoq_method.md` and `review_bcoq_summary.md`. I verified DAC's equations against the paper text (`.../subagent-paper-review-150a92/research_notes/cac_debate_2026-12-13/dac.txt`, Eqs. 10, 11, 14, 16) and RAC's twin target against `baselines/QLearning/rac_rnn.py` (the `td()` helper near line 1511, which takes the argmax per context).*

*No RL training was run. All numbers come from CPU numpy scripts that each finish in seconds to about a minute:*
- `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r1_T_lemma1.py`
- `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r1_T_fixedpoint.py`
- `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r1_T_thm4.py`
- `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r1_T_twostep.py`
- `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r1_T_twostep_stoch.py`

*I took the fixed constraints as given: per-agent networks and local data only, standard shared ε-greedy, RAC not modified, no experiments in scope.*

---

## 1. Score

**3 / 10 (reject). Confidence 4 / 5.**

## 2. Verdict (one line)

v1 fixes most BCO-Q bugs, but its two central design moves undercut the headline result:
- The "QMDP fix" bootstraps on the executed policy. That removes exactly the optimism a multi-step task needs: on a two-step climbing task TEB-Q reaches the optimum in 0–14% of seeds, while the "biased" per-context-greedy bootstrap reaches it in 100%.
- The reward-free smoother makes Bổ đề 1 and Mệnh đề 2(b) false whenever the teammate is only partly visible, and that is the very regime used to justify the Bayes net.

---

## 3. Findings

Severity: fatal / major / minor. Confidence: high / medium / low.

### F1. The policy-consistent bootstrap kills multi-step optimism, so the method fails at temporal RO. Fatal for M1 on Markov games (MPP, LBF, Pursuit) — high confidence

**The problem.**
- With `y_t(z) = r + γ Σ_{z'} T(z'|z,·) Q(τ', z', a*)` and a single common action a*, the head `Q(τ, z, a)` evaluates the *current* joint behaviour from t+1 onward. That behaviour includes the teammate's ε-exploration at every later step.
- The max over z in `Q_act` is therefore **one-step** optimism. It discounts the teammate's sub-optimal action at the current step only. The continuation value still averages over the teammate's future exploration, which is exactly the source of RO in multi-step tasks: approach, then catch or load.
- Định lý 4 is proved only for a stateless game, where the continuation is a constant offset and this problem cannot appear. §5.4 calls the Markov-game case a "conjecture". The conjecture is false for this operator.

**Counterexample** (`r1_T_twostep.py`, `r1_T_twostep_stoch.py`; 200 seeds, tabular, z = partner action revealed after every step).
- Step 1: each agent chooses go or safe. If both go, they enter C (climbing, payoff k at (a,b) and (b,a)). If both play safe they enter S, which pays 5. Mixed choices enter F, which pays 0.
- Optimum: (go, go) then (a, a) = 11.

| bootstrap at step 1 | δ | k = −30 | k = −100 | fully stochastic climbing in C |
|---|---|---|---|---|
| IQL | – | 5.00 (0%) | 5.00 (0%) | 5.01 (0%) |
| hysteretic | – | – | – | 6.92 (0%) |
| **TEB-Q (policy-consistent, as in §3.2)** | 0 | 7.66 (61%) | 4.31 (1%) | 6.96 (53%) |
| **TEB-Q (policy-consistent, as in §3.2)** | 0.2 | **5.84 (14%)** | **5.00 (0%)** | **5.72 (12%)** |
| per-z greedy, DAC Eq. 10 style: `r + max_a Q(s', z', a)` | 0.2 | 11.00 (100%) | 11.00 (100%) | 11.00 (100%) |
| joint max: `r + max_{z',a} Q(s', z', a)` | 0.2 | 11.00 (100%) | 11.00 (100%) | 11.00 (100%) |

Numbers are greedy return, with the fraction of seeds reaching the optimum in parentheses.

**Why this is fatal.** The "QMDP bias" that M3(ii) and Mệnh đề 2(c) remove *is* the per-z-greedy optimism over the teammate's future states, and that optimism is what escapes temporal RO. It is also **luck-free** whenever z is a non-anticipative teammate variable: in the last column the per-z greedy variant gets 11.0 while hysteretic gets 6.92. For RO purposes, then, the "bias" is a feature. RAC's real problem is that its label is an outcome (M3(i)), not that it bootstraps greedily per context.

**Fix.** Put evidence-bounded optimism into the **target**, not only into the acting rule. For example:

`y_t(z) = r_t + γ max_{z' ∈ C_δ(p(·|z, h_{t+1}))} max_{a'} Q(τ_{t+1}, z', a')`

or the per-z' greedy average. The credible set depends on (z, h'), not on Q, so this is a max over a Q-independent set: a monotone γ-contraction with a unique fixed point.
- At δ = 0 its fixed point is the luck-free distributed-Q value over teammate states.
- As δ → 1 it bootstraps on the most likely next teammate state only. It does not reach IQL. IQL is recovered only by the separate β = 0 branch (the mean target with a common action).

This also gives δ and the belief a role that the matrix game cannot show. In the *target* they stop the value function from assuming the teammate can be engaged in states where the evidence says it cannot, which is M2 for values. Then prove Định lý 4 for finite-horizon tabular Markov games with the optimistic target, and keep the policy-consistent version as the β = 0 / IQL limit. Drop or reframe M3(ii): per-context greedy is teammate-clairvoyant optimism, and it is harmful only when the context is an outcome.

### F2. Bổ đề 1 and Mệnh đề 2(b) do not apply to the method's own smoother and filter: rewards carry information about z. Major (fatal for the partial-visibility regime that Mệnh đề 6 uses to justify the DBN) — high confidence

**What the lemma needs.**
- The lemma is correct as stated: γ_t = P(z_t | F), with F the σ-algebra of *all* local data, and Y F-measurable.
- The method's smoother is `p(z_t | e_{1:T}, …)`, with "Không dùng reward". Call its σ-algebra G ⊊ F.
- The tower step `E[γ f(Y) | τ, a] = E[1{z} f(Y) | τ, a]` needs Y to be G-measurable, and Y contains r_t. The step `E[γ_t(z) | τ_t, a_t] = P(z | τ_t, a_t)` needs σ(τ_t) ⊂ G, and τ_t contains past rewards.
- In cooperative games the reward is a function of z. In climbing, r = R(a, z) + ω. So both steps fail unless the evidence reveals z whenever the reward would.

**Learned heads are attenuated** (`r1_T_lemma1.py` (a)). With i.i.d. z, visibility q and smoother = prior when e = ∅, the learned head is `q·R(a,z) + (1−q)·E_p R(a,·)` (Monte Carlo agrees within 0.2). The phase-1 argmax in climbing picks c instead of a once q < 8/14 = 0.571.

**Co-learning** (`r1_T_thm4.py`, 200 seeds, δ = 0.2, greedy reward, optimum 11):

| q (visibility) | 0.8 | 0.5 | 0.3 |
|---|---|---|---|
| soft labels (method as written), climbing | 10.84 | **6.37** | **5.16** |
| soft labels, fully stochastic climbing | 10.05 | **6.20** | **5.70** |
| drop unrevealed steps | 11.00 | 11.00 | 11.00 |

**Mệnh đề 2(b) fails too.** The evidence-only filter b⁻ is not p(z | h). With sticky z and r = z + noise (`r1_T_lemma1.py` (d)), `|b_evidence − b_full|` has mean 0.07 (90th percentile 0.15) at q = 0.5 and mean 0.19 (90th percentile 0.53) at q = 0.2. That is exactly the error of Σ b⁻ Q against IQL. So "β = 0 ≡ IQL" holds only when e determines z (full visibility), and then no Bayes net is needed.

**Fix.** Choose one:
- (a) Add an **evidence-sufficiency** assumption, `r_t ⟂ z_t | e_t, o_t, a_t` (and the same for the filter), and restrict every exactness claim to it.
- (b) Model the reward in the smoother and filter. Then exactness needs a correct reward model, and under misspecification luck returns (F4).

Also state the **misspecified-smoother version** of Bổ đề 1. It is a one-line identity:

`Q̂(z) − Q(z) = E[(γ̂_t(z) − γ_t(z)) (Y − Q(z))] / E[γ̂_t(z)]`, so `|Q̂ − Q| ≤ ‖Y − Q‖_∞ · E|γ̂ − γ| / E[γ̂]`.

The error is amplified by 1/P̂(z), i.e. for rare engagement states, which are the ones the optimism selects. In `r1_T_lemma1.py` (b2), a smoother with a 5% false-positive rate gives Q̂(1) = 2.90, 2.28 and 1.11 (truth 3.0) at P(z=1) = 0.5, 0.1 and 0.02. If visibility is independent of z given (o, a), i.e. missing at random, simply **training heads only on steps where z is revealed** is exact and beats the soft labels (table above). This also undercuts Mệnh đề 6.

### F3. Mệnh đề 2(a): "γ-contraction with fixed point E^π[G | τ, z, a]" is true only for a fixed π and a Markov (h, z). Major — high confidence

1. **π depends on Q.** a* = argmax Q_act(Q). The map Q ↦ T^{π(Q)} Q is discontinuous at ties and is not a sup-norm contraction on the heads. Two Q's that differ by η can pick different a*, and the head values then differ by up to span_z.

   Fixed points need not exist (`r1_T_fixedpoint.py`). Setup: random 3-state, 3-action, 3-z games with observed state, z ~ p(·|s), and exact Q^π for all 27 deterministic policies. Count the instances where no policy is self-consistent:

   | setting | no fixed point | >1 fixed point |
   |---|---|---|
   | β = 0 | 0 / 400 | 0 / 400 |
   | β = 1, δ = 0 | **74 / 400** | 64 / 400 |
   | β = 1, δ = 0.3 | 37 / 400 | 36 / 400 |
   | β = 0.5, δ = 0 | 31 / 400 | 28 / 400 |

   For β > 0, TD can chatter with no limit. The fix target in F1 removes this, because the max is over a Q-independent set.

2. **Even for a fixed π, the fixed point equals E^π[G_t | τ_t, z_t, a_t] only if** `G_{t+1} ⟂ z_t | h_{t+1}, z_{t+1}`. That holds when (h, z) is Markov, or when z_t is revealed by h_{t+1}. Otherwise the z-information propagates only one step. Counterexample (`r1_T_lemma1.py` (c), hidden persistent teammate type): E[G | z_1 = 1] = 0.820, but the operator's fixed point is 0.705.

   On the positive side, the **aggregate** identity Σ_z p(z|h) Q*(h,z,a) = Q^π(h,a) *does* hold without Markovness, provided the filter and kernel are the true conditionals. Proof: Σ_z p(z|h, h') p(z'|h', z) = p(z'|h'). That part of (b) is sound.

3. **The kernel claim** `p(z_{t+1} | h_{t+1}, z_t) = T(z_{t+1} | z_t, u_{t+1}, o_{t+1})` holds under (A2)+(A4), but (A2) must then cover rewards ("past" includes r_t). Also, (A2) is written without o_t while T_ψ uses o_t.

**Fix.** State (a) for a fixed π. Add the Markov / revelation condition. Either use the Q-independent optimistic target (F1) or prove convergence of the β > 0 iteration under a margin condition.

### F4. (A1) is incoherent as written, unnecessary for Hệ quả 1a, and the condition that is actually needed is violated by the proposed evidence. Major — high confidence

**(A1) as written does not work.**
- *For e it is vacuous.* e_t = ψ(o_t, a_t, o_{t+1}) is a function of the agent's own observations. Conditioning on "state and action variables of i" makes it deterministic.
- *For z it is false in any Markov game with reactive teammates.* Teammates condition on the shared reward r_t, which contains ω_t, so z_{t+1} depends on ω_t. Slips also change s_{t+1}. This holds even with pure reward noise when teammates are recurrent, the user's own finding that the r_{t−1} input matters.

**What Hệ quả 1a actually needs.** Only **non-anticipation**: z_t is determined before ω_t, so (z_t, τ_t, a_t) ⟂ ω_{≥t}. That always holds for z_t = g(s_t, a^{−i}_t). The "no luck" corollary is therefore correct, under a weaker and true condition. Credit for that.

**Where luck really enters: the smoother's attribution.** The needed assumption is about emission noise, `e_t ⟂ ω_t | z_t, o_t, a_t`, or an emission model that represents ω correctly. The examples of ψ in §2 ("mục tiêu bị bắt hay load mà i không làm một mình") are **coordination outcomes**, and capture-slip noise acts on exactly those. Combined with (A3)'s deterministic emission when the teammate is visible, a slip is read as "teammate not engaged". `r1_T_lemma1.py` (b): with slip 0.3 and P = 1, the learned Q(z = 1) is +1.00 against a true +0.40, a luck bias of +0.60. With slip 0.5 and P = 0.5 the bias is +0.75. This is outcome hindsight again (M3(i)).

**Fix.**
- Replace (A1) with (i) non-anticipation and (ii) emission-noise independence.
- Restrict ψ to *pre-outcome* teammate features: position, heading, the teammate's own action where visible. Alternatively, model the outcome emission stochastically, with the slip rate inside p(e | z).
- Note that in Pursuit/MPP "catch" looks like "stay", so pre-outcome evidence of engagement may not exist. Limitation §5.3 should say so explicitly.

### F5. Định lý 3 (twin games) is ill-posed as stated. Major (it carries the "context is necessary" claim) — high confidence

1. **No well-defined target in G_A.** With a teammate exploring at a *fixed* frequency, the return-maximising action in G_A is the best response to that teammate. Against a uniform teammate in climbing, E R(a, ·) = −6.33, E R(b, ·) = −5.67 and E R(c, ·) = +1.67, so the best response is c. "Escaping RO in G_A" (playing a) is a statement about the *co-learning outcome*, not about G_A with a fixed teammate. So "optimism is required in G_A" has no meaning in the theorem as written.
2. **No twin in the co-learning version.** In co-learning, the teammate's frequencies change with i's own past behaviour. G_B (a static coin) does not have the same local law. Making G_B's coin history-dependent restores the twin, but then "correct in G_B" is no longer well defined.
3. **The shared schedule breaks the twin.** The schedule ε_k is common knowledge, and §2 fixes it as shared. Teammate-induced noise scales with ε_k; a coin does not. A learner that conditions on ε_k (the ε-fingerprint baseline in `00_context.md`) separates the twins unless G_B also knows ε_k.

**Fix.** State the theorem at the level of an **operator on the current local law** P(o, a, r), as in the debate lemma:

> For any map F from local laws to actions, there exist twins with the same law in which F's output differs from the designated target: a*_i = argmax_a max_{a_j} R in G_A, and argmax_a E[r | a] in G_B.

Then list what is excluded: drift-exploiting learners, learners that condition on ε_k, and multi-window statistics. The result is short and close to folklore (identifiability); present it as a lemma.

### F6. Định lý 4 is essentially correct, but it is trivial (optimistic JAL), the belief and δ play no role, and the proof has gaps. Major as a contribution, minor as errors — high confidence

**What is correct.** With z observed and an i.i.d. stateless game:
- Q(a, z) → R(a, z) by the strong law of large numbers. Bổ đề 1 is not needed, because γ is one-hot.
- With a unique optimum, argmax_a max_z R(a, z) = a*_i, and both agents read the *same* common-payoff table.
- Phase 2 then plays the best response to a*_j, which is a*_i, so it is consistent.

This is Lauer–Riedmiller distributed Q / Claus–Boutilier JAL with observed actions, and it should be cited and positioned that way. The noise robustness follows immediately from the table entries being means.

**Gaps.**
1. *"Q converges during phase 1" is ill-posed* for a finite phase with Robbins–Monro step sizes. What is needed is a finite-sample, high-probability statement that |Q − R| < Δ/2 on the relevant entries when ε crosses ε_δ, where Δ is the gap to the second-best joint payoff. This requires **finite variance** of ω, possibly action-dependent with zero conditional mean, not "every distribution". The conclusion then holds with probability ≥ 1 − η, unless ε_∞ ≥ ε_δ.
2. *The estimator of b⁻ is unspecified.* In a stateless game the DBN reduces to an estimate of the teammate's action frequency. Phase 2 needs the estimator's lag to be shorter than the time both greedy actions have been settled before ε crosses ε_δ. In simulation, EMA and cumulative counts both give 11.0 (`r1_T_thm4.py`), but the proof must state the lag assumption.
3. *δ > 0 is not needed.* δ = 0 never enters phase 2 and also converges, matching the BCO-Q review. With fast ε decay (`frac` = 0.05), δ = 0 does best: 10.92 against 10.28 (δ = 0.2) and 9.79 (δ = 0.5) on fully stochastic climbing. State δ ∈ [0, 1) and say honestly that the credible set is inert in this theorem.
4. *Multiple optima.* The proof uses uniqueness. In simulation the penalty game (k = −15 and k = −100) still coordinates in 100% of seeds, because both agents update the same joint entries from the same samples, so their tie-breaks are correlated. Either prove that correlation argument, or keep uniqueness and note that independent tie-breaking under exact ties is unresolved.
5. *Scope.* It does not extend to two steps with the stated bootstrap (F1).

### F7. Mệnh đề 5 is trivial and partly wrong. Minor-to-moderate — high confidence

- **The algebra is right.** If b(z ≥ 1) < δ b(0), then C_δ = {0}.
- **"TEB-Q costs 0" is false.** Measured against the belief-optimal action, TEB-Q ignores the truncated mass b(z ≥ 1) < δ b(0). Its regret per step is up to `b(z≥1) · (gain if engaged) < δ/(1+δ) · gap`. This is the truncation pessimism of BCO-Q F7, now on the downside.
- **The comparison is a straw man.** It compares against "max-all over the *same* z", not against DAC. DAC's Eq. 14 also samples a uniform random context with probability ε when acting.
- **It covers only states with exclusionary evidence.** When the teammate is out of view (e = ∅), b⁻ relaxes toward the stationary distribution of T, the engaged state can stay credible, and the cost grows linearly again. This is the ρ-floor of BCO-Q Prop 3. That is the typical LBF sight-2 and Pursuit case (M2).

**Fix.** Demote it to a remark with two-sided regret, and add the e = ∅ analysis.

### F8. Mệnh đề 6 is a motivation, not a proposition. Minor-to-moderate — high confidence

- **A discriminative alternative exists.** "A discriminative classifier cannot produce γ_t" is true only for a filter p(z | h_t). A discriminative *smoother* (a bidirectional model on revealed steps with inverse-propensity weights) handles visibility that is missing at random.
- **The generative model has its own requirements.** It handles missing-not-at-random visibility only if p(∅ | z) and T are identifiable and correctly specified. "Calibrated b⁻" is a consequence of correct specification, not of the architecture.
- **It is the regime where F2 bites.** The method's soft labels are biased exactly there, and "drop unrevealed steps" beats them in co-learning (11.0 against 6.37 at q = 0.5).

**Fix.** State it as a remark with explicit identifiability conditions. Compare it with drop and inverse-propensity-weighting baselines.

### F9. The DBN is not a coherent likelihood model as specified. Moderate — high confidence

- **o_{t+1} is used twice.** e_t = ψ(o_t, a_t, o_{t+1}) is "emitted", while o_{t+1} is a *covariate* of T at t+1. Conditioning on the o-sequence makes e deterministic, so the "exact log-likelihood of e" is a pseudo-likelihood. The forward recursion is then not exact Bayes, and Mệnh đề 2(a) inherits this.
- **u_t is used twice.** u_t includes "teammate enters or leaves view", which is teammate evidence, while (A3) lets p(∅ | z) also carry it. That double counts.
- **The transition ignores i's last action.** T_ψ is not conditioned on a_{t−1} (BCO-Q review F11), so reactive teammates are misspecified.

**Fix.**
- Split o = (o^self, o^mate).
- Define the emission as p(o^mate_{t+1} features | z_t, o^self, a_t), and condition T only on o^self, a_{t−1} and the non-teammate flags.
- State the explicit assumption z_t ⟂ a_t | h_t (simultaneous moves), which Mệnh đề 2(b) uses implicitly.

### F10. Prior-work framing in M3(ii) is partly inaccurate. Minor — high confidence

- **DAC.** The per-context-greedy bootstrap (Eq. 10, `max_{a'} Q(s', a', c_{t+1})`) is *consistent with DAC's stated goal* of approximating the optimistic joint value Q* (Eq. 16, App. A). Calling it an unintended "bias" misreads DAC. DAC's real weakness, in TEB-Q's own terms, is that c_t is inferred from transitions up to and including step t's outcome (the text says the context is "available only when the current transition is finished"). That makes it an outcome-contaminated label.
- **RAC.** For RAC (verified in `rac_rnn.py`: the twin takes the argmax per its own context) the claim holds, but the per-context greedy is part of the same information relaxation as the outcome label, not an independent second bias.
- **β = 1, δ = 0** is not "DAC's QMDP fix". It is max-all acting with an on-policy target.

### F11. Smaller points. Minor — high confidence

- **β ∈ (0, 1) has no result.** None of the six results covers it, which is acknowledged.
- **span_z should be per action:** span_z Q(τ, ·, a).
- **The step-wise operator is learnt with replay over changing teammates.** All statements are for stationary teammates. Phase-based co-learning (Định lý 4) is the only non-stationary result.
- **Hệ quả 1a should say "integrates over ω_{≥t}".** Conditioning on z_t does tilt the posterior over past ω through the state. That is legitimate state information, but the wording "lấy trung bình theo ω" should be made precise.

---

## 4. Earlier BCO-Q issues: fixed or not

| BCO-Q issue (`review_bcoq_*`) | Status in TEB-Q v1 |
|---|---|
| Prop 1 false: the belief-mean branch is QMDP | **Fixed** for β = 0 (common-action bootstrap). The fix creates F1, temporal optimism lost, and holds only under evidence sufficiency (F2). |
| Timing: b_t used o_{t+1}, r_t | **Fixed** (predictive b⁻). |
| κ gate opens on luck; r_t in the emission | **Fixed in form** (κ and r removed). **Not fixed in substance:** outcome-based evidence plus deterministic emission brings luck back (F4). |
| "Coop" mode does not exist under ε; credible set excludes rare modes | **Fixed conceptually.** z is a defined per-step state variable, so stickiness is no longer needed. The rare-mode exclusion still applies to engagement states when acting at δ > 0, but in the matrix game it is harmless (phase 1). |
| Collapse risk (h-conditioned emission) | **Fixed** (h-free emission, anchored semantics), provided g_i is fixed. Anchoring relies on (A3)'s deterministic emission, which conflicts with outcome noise (F4). |
| Prop 3: sign error; linear occupation for ρ > 0 | Dropped. The ρ-floor problem reappears for out-of-view states in Mệnh đề 5 (F7). |
| Prop 2 trivial and one-sided | **Not fixed.** Mệnh đề 5 is the same kind of statement, and "costs 0" ignores truncation. |
| Prop 5 capacity bound | **Fixed:** replaced by Bổ đề 1, as recommended (S1). Its preconditions are not met by the method (F2). |
| Prop 6 window vs filter | Replaced by a new Mệnh đề 6, which is still a remark (F8). |
| Prop 4 conjectural; ε is the leniency schedule | **Partly fixed.** Rewritten as the S3 pair, and ε-as-leniency is honestly acknowledged. Định lý 3 is ill-posed (F5); Định lý 4 is one-step and trivial (F6, F1). |
| T_ψ should condition on a_{t−1} | **Not fixed** (F9). |
| State z_t ⟂ a_t \| τ_t explicitly | **Not fixed** (implicit in Mệnh đề 2(b)). |
| Recurrent IQL is Bayes-optimal for a fixed teammate (BCO-Q F10) | Acknowledged indirectly (§5.5: no "not worse than IQL" promise). Fine. |
| Hidden teammate actions ⇒ twin games apply | **Acknowledged** (§5.3). Good. |

---

## 5. To reach score ≥ 6, the next version must:

1. **Restore multi-step optimism in the target (F1).** Use an evidence-bounded optimistic bootstrap over a Q-independent credible set of next teammate states, for example `y = r + γ max_{z' ∈ C_δ(p(·|z,h'))} max_{a'} Q(h', z', a')`.
   - Prove it is a γ-contraction and characterise its fixed point between IQL (β = 0) and luck-free distributed Q (δ = 0).
   - Reframe or drop M3(ii) and Mệnh đề 2(c).
   - Include the two-step counterexample for the policy-consistent target.
2. **Prove a Markov-game version of Định lý 4.** At minimum a finite-horizon tabular game with deterministic transitions and observed z, using that target. Make the phase-1 statement finite-sample and high-probability (finite-variance ω). Specify the b⁻ estimator and its lag assumption. Either show δ > 0 matters, which it should in the target when engagement is evidence-limited, or state δ ∈ [0, 1).
3. **Make Bổ đề 1 and Mệnh đề 2(b) apply to the method (F2).**
   - Either add evidence sufficiency (r ⟂ z | e, own variables) and restrict claims to it, or model the reward in the smoother.
   - Add the misspecified-smoother bound `|Q̂ − Q| ≤ ‖Y − Q‖_∞ E|γ̂ − γ| / E[γ̂]`.
   - Replace soft labels on unrevealed steps with drop or IPW, or justify them.
4. **Fix the assumptions (F4).** Replace (A1) with non-anticipation of z_t plus emission-noise independence `e_t ⟂ ω_t | z_t, o_t, a_t`. Restrict ψ to pre-outcome teammate features, or model outcome noise in the emission.
5. **Fix the DBN factorisation (F9).** Use the o^self / o^mate split, with u not containing evidence, add a_{t−1} to T, and state z_t ⟂ a_t | h_t.
6. **Restate Mệnh đề 2(a) correctly (F3).** It is a contraction only for a fixed π; add the Markov or revelation condition for the head semantics; and either use the Q-independent target or handle non-existence of fixed points for β > 0.
7. **Restate Định lý 3 (F5)** as an operator-on-current-local-law impossibility with explicit targets, listing what it does not cover (drift, the known ε_k).
8. **Demote Mệnh đề 5 and 6 to remarks (F7, F8).** Use two-sided regret (TEB-Q's truncation cost < δ/(1+δ) · gap) and add the e = ∅ analysis. Position Định lý 4 explicitly as optimistic JAL (Claus–Boutilier, Lauer–Riedmiller) with a luck-free attribution argument.

If items 1–4 are done, the paper has a coherent and fairly clean theory:
- an IQL ↔ distributed-Q interpolation over a defined, non-anticipative teammate variable;
- luck-freeness from non-anticipation plus correct attribution;
- a multi-step possibility result;
- an operator-level impossibility result.

At that point I would move to 5–6, with novelty then resting on attribution and the evidence-bounded target.

---

## 6. Reproduction

All scripts are numpy-only.

```
python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r1_T_lemma1.py
python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r1_T_fixedpoint.py
python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r1_T_thm4.py
python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r1_T_twostep.py
python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r1_T_twostep_stoch.py
```

- `r1_T_lemma1.py`: (a) attenuation, (b) outcome-evidence luck, (b2) misspecified smoother, (c) non-Markov z, (d) evidence-only filter vs the full filter.
- `r1_T_fixedpoint.py`: fixed-point existence for β > 0. About 2 minutes.
- `r1_T_thm4.py`: stateless co-learning; δ, estimator, visibility, penalty game, fast ε.
- `r1_T_twostep.py`: temporal RO, deterministic climbing in C.
- `r1_T_twostep_stoch.py`: the same with fully stochastic climbing in C, plus hysteretic. Run it from the scratchpad folder, because it imports `r1_T_twostep`; it re-prints that script's table first.
