# Review r2 (theory): TEB-Q v2

*Reviewer T (theory), round 2. Scope: `teb_q_v2.md` §1–§4 and the response table in §7, checked against my round-1 findings (`review_r1_theory.md`) and the method findings it maps (`review_r1_method.md`). Same standards and constraints as round 1: per-agent networks and local data only, standard shared ε-greedy, RAC not modified, no experiments in scope. No RL training was run.*

*New numpy scripts in `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\`:*
- `r2_T_twostep_v2.py`: the v2 target V_β on the two-step game, for β ∈ {0, 0.5, 1}, plus the template variant. About 4 minutes.
- `r2_T_template.py`: approach-stage RO when z exists only at interaction steps. About 1 minute.
- `r2_T_checks.py`: tie-breaking, revelation selection bias, GLIE visitation. Under 1 second.

---

## 1. Score

**4 / 10 (borderline reject). Confidence 4 / 5.**

## 2. Verdict (one line)

The operator theory is now correct: Mệnh đề 2 a–d check out, β = 0 ≡ IQL holds, and the optimistic target reproduces 11/11 on the two-step game. However:
- Định lý 4 is exact only when z is the teammate's full action. That is Friend-Q, the feasibility set is then the whole action set, and the result is known.
- With the §2 template z (engagement at interaction steps only), optimism does not reach the teammate's approach decisions, and approach-stage RO is untouched: 0% optimal against 90% for Friend-style z.
- (B3) makes the dynamic Bayesian network (DBN) redundant, which contradicts Nhận xét 6.

---

## 3. What is now correct (credit)

- **Mệnh đề 2(a) is correct.** b⁻ and S are functions of h', not of Q. Both `Q ↦ max_a Σ_z b(z) Q(z,a)` and `Q ↦ max_a max_{z∈S} Q(z,a)` are non-expansive in sup-norm, and so is their convex combination. Hence 𝒯_β is a γ-contraction with a unique fixed point. My round-1 non-existence counterexamples (74/400 random games) no longer apply.
- **Mệnh đề 2(b) is correct under (B4).** Averaging 𝒯_0 Q with b⁻(·|h), and using z ⟂ a | h, gives `Σ_z b⁻ (𝒯_0 Q) = E[r + γ max_a Q̄(h', a) | h, a]`, where Q̄ = Σ_z b⁻ Q. That is IQL's optimality operator, so its fixed point is Q_IQL. Numerically, β = 0 gives 5.00–5.16 against IQL's 5.00–5.07 on all six two-step configurations below.
- **Mệnh đề 2(c) and (d) are correct** by monotonicity: V_1[Q] ≥ V_0[Q] whenever S ⊇ supp b⁻, and the max over a larger set is larger. They are short.
- **Định lý 3 is now well posed.** It works at the operator level, with explicit designated targets and stated exclusions. It is folklore-level, and the proposal says so.
- **Hệ quả 5 reproduces, provided z₁ is the partner's step-1 action** (`r2_T_twostep_v2.py`, 200 seeds; greedy return, with the fraction of seeds reaching the optimum in parentheses):

  | C game, payoff of the mixed state F | IQL | v2 β = 0 | v2 β = 0.5 | **v2 β = 1, S = F** |
  |---|---|---|---|---|
  | climbing k = −30, F = 0 | 5.00 (0%) | 5.00 (0%) | 10.87 (97%) | **11.00 (100%)** |
  | climbing k = −30, F = −10 | 5.00 | 5.05 | 10.48 (91%) | **11.00 (100%)** |
  | climbing k = −100, F = 0 | 5.00 | 5.00 | 8.27 (40%) | **11.00 (100%)** |
  | climbing k = −100, F = −10 | 5.00 | 5.02 | 8.10 (38%) | **11.00 (100%)** |
  | fully stochastic, F = 0 | 5.01 | 5.02 | 10.97 (99%) | **11.00 (100%)** |
  | fully stochastic, F = −10 | 5.07 | 5.16 | 10.88 (98%) | **11.00 (100%)** |

- **M2(c) is handled correctly.** Retracting "the QMDP bias is a bug" and replacing it with "per-context greedy is right exactly when the context is non-anticipative" is the right conceptual move.

---

## 4. Findings

### N1. The §2 template z does not cover the teammate's approach decisions, so optimism stops at the interaction step. Định lý 4 is exact only for z = full teammate action, which is Friend-Q with a trivial feasibility set. Major (fatal for applying Hệ quả 5 and Định lý 4(ii)–(iii) to MPP, Pursuit and LBF) — high confidence

**Hệ quả 5 contradicts the template.**
- The template defines z only through **interaction actions** (catch, LOAD): "z = 1 if the coordination requirement of i's interaction action … is met at step t".
- In the "approach then catch" game, the teammate's approach is not an interaction action. So at approach steps F = {0}, there is a single head, and the teammate's approach decision is averaged as part of the environment through (B1)'s "other components".
- Hệ quả 5 is therefore true only if z at the approach stage is the teammate's approach action. That is a different, Friend-Q-style z, not the template.

**Counterexample** (`r2_T_template.py`, 100 seeds).
- Step 1: {go, safe₁, …, safe_m}. If both go they enter C (climbing). If both play safe they get 5. Mixed choices get 0.
- At ε = 1 the partner goes with probability 1/(m+1). The template z₁ ≡ 0 prefers go only if that probability exceeds 5/16.

| m (number of safe actions) | IQL | **template z (§2), β = 1** | z₁ = partner's step-1 action (Friend-style), β = 1 |
|---|---|---|---|
| 1 | 5.00 (0%) | 11.00 (100%) | 11.00 (100%) |
| 3 | 5.00 (0%) | **5.00 (0%)** | 10.52 (90%) |
| 5 | 5.00 (0%) | **5.00 (0%)** | 7.10 (35%) |
| 3, fully stochastic C | 5.00 | **5.00 (0%)** | 10.42 (90%) |

In grid tasks, a randomly exploring teammate arrives at the *same* prey or food with small probability. That is the m ≥ 3 regime. The approach stage is where RO lives in MPP, Pursuit and LBF, and the template does nothing there.

**Định lý 4's scope is weaker than claimed.**
- *(B1) does not give a policy-independent kernel.* Its "other components whose distribution does not depend on (a_i, z) given s" still depend on the **teammate's policy**. An example is j's movement when it is not engaging. So the per-agent "MDP over (s, a_i, z)" has a kernel that drifts during co-learning. Off-policy convergence (Tsitsiklis 1994) then needs a stationary conditional mean, which fails.
- *(i) and (iii) fail even for n = 2.* "Q* of the team MDP projected through z" and "independent of the teammate's policy" both fail unless R and P depend on a_j **only** through z, i.e. z is lumpable for a_j.
- *The tight case is known.* The §4 scope note concedes that exactness needs "z a sufficient statistic of the teammate's action". In grid worlds that means z = a_j up to lumping. Then F(s) is the whole lumped action set at every state, so contribution (2), "the feasibility set instead of the full action space", is vacuous, and the theorem is Friend-Q (Littman 2001) with an observed state.

**Fix.** Choose one:
- (a) Redefine z as a **lumped teammate action relative to i's target**, for example {approach my target, engage my target, other}, so that R^loc and P(s' | s, a_i, ·) depend on a_j only through z. State (B1) as exact lumpability with no "other components" clause, for n = 2. Then Định lý 4 holds exactly, and F(s) becomes non-trivial (engage is feasible only when adjacent).
- (b) Keep the template and prove only what it gives: one-step optimism at interaction states, with the approach stage handled as in IQL. Drop Hệ quả 5's generality.

Option (a) is the one that makes the method solve the RO structure the paper motivates.

### N2. (B3) makes the DBN redundant and contradicts Nhận xét 6. Major — high confidence

- **What (B3) implies.** (B3) says "if z ≥ 1 is feasible, the relevant teammate is in view" (sight ≥ distance to target + 1). So F(s_t), and F(s_{t+1}) in the target, is computable **from the current observation alone**: the free teammates in view adjacent to i's target.
- **What Nhận xét 6 says.** The DBN's support "keeps z = 1 for k steps after the teammate leaves view". That is impossible under (B3): an out-of-view teammate cannot engage at the current step. Engagement at later steps enters through later V(h), whose S is again read from the observation.
- **The consequence.** Either (B3) holds, the theory goes through, and the DBN has no job (S_t = F(o_t)). Or (B3) fails, the DBN tracks support, but then z_t is unrevealed on exactly those steps and the "no soft labels" claim and Định lý 4 no longer apply.
- **Note.** Under N1(a), the approach-stage z (teammate heading toward my target) can be out of view more often. A DBN *could* then be needed, but (B3) would have to be weakened and the labelling problem from round 1 (F2) returns.

**Fix.** Pick one regime and make the theory and the DBN consistent with it. Do not claim both "the DBN tracks support out of view" and "(B3): every feasible engagement is in view".

### N3. "Necessary and sufficient" (§6.1) overclaims. Major — high confidence

- **What the two results actually show.**
  - Định lý 3: *reward-only* local data is insufficient.
  - Định lý 4: *exact, non-anticipative revelation* of z, (B3), is sufficient.
- **The gap.** Between the two lies all partial or noisy teammate evidence. Định lý 3 does not show that (B3) "cannot be dropped" (§2, §5.2). It shows only that *some* teammate-attributable information is needed.

**Fix.** Rephrase as "reward-only is insufficient; exact revelation is sufficient". For a real characterisation, prove a graded possibility result: evidence e with a known or learnable confusion p(e | z) that is independent of ω, e.g. deconvolved Friend-Q via an invertible confusion matrix, together with a matching impossibility result when p(e | z) is not injective.

### N4. Định lý 4 proof gaps: GLIE condition, tie-breaking, novelty. Moderate — high confidence

1. **The GLIE condition is wrong.** "Σ ε_k = ∞" is not enough. A specific (s, a_i, z) needs agent i *and* the teammates to explore at once, at rate ~ (ε/|A|)^n, and multi-step states reachable only by exploration need products along the path. With ε_k = 1/k and |A| = 5, Σ ε_k = 14.4 at 10⁶ steps, yet the expected number of joint-pair visits is 0.07 and converges (`r2_T_checks.py`). The condition should be Σ_k ε_k^{nL} = ∞ for the relevant path length L, or simply "every feasible (s, a_i, z) is visited infinitely often" as an explicit assumption.
2. **The tie-breaking convention in (ii) is wrong as stated.** "Every agent breaks ties by action order" fails with multiple optima that are not on the diagonal. In the anti-diagonal game R = [[0, 10], [10, 0]], both agents pick action 0 and get 0 against an optimum of 10 (`r2_T_checks.py`). The correct convention is the lexicographically first optimal *joint* action, which needs agent indices and the teammate's action labels, so it is impossible with anonymous z for n > 2. Keep the uniqueness condition, or state the joint convention explicitly.
3. **Novelty.** In the exact case (n = 2, z = a_j, observed s) this is Friend-Q convergence (Littman 2001). Noise invariance (iii) is immediate, because tabular Q-learning sees only conditional means. Cite it as a corollary of Littman (2001) plus Tsitsiklis (1994), not as a new theorem. The n > 2 part is correctly labelled as not a theorem.

### N5. The revelation mechanism needs an explicit missing-at-random condition. Moderate — high confidence

- **Under exact (B3) nothing is dropped:** every step is either revealed or certainly z = 0. So "train only on revealed steps" is vacuous there.
- **When (B3) is approximate, revelation is a function of o_{t+1}**, which is post-action and post-ω. If revelation correlates with the outcome, dropping unrevealed steps is a selection on luck. Example: a teammate stays in view after a successful capture but may wander out after a miss.

  In `r2_T_checks.py`, with slip 0.3 and P = 1, E[r | z = 1, revealed] is +0.647 when P(revealed | fail) = 0.5 and +0.842 when it is 0.2, against the true E[r | z = 1] = +0.400.
- **Labelling unrevealed steps as z = 0 is the other failure mode:** a misspecified label that pushes successes into the z = 0 head.

**Fix.** Add the assumption that revelation is independent of ω_t given (h_t, a_t, z_t), or that labels are exact. Say what happens on unrevealed steps, whether drop or z = 0, and give the bias in each case.

### N6. Smaller theory issues. Minor — high confidence

- **(B3)'s independence clause.** "e_t ⟂ ω_t | (s_t, a_t)" is false whenever transitions are noisy, because e_t reads positions at t+1 from o_{t+1}. What is needed is that z_t = φ(e_t) exactly; then (B2) gives ω-independence. State it that way.
- **Mệnh đề 2(d) and max-all.** For z ∉ supp P(z | h), Q(h, z, a) is defined through E[· | h, z, a] conditioned on a null event, so it is undefined in 𝒯. The max-all comparison is therefore about extrapolated or initial values, not about a fixed point. Rephrase it as "under any extension that assigns infeasible z at least the value of z = 0 …", or via the structural kernel from (B1).
- **Mệnh đề 1(b).** The inequality "max_c E[Y | τ, a, c] ≥ E[max …] − …" is garbled. State it as: for c = f(ω_t, …), E_c[max_a E[Y | τ, a, c]] − max_a E[Y | τ, a] = EVPI about ω ≥ 0, and max_c selects the luckiest c.
- **Mệnh đề 1(c) and the actual target.** 1(c) motivates *per-context greedy* (DAC style, E_{z'} max_a Q), but v2's target is the *joint max* max_{z'∈S} max_a Q, which is Friend-style. Both are luck-free under (B2), but they are different operators with different fixed points. Say which one the theory covers.
- **β = 0 ≡ IQL requires (B4)**, i.e. b⁻ equal to the true predictive. For recurrent teammates that is P(z_t | h_t) including the teammate's hidden internal state, which the DBN (positions plus π_ψ(a | x, o^self)) does not model. Give the error bound |Σ_z (b̂ − b) Q| ≤ TV(b̂, b) · span_z Q.
- **Heuristics outside the analysed operator.** Min-of-two-heads (online and target) and the n_min fallback are not part of the analysed operator. Both keep the set Q-independent for fixed counts, but the online head inside the target makes it non-stationary. Mark them as heuristics outside Mệnh đề 2.
- **"i's target" must be defined** as a function of s (e.g. nearest prey) or of a_i, otherwise z = g_i(s, a^{−i}) is not well defined.
- **β ∈ (0, 1).** A fixed point exists, but nothing characterises it. In the two-step game β = 0.5 gives 38–99% optimal (k-dependent). If β < 1 is used in practice, a result is needed.

---

## 5. Round-1 findings: fixed or not

| Round-1 finding | Status in v2 |
|---|---|
| F1: acting-only optimism plus policy-consistent bootstrap fails at multi-step RO | **Fixed for the interaction step** (optimistic target; 11/11 on the two-step game). **Not fixed for the approach stage under the §2 template** (N1). |
| F2: reward-free soft labels make Lemma 1 / Mệnh đề 2(b) false | **Fixed under exact (B3)** (no soft labels; misspecification bound noted). Under approximate (B3), a revelation selection issue remains (N5). |
| F3: no fixed point with a Q-dependent a*; Markov condition | **Fixed** (Q-independent b⁻ and S; contraction proof correct). The Markov-head-semantics point is moot under observed s; still relevant for POMDPs. |
| F4: (A1) incoherent; outcome evidence brings luck back | **Fixed** ((B2) non-anticipation; outcomes removed from ψ). Minor wording issue in (B3) (N6). |
| F5: Định lý 3 ill-posed | **Fixed** (operator-level, explicit targets and exclusions). The overclaim moved to §6.1 (N3). |
| F6: Định lý 4 trivial, one-step, assumptions missing | **Partly fixed.** Now multi-step with finite variance and δ removed. The GLIE condition and tie-break convention are wrong (N4). Exact only in the Friend-Q case (N1). |
| F7: Mệnh đề 5 trivial; "costs 0"; out-of-view | **Fixed** (now 2(d), monotonicity form). The infeasible-z definitional issue is new (N6). |
| F8: Mệnh đề 6 not a proposition | **Fixed in form** (Nhận xét 6). It contradicts (B3) (N2). |
| F9: DBN factorisation | **Fixed** (o^self / o^mate split, a_{t−1}, no evidence in u, z ⟂ a \| h stated). |
| F10: DAC framing | **Fixed.** |
| F11: small points | Mostly fixed; the β ∈ (0, 1) characterisation is still missing (N6). |

---

## 6. To reach ≥ 6, the next version must:

1. **Resolve N1.** Either redefine z as a lumped teammate action relative to i's target, covering approach as well as engagement, state (B1) as exact lumpability (no "other components"), and prove Định lý 4 for it with a non-trivial F; or restrict the claims to one-step optimism at interaction states and drop the generality of Hệ quả 5. Show the approach-stage example (`r2_T_template.py`) either way.
2. **Make (B3) and the DBN consistent (N2).** Either the DBN is dropped from the theory (S = F(o_t)), or (B3) is weakened and the labelling and theory are redone for out-of-view steps.
3. **Replace "necessary and sufficient" (N3)** with the accurate statement, or prove a graded noisy-evidence result.
4. **Fix the Định lý 4 details (N4).** Use the correct exploration and visitation condition, uniqueness or an explicit joint tie-break, and present the exact case as a corollary of Friend-Q.
5. **State the revelation and label assumption (N5)** and the bias when it fails.

## 7. To reach ≥ 7, additionally:

6. **Prove a graded possibility result** for noisy teammate evidence with a confusion matrix p(e | z) independent of ω (for example deconvolved Friend-Q), and the matching impossibility result for a non-injective p(e | z). Together these make the "context is necessary" pair a real characterisation.
7. **Prove a result for n > 2** with anonymous lumped z, at least for non-interacting targets, or for the POMDP case with S from a correct dynamics model, which is where a DBN would genuinely be needed.
8. **Characterise Q_β for β ∈ (0, 1)** (e.g. bounds between Q_IQL and Q_F), or drop β < 1 from the method.

---

## 8. Reproduction

```
python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r2_T_twostep_v2.py
python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r2_T_template.py
python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r2_T_checks.py
```

- `r2_T_twostep_v2.py`: β ∈ {0, 0.5, 1}, template variant, deterministic and stochastic C, mixed-state payoff 0 or −10. About 4 minutes.
- `r2_T_template.py`: approach-stage RO with m safe actions, template z vs Friend-style z. About 1 minute.
- `r2_T_checks.py`: anti-diagonal tie-break, revelation selection bias, GLIE joint-visit sums. Under 1 second.
