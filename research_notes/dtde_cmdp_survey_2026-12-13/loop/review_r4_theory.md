# Review r4 (theory, final round): v4, "Which variable should optimism maximise over?"

*Reviewer T (theory), round 4.*

- **Scope.** All of `teb_q_v4.md`. I checked it against my round-3 findings (`review_r3_theory.md`), and verified each round-3 fix that §9 claims.
- **Standards.** Same as before: per-agent networks, local data, shared ε-greedy, RAC not modified, no experiments in scope. No RL training was run.
- **New script.** `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r4_T_checks.py` (about 1 minute; on Windows run it with `PYTHONIOENCODING=utf-8`). It covers:
  - the Định lý 6(c) expectile construction, and hysteretic as an expectile;
  - the Định lý 4(iv) bound on 200 random MDPs;
  - the Mệnh đề 5 convention on the asymmetric-lumping anti-coordination game, with constant and Robbins–Monro step sizes.
- **Earlier scripts still relevant.** `r3_T_twostep.py` and `r3_T_twostep_bigl.py` (the separation-family instances).

---

## 1. Score

**6 / 10 (weak accept). Confidence 4 / 5.**

**Acceptability: yes, acceptable at ≥ 6 from the theory side, and I found no fatal issue.**
- The core results are correct: Mệnh đề 2(a)–(c), Định lý 4(i), (ii) and (iv), Mệnh đề 5 under its stated assumptions, and Định lý 6(a), (b) and (d).
- The remaining problems are one wrong proof step (6(c)), two scope or precision gaps (5 for n > 2, 7(a)), and some overclaiming in §0 and §6.

All of them can be fixed in a camera-ready revision without changing any conclusion.

## 2. Verdict (one line)

The paper is now a coherent analysis paper:
- **Taxonomy.** A three-way bias taxonomy (EVPI / support premium / expectile).
- **Positive result.** A correct positive result: an operator that is optimistic only over the teammates' non-anticipative positional effect converges to the team optimum, with a correct bias bound when teammate kinematics are noisy.
- **Separation.** A separation from outcome optimism that I verified numerically.

The Định lý 6(c) proof needs repair (K → ∞, not p → 0). Mệnh đề 5 holds only asymptotically, and in my tests it hurts at constant step size when η is below the estimation noise. Novelty over Friend-Q is modest and honestly stated.

---

## 3. Verification of the requested items

### 3.1 Mệnh đề 2(b): correct

Under (F1)–(F2) with x' = f(s, a_i, a^{−i}), Q*_team(s, a_i, a^{−i}) = G(s, a_i, f(·)), where G := E[R + γV*(s') | s, a_i, x'].

The joint actions map onto the jointly feasible pairs: V*(s') = max_{a'} max_{x''∈F(s',a')} G(s', a', x''). So G is a fixed point of 𝒯 on the feasible triples, and uniqueness gives Q^TF = G.

The collision dependence is handled correctly by using F(s, a_i) and maxing over jointly feasible pairs.

I re-checked MPP-D against `_move_all`. Predators are resolved before prey, and moves into the prey's current cell are always blocked. So predator positions no longer depend on the prey's random move, and (F2) and (D) hold.

### 3.2 Định lý 4(iv): correct, but name the continuation and add a policy-loss bound

- **The bound holds.** Write T_TF V(s) = max_{a_i} max_{x'∈F} E[R + γV | s, a_i, x'] and T* V(s) = max_a E_ν E[R + γV | s, a_i, f(s, a, ν)]. Then T_TF ≥ T* pointwise and both are monotone γ-contractions. So 0 ≤ V^TF − V* ≤ sup Δ_sup/(1 − γ), and the same holds for Q with an extra factor γ.
- **Numerical check** (`r4_T_checks.py` (2)): over 200 random MDPs with slipping teammate kinematics, V^TF ≥ V* always, and the largest ratio of (V^TF − V*) to the bound is 0.975.
- **Fix 1.** State that Δ_sup is evaluated with the *true* continuation, G* = R + γ P_y V*. Using V^TF instead also works, but say which one.
- **Fix 2.** (iv) bounds the **value bias**, not the loss of the executed policy, which can pick an action whose best-case x' is good but whose mean is poor. Add the standard performance-loss corollary, of order 2·sup Δ_sup/(1 − γ)², or state that it is open.

### 3.3 Mệnh đề 5 (configuration convention): correct asymptotically, with three caveats

**The proof is right for n = 2 under the stated assumptions.**
- If sup|Q_i − Q^TF| < η/2 with η < Δ/2, then O_η equals the optimal set *exactly*, in both directions.
- The lexicographic order depends only on s, so all agents pick the same configuration.
- (D) gives each agent an action that realises its component.

**Numerical check** (`r4_T_checks.py` (3); my round-3 anti-coordination game, where agent 0 has two actions with the same effect; reward noise σ = 5; 400 seeds). Fraction of seeds whose final greedy joint action miscoordinates:

| step size | argmax (no convention) | convention η = 0.5 | η = 2 | η = 4 (Δ/2 = 5) |
|---|---|---|---|---|
| Robbins–Monro 1/n (the proposition's assumption) | 0.130 | **0.000** | **0.000** | **0.000** |
| constant α = 0.1 (the deep-RL regime) | 0.052 | **0.485** | 0.142 | 0.018 |

So the convention fixes the round-3 counterexample as claimed. The caveats:

1. **Finite samples and constant step sizes (moderate).** With constant α the estimates never enter the η/2 band. Each agent's O_η then holds only its own noisy best configuration, and the two agents' noise is independent under asymmetric lumping. The lexicographic default then *decorrelates* choices that argmax kept correlated: 0.485 against 0.052 at η = 0.5.
   - The practical condition is: estimation noise ≪ η < Δ/2.
   - State it, and make "the convention vs argmax as a function of η" a required measurement (§7 already lists miscoordination at tied states).
2. **Labelled vs anonymous configurations for n > 2 (minor–moderate).** With anonymous occupancy x'', a pair (a, x'') determines the *occupancy*, but not which teammate goes to which cell. Several matchings can give the same occupancy, e.g. teammates at (1,0) and (0,1) going to {(0,0), (1,1)}.
   - Agent i only needs its own cell, but the lexicographic order over "agents labelled by current cell" is an order over *labelled* assignments.
   - Fix: define the convention over feasible labelled assignments whose occupancy is optimal, taking the lexicographic minimum over the labelled vector, all computed from s and the kinematics f.
3. **The kinematic model is assumed known (minor).** Computing F(s, a_i) and mapping (a, x'') to configurations needs a known deterministic kinematic model, including collision and processing-order rules. Make this an explicit assumption (domain knowledge, as for g_i in earlier versions).

### 3.4 Định lý 6: (a), (b) and (d) correct; (c) true but its proof is wrong; hysteretic is an expectile up to stochastic-approximation bias

- **(a) TFQ: correct.** The lottery is in y' and averaged to m; the optimism over x' gives qC. Instances: `r3_T_twostep*.py`, 11.96–12.00 out of 12.
- **(b) Type-(b2) operators: correct.** A max over s' or over outcome contexts values the lottery at its best outcome H, so H > C leads to the lottery. The I2Q-style arm took the lottery in 100% of seeds (1.00 against 12).
- **(c) Expectile: the statement is true, the proof is wrong.**
  - With m fixed and K fixed, letting p → 0 and H → ∞ gives e_τ → (τm + (2τ−1)K)/(1−τ). That is **bounded**: 60.0 for τ = 1/1.1, m = −1.2, K = 8 (`r4_T_checks.py` (1)(i)).
  - The divergence comes from **K → ∞** at fixed p and m, i.e. a growing mean-preserving spread: e_τ = 27.8, 334.7 and 3404.2 at K = 8, 80 and 800.
  - The conclusion "for every τ > ½ there exist (H, K, p) with e_τ(lottery) > C ≥ e_τ(coordination)" survives, using K large.
- **Is hysteretic with fixed β an expectile operator?** Yes, for a fixed target distribution. The stationary point of the asymmetric update solves α E(Y−Q)⁺ = βα E(Q−Y)⁺, which is the expectile at τ = 1/(1+β). A constant-step simulation gives 25.7 against an exact expectile of 27.8; the gap is stochastic-approximation bias.
- **Caveat 1: with bootstrapping it is a nested one-step expectile,** not the expectile of the return (Rowland et al. 2021). In the 𝒢 family the lottery is a one-step reward, so the proof is unaffected. Say this in (b3), since its "bias = e_τ(Y) − E[Y]" with Y = return is not what hysteretic computes over multiple steps.
- **Caveat 2: the numerical sentence in §4.6 must be precise.** With a *small* lottery (+30/−5) hysteretic did **not** fall: 11.86/12 (`r3_T_twostep.py`). It fails only with a large spread (+60/−8: 0.0–0.69). That agrees with (c) but contradicts the blanket "hysteretic falls into the lottery".
- **(d) IQL: correct as a co-learning statement.** It holds with high probability under schedules starting at ε = 1, via the self-reinforcing retreat basin. It is not a fixed-point statement for every schedule; word it that way.
- **Scope of "every outcome-optimistic operator" (§0, §6).** Định lý 6 covers the three listed classes. The clean general statement is: any translation-equivariant functional of the outcome law that is unbounded under mean-preserving spreads fails on 𝒢. Upper CVaR also qualifies, since its value is (m + (1−α)K)/α → ∞. Either state that, or say "the listed classes". Định lý 3 is the distribution-free version.

### 3.5 Mệnh đề 7(a): right for stochastic environments, wrong for deterministic ones

- **Deterministic environments.** Each P(·|s, a_i, a^{−i}) is a point mass. The support of the mixture then identifies the components, and that is exactly I2Q's max over next states. The claim "the identifiable set is the mixture alone, so BQL degenerates to IQL" holds only when the components are not identifiable from the mixture: stochastic transitions, finite mixtures of categoricals.
- **Description of practical BQL.** Check it against the paper before claiming it "violates standard ε-greedy". As I recall (confidence medium), simplified BQL uses buffers from different training periods, i.e. drift across epochs, rather than enforced deterministic epochs.
- **Fix.** "In stochastic environments, generically, …; in deterministic environments the support identifies the components (I2Q), but outcome noise then makes that max a (b2) operator."

### 3.6 Other results

- **Mệnh đề 8: correct in form.** It is the simulation lemma. Two points to add:
  - The TV term carries a factor of span(V), which is up to 2R_max/(1 − γ).
  - The projected fixed point depends on the distribution of out-of-ring teammates, i.e. on π_{−i}. So the stationarity of Định lý 4(i) is lost under projection; ε_R and ε_P bound the effect.
- **Mệnh đề 9: trivially correct.** It is stated honestly as a design quantity.
- **Định lý 10: correct now.**
  - (a) is restricted to a privileged critic, with the policy open.
  - (b) is a remark with the right rank condition.
  - (c) is whole-stream non-identifiability.
  - (d) is the misspecification bound.
  - The status line is accurate.
- **Định lý 3 and Mệnh đề 1(a), (b1), (b2): correct.**

---

## 4. Findings (remaining)

| # | Finding | Severity | Confidence | Fix |
|---|---|---|---|---|
| R1 | Định lý 6(c) proof: p → 0 with K fixed gives a *bounded* expectile; divergence needs K → ∞ (a mean-preserving spread) | Moderate (the statement survives) | High | Use K → ∞ at fixed (p, m), or a general MPS sequence; add the upper-CVaR / MPS-unbounded generalisation |
| R2 | Mệnh đề 5 holds only asymptotically (Robbins–Monro). At constant step size it can be much worse than argmax when η < estimation noise (0.485 vs 0.052) | Moderate | High | State "noise ≪ η < Δ/2"; report the convention vs argmax as a function of η; consider annealing η or a hysteresis band |
| R3 | Mệnh đề 5 for n > 2: the labelled configuration is not determined by an anonymous occupancy; the kinematics f is assumed known | Minor–moderate | High | Define the convention over feasible labelled assignments; add a known-kinematics assumption |
| R4 | Mệnh đề 7(a) false in deterministic environments (the support identifies the components); description of practical BQL unverified | Minor–moderate | High (math) / medium (BQL description) | Restrict to stochastic environments; check the BQL paper's procedure |
| R5 | Định lý 4(iv): unspecified continuation in Δ_sup; value bias vs policy loss | Minor | High | Specify G*; add the performance-loss corollary or mark it open |
| R6 | Overclaims: §0/§6 "every outcome-optimistic operator"; §4.6 says hysteretic falls into the lottery (it does not for small spread: 11.86/12); (b3) uses the return expectile, while hysteretic is a nested one-step expectile | Minor | High | Narrow the wording; report the spread dependence; cite Rowland et al. 2021 |
| R7 | Mệnh đề 8: factor span(V) and the loss of stationarity under projection | Minor | High | Add both remarks |

---

## 5. Round-3 findings: fixed or not

| Round-3 finding | Status in v4 |
|---|---|
| N1: collisions (F must depend on a_i); (F2) fails in MPP at the capture step | **Fixed.** (F1) with a_i, F(s, a_i), jointly feasible pairs in the target and the acting rule; 2(b) re-proved (verified); the MPP-D variant restores (F2) (verified against `_move_all`); standard MPP is covered by 4(iv). |
| N2: EVPI bound wrong; Mệnh đề 1(b) conflated operators | **Fixed.** Support-premium bound (verified numerically, ratio ≤ 0.975); Mệnh đề 1 split into (b1) EVPI, (b2) support premium, (b3) expectile, with correct classification. Small precision items remain (R5, R6). |
| N3: L–R selection does not transfer; multiple optima generic for n > 2 | **Fixed in substance.** (ii) restricted to a unique optimum; L–R dropped; Mệnh đề 5 is a correct, locally computable convention (0.000 miscoordination under Robbins–Monro). Caveats R2 and R3. |
| N4: Định lý 5 errors and status note | **Fixed** (now Định lý 10: privileged critic, policy open; (b) demoted with the rank condition; (c) whole-stream; accurate status line). |
| N5: visitation condition | **Fixed** (p_min^L and the start distribution included; stated as qualitative). |
| N6: small items | **Fixed** (β wording corrected; the |F| caveat in (iii); processing-order lumping folded into (F1)). |

---

## 6. Final assessment

**What the paper establishes, rigorously, in the tabular full-observation regime:**
- Where optimism should be placed in DTDE: on a non-anticipative, teammate-generated variable.
- A taxonomy that sorts RAC, DAC, I2Q, MMQ, hysteretic and BQL by bias type.
- A positive result (Friend-Q on effect classes, stationary local kernel, support-premium bound).
- A separation result showing that outcome optimism fails on a natural lottery family where TFQ succeeds. My tabular runs reproduce it: TFQ 12.0/12, hysteretic 0.0, I2Q-style 1.0, IQL 5.6.

**Where its novelty lies.** In the analysis, not the algorithm. TFQ coincides with Friend-Q on inferred actions in the one-to-one, collision-free case, and §0 and the cancellation criteria in §7 say so honestly.

**What keeps it at 6 rather than 7:**
- The hidden-x case has no runnable policy result.
- The function-approximation and projection results are design bounds.
- Mệnh đề 5 is asymptotic only, as R2 shows.

**Bottom line:** accept-level theory (6) once R1–R4 are fixed. None of them is fatal.

## 7. To reach ≥ 7 (beyond this round)

1. A belief-level acting result for hidden x' (e.g. a support filter under deterministic kinematics with a bound against the privileged Q^TF).
2. A finite-sample version of Mệnh đề 5 (coordination probability as a function of η, the noise level and Δ), or a convention robust to constant step sizes.
3. The taxonomy check in §7: swapping the outcome context for x' inside the original DAC, RAC and I2Q code removes the luck bias.

---

## 8. Reproduction

```
PYTHONIOENCODING=utf-8 python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r4_T_checks.py
```

- (1) The expectile construction (p → 0 is bounded; K → ∞ diverges), and the hysteretic stationary point.
- (2) The Định lý 4(iv) bound on 200 random MDPs.
- (3) Mệnh đề 5 against argmax, at constant and 1/n step sizes.
