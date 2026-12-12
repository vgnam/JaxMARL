# Review r3 (theory): v3 TFQ (Teammate-Factored optimistic Q-learning)

*Reviewer T (theory), round 3.*

- **Scope.** `teb_q_v3.md` §1–§8, checked against my round-2 findings (`review_r2_theory.md`).
- **Code checked.** The movement and capture rules of `jaxmarl/environments/modified_predator_prey/modified_predator_prey.py` (`_move_all`, `step_env`), because (F1)/(F2) are claimed for MPP.
- **Standards.** Same as before: per-agent networks, local data, shared ε-greedy, RAC not modified, no experiments in scope. No RL training was run.

*New numpy scripts in `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\`:*
- `r3_T_twostep.py`: positional two-step game with stochastic capture and a lottery; TFQ vs I2Q-style vs IQL vs hysteretic. About 6 minutes.
- `r3_T_twostep_bigl.py`: the same game with a larger lottery.
- `r3_T_checks.py`: bias when (F2) fails, Định lý 5(c) against 5(b), the Allman rank condition, and equilibrium selection under asymmetric lumping. About 1 minute.

---

## 1. Score

**5 / 10 (borderline). Confidence 4 / 5.**

## 2. Verdict (one line)

The core is now right and well supported:
- Mệnh đề 2(a), the stationarity argument behind Định lý 4(i), and the hindsight taxonomy are correct.
- TFQ is the only arm that escapes both relative overgeneralisation (RO) and luck-chasing in a positional two-step game: 12.0/12 with a lottery where hysteretic gets 0.0, I2Q 1.0 and IQL 5.6.

Four results are still wrong or overclaimed:
- the collision case of (F1)/Mệnh đề 2(b), which matters in MPP;
- the EVPI bound;
- the Lauer–Riedmiller equilibrium-selection argument;
- Định lý 5(a)–(c), whose "status" note is not accurate.

---

## 3. What is correct (credit)

**Mệnh đề 2(a): correct.** The max over a Q-independent set F(s') is non-expansive, so the operator is a γ-contraction.

**Mệnh đề 2(b) and (c): correct in the collision-free case,** with teammate moves deterministic given a^{−i}.
- Then x' = f(s, a^{−i}), and Q*_team(s, a_i, a^{−i}) = E_{y'|s,a_i,x'}[R + γV*(s')] depends on a^{−i} only through x'.
- The map a^{−i} ↦ x' is onto F(s'), so max_{a'} max_{x''∈F(s')} Q^TF = V*.
- Uniqueness of the fixed point closes the argument.

**The stationarity claim in Định lý 4 is correct, and it is the real insight.**
- Given (s, a_i, x'), the next state is s' = (x', y') with y' ~ P_y(·|s, a_i, x'). No π_{−i} appears.
- So the sample (s, a_i, x', r, s') has a stationary conditional law even while the teammates learn.
- Off-policy Q-learning (Tsitsiklis 1994) applies, with the teammates acting as the behaviour policy over the x'-part of an extended action.
- This is a clean answer to the non-stationarity problem of IQL. It should be stated as a lemma of its own.

**Mệnh đề 1(a)/(c) and Định lý 3** are fine. Định lý 3 is honestly labelled folklore and scoped.

**The central empirical claim of the method holds in a minimal positional game** (`r3_T_twostep.py`, `r3_T_twostep_bigl.py`; 200 seeds; full state observed; teammate effect = its position; no action observability):

| arm | q = 1, no lottery | q = 0.6, no lottery | q = 0.6, lottery +30 / −5 | q = 1, lottery +60 / −8 | q = 0.6, lottery +60 / −8 |
|---|---|---|---|---|---|
| IQL | 19.18 | **5.70** (RO) | 5.46 | 15.84 | **5.56** (RO) |
| hysteretic | 20.00 | 12.00 | 11.86 | **0.69** (99% lottery) | **0.00** (99% lottery) |
| I2Q-style (max over full s') | 20.00 | 12.00 | **1.00** (100% lottery) | – | – |
| **TFQ** | **20.00** | **11.96** | **11.96** | **20.00** | **12.00** |

The optimum is 20q (20 at q = 1, 12 at q = 0.6) and the safe value is 5. With the small lottery, the hysteretic fixed point (≈13.4) is still below the coordinated value (≈18.75), so it survives. With the large lottery it chases luck, exactly as the stochasticity-vs-miscoordination dilemma predicts.

---

## 4. Findings

### N1. Collisions make P_x depend on a_i, which breaks F(s), the target and Mệnh đề 2(b) as written. In MPP, the prey's random move also enters x', so (F2) fails at the capture moment. Major — high confidence

**The rule in code.** In `_move_all`, entities resolve in index order. An entity whose target cell holds an entity not yet processed lets that entity move first; a cycle (swap) blocks both. Consequences:
- **Teammate moves depend on a_i.** If i (processed first) enters cell c, the teammate targeting c is blocked. So x'_j = f(s, a_i, a_j), not f(s, a_j).
- **Teammate moves depend on the prey's random move.** A predator targeting the prey's cell waits for the prey to move first. It moves only if the prey vacates, which happens with probability ≈ 4/5 (random prey). That is exactly the approach-to-capture step.

**Why this breaks the operator.**
- §2 says "add a_i to the conditioning", but F(s) = {x' : ∃ a^{−i}, …} and the target max_{a'} max_{x''∈F(s')} ignore a_i.
- The max therefore ranges over pairs (a', x'') that cannot occur jointly. Their Q entries condition on a null event, so they are never trained: tabular values stay at their initialisation, and a network extrapolates them.
- So Mệnh đề 2(b) (fixed point = lumped Q*_team) fails, and Nhận xét 7's claim that "F removes the extrapolation source" fails for the same reason.
- In MPP, (F2) is not "violated slightly" (§6.5). The prey-blocking channel acts precisely when a predator steps toward the prey.

**Fix.**
- Define F(s, a_i) = {x' : ∃ a^{−i}, P_x(x'|s, a_i, a^{−i}) > 0}.
- Use max_{a'} max_{x''∈F(s', a')} in both the target and the acting rule.
- State (F1) with P_x(x'|s, a_i, a^{−i}) and re-prove 2(b).
- For (F2), either use a benchmark variant where a move into the prey's cell is resolved deterministically (always blocked), or carry the bias through N2's corrected bound.

### N2. The bias bound when (F2) fails is wrong. TFQ's premium is support optimism, not EVPI. The same confusion appears in Mệnh đề 1(b). Major — high confidence

**What TFQ actually computes.** If the teammate's move slips with noise ν, then x' = f(s, a^{−i}, ν) and TFQ maxes over the *support*. Its per-step premium is

`Δ_sup = max_{a^{−i}} max_{ν ∈ supp} G(f(a^{−i}, ν)) − max_{a^{−i}} E_ν G(f(a^{−i}, ν))`,

which is ≥ EVPI(ν) = E_ν max − max E_ν.

**Counterexample** (`r3_T_checks.py` (1)). One teammate action; x' = good with p = 0.1, G(good) = 10, G(bad) = 0.
- EVPI = 0.
- TFQ overestimates by 9.0 per step.
- So the claim Q^TF − Q*_team ≤ γ/(1−γ)·EVPI(ν) is false.
- The same holds for "the bias of I2Q includes EVPI(ω) on y'": I2Q's bias is the support premium on y'.

**Mệnh đề 1(b) mixes up two operators.**
- E_c[max_a E[Y|c]] − max_a E[Y] = EVPI is the bias of *per-context-greedy averaging* (DAC Eq. 10, RAC's twin target).
- A *max over c* (DAC Eq. 11, the RAC teacher, I2Q, MMQ) has bias max_c E[Y|c] − E[Y], which is the support premium and is ≥ EVPI.

**Fix.**
- Define Δ_sup and prove Q^TF − Q*_team ≤ γ·sup_s Δ_sup(s)/(1−γ).
- Split Mệnh đề 1(b) into (b1) the per-context-greedy average, with EVPI bias, and (b2) the max over contexts, with support-premium bias.
- Classify RAC, DAC, I2Q and MMQ under (b1)/(b2) accordingly.

### N3. The Lauer–Riedmiller equilibrium-selection argument does not carry over. Multiple optima are generic for anonymous n > 2. Major — high confidence

**Why the L–R argument does not transfer.**
- L–R's coordination proof relies on two things:
  - *deterministic, monotone* learning dynamics: max-Q only increases, and the increase events are synchronised across agents;
  - the rule "on a strict increase, adopt the action *just taken*".
- A deterministic *fixed point* (Q^TF "is a deterministic table in expectation") is not enough. With stochastic y' and Robbins–Monro averaging, increases are noise events that are not synchronised.
- v3's rule ("switch to argmax only when the gain exceeds η") freezes whichever optimum component noise selected for *each* agent separately.

**Why tabular coordination usually works, and when it breaks.**
- Earlier simulations coordinated because both agents update mirror-image entries from the same samples.
- TFQ's lumping is **asymmetric**: i's own move is in y' for i but in x' for j. This breaks that correlation.
- `r3_T_checks.py` (4): an anti-coordination game where one agent has two actions with the same effect, with reward noise σ = 5, 400 seeds.
  - Without lumping: 0.000 miscoordination for every η.
  - With lumping: 0.055, 0.050 and 0.043 at η = 0, 0.5 and 2.0.
  - Inertia does not fix it.

**Why this matters for (iii).** With anonymous teammates, role symmetry (which two of three predators capture, which side each takes) makes the optimal joint action non-unique *generically*. So (ii) and (iii) together cover few real cases.

**Fix.**
- State (ii) only for a unique optimum.
- For multiple optima, use a convention that is computable locally from the observed s. All agents observe s, and at the fixed point every agent's lumped table identifies the same set of optimal joint *occupancies*. So each agent can take its component of, for example, the lexicographically first optimal joint occupancy (within an η-tie tolerance).
- Prove that, or leave multiple optima open, and drop the L–R claim.

### N4. Định lý 5 has errors, and the "status" note overstates it. Major — high confidence

**(a) is ill-posed.**
- When x is hidden, s = (x, y) is not observed. But Q(s, a, x') and the target max_{x''∈F(s')} Q(s', ·, x'') need the current x and the next x'.
- The soft-label regression can recover the *full-state* Q^TF as a privileged critic (labels over the pair (x_t, x'_t)).
- But the deployable acting rule and the bootstrap must live on h. That needs a belief over the current x and an optimistic choice over the credible x, which is QMDP-type optimism over the teammate's state.
- Its relation to Q^TF is not established, so "same fixed point Q^TF" is false for anything the agent can run.
- Also, injectivity of C is *not* needed for the soft-label identity: the lemma holds for any correct posterior. Injectivity and rank matter only for *learning* C.

**(c) is false as stated, and contradicts (b).**
- Per-step non-injectivity of C does not imply impossibility, because the dynamics can identify x'_t from later evidence.
- `r3_T_checks.py` (2): C(·|A) = C(·|B), yet the smoothed posterior of x₀ is one-hot, (1, 0, 0) or (0, 1, 0), depending on the later evidence.
- The correct impossibility statement is: two hypotheses with different targets that induce the *same law of the whole local data stream*. That is Định lý 3 generalised.

**(b) does not apply to the motivating case.**
- Allman–Matias–Rhodes (2009) identifiability from three consecutive observations requires an emission matrix of full column rank, i.e. |E| ≥ |X|.
- Reward-only evidence in MPP-dac has |E| = 3 against |X'| = 25 on 5×5 (49 on 7×7) (`r3_T_checks.py` (3)).
- Identifiability would need multi-step block emissions (super-symbols) with generic Kruskal-type conditions, plus a stationary teammate. The status note admits the second requirement but not the first.

**(d) is fine as a bound** given inf E[γ̂] > 0, apart from the domain issue in (a).

**On the status note.** It says (a), (c) and (d) are "chặt" (rigorous). Of these, only (d) holds as stated.

**Fix.**
- Restate (a) as recovery of a privileged full-state critic, and add (or leave open, clearly) a belief-level acting result.
- Rewrite (c) as non-identifiability of the full process law.
- State (b) with the block-emission rank condition, and say that reward-only MPP-dac meets it only under further assumptions.
- Correct the status line.

### N5. The visitation condition is sufficient but practically non-decaying, and it is missing terms. Moderate — high confidence

- **Missing terms.** ε_k ≥ c·k^{−1/(nL)} with conditional Borel–Cantelli (Lévy) works per episode. The lower bound must also include the environment-transition probabilities along the path (p_min^L, e.g. prey moves) and the start-state distribution.
- **Practical effect.** For nL = 30 the condition allows ε to fall only by a factor of about 0.63 after 10⁶ episodes. Say plainly that this is a qualitative guarantee.

### N6. Smaller points. Minor — high confidence

- **Nhận xét 6 misquotes round 2.** "β = 0.5 matches IQL" is wrong: β = 0.5 gave 38–99% optimal against IQL's 0%. The correct point is that β < 1 lost reliability as the penalty grew (k = −100: 38–40%). Fix the wording.
- **(iii) and the size of F.** "Anonymous" does not shrink F unless occupancies coincide: |F| ≤ 5^{n−1} at full scope. The local projection in §5 is where scalability comes from, and it lies outside the theorem. Say so in (iii).
- **(F1) on rewards.** (F1) requires R(s, a, s') = R(s, a_i, x', y'). In MPP the reward is determined by positions after movement, so this holds.
- **MPP ordering.** In MPP, i's own blocking by a teammate is also mediated by x', so P_y depends on teammates only through x'. Good. But processing order (agent index) makes the lumping agent-specific; note that as well.
- **Comparison table.** The table should say that TFQ's E_{y'} is a *sample* expectation. It currently does, which is fine. Also add Friend-Q's need for action observability as the only difference in the deterministic, collision-free case.

---

## 5. Round-2 findings: fixed or not

| Round-2 finding | Status in v3 |
|---|---|
| N1: binary template z leaves approach-stage RO untouched; (B1) inexact; Định lý 4 only Friend-Q | **Fixed.** x' is the teammate's full positional effect; (F1) is exact lumpability; F(s) is kinematic and non-trivial. The approach stage is now optimistic (11.96–20.00 in the r3 game). New sub-issue: the collision dependence on a_i (N1 above). |
| N2: (B3) makes the DBN redundant | **Fixed.** (B3) and the DBN are dropped from the main method; the DBN appears only in Định lý 5, whose own claims need repair (N4). |
| N3: "necessary and sufficient" overclaim | **Fixed in wording** (insufficient / sufficient / graded). The graded part has errors (N4). |
| N4: GLIE, tie-break, novelty | **Partly fixed.** Explicit visitation assumption with a sufficient condition (N5 caveats); positioned against Friend-Q (positions instead of actions, kinematic F, anonymity). The tie-break is replaced by an inertia rule whose L–R justification does not hold (N3 above). |
| N5: revelation / MAR | **Fixed** in the main setting (x' always observed). In Định lý 5 the posterior uses all local data including reward, which is correct. |
| N6: small items | **Mostly fixed.** Mệnh đề 1(b) is rewritten with EVPI, but conflates the two operators (N2 above); Nhận xét 7 replaces 2(d); heuristics are marked; the target is defined through the projection. |

---

## 6. To reach ≥ 6, the next version must:

1. **Handle collisions (N1).** Use F(s, a_i), (F1) with a_i, and the target and acting rule over feasible (a', x'') pairs; re-prove 2(b). Either specify an MPP variant where (F2) holds (moves into the prey's cell are blocked deterministically), or state the bias via item 2.
2. **Replace the EVPI bound with the support-premium bound (N2)**, with proof, and split Mệnh đề 1(b) into per-context-greedy (EVPI) and max-over-context (support premium).
3. **Restrict Định lý 4(ii) to a unique optimum (N3)** and remove the L–R argument. Optionally prove the locally computable convention: the lexicographically first optimal joint occupancy from the observed s. Note that (iii) with role symmetry generically needs it.
4. **Repair Định lý 5 (N4).** (a) becomes a privileged critic, with the acting rule on h stated as open; (c) becomes non-identifiability of the whole data stream; (b) gets the block-emission rank condition; correct the status note.

## 7. To reach ≥ 7, additionally:

5. **Prove a belief-level result for hidden x'.** For example, show that acting by max over (credible x, F) using the privileged Q^TF is optimal or bounded under a stated condition (a deterministic-dynamics support filter). Alternatively, give an identifiability result for persistent teammate position under reward-only or noisy-position evidence that actually meets the rank conditions.
6. **Prove a function-approximation or projection result for §5,** e.g. an error bound for the local occupancy projection that combines with the contraction. Turn Nhận xét 7 into a statement, e.g. overestimation ≤ max extrapolation error over infeasible pairs.
7. **Prove coordination with multiple optima** via a local convention, covering the anonymous symmetric case.

---

## 8. Reproduction

```
python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r3_T_twostep.py
python C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r3_T_checks.py
```

- `r3_T_twostep.py`: IQL, hysteretic, I2Q-style and TFQ for q ∈ {1, 0.6}, with and without the lottery. About 6 minutes.
- `r3_T_checks.py`: (1) support premium vs EVPI; (2) a non-injective C identified through dynamics; (3) the Allman rank condition for reward-only evidence; (4) equilibrium selection with asymmetric lumping. About 1 minute.
- `r3_T_twostep_bigl.py`: the large-lottery variant (+60 / −8). I ran only IQL, hysteretic and TFQ, by calling its `run()` function directly. Its `__main__` block runs all four arms including I2Q.
