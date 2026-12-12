# Review R2 (Reviewer M: method design and novelty), TEB-Q v2

*Reviewed: `loop/teb_q_v2.md`, against my round-1 review (`review_r1_method.md`) and Reviewer T's (`review_r1_theory.md`). I re-read the capture, load and observation code in `stag_hunt.py`, `lbf.py` and `modified_predator_prey.py`. I ran no RL training. The tabular numpy checks each take seconds:*

- *`C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r2_M_twostage.py`: two-stage game with stochastic capture and a lottery (environment-luck) action*
- *`C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r2_M_noz1.py`*
- *`C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r2_M_d2.py`*
- *`C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r2_M_geometry.py`: which cells can host an engaging teammate*

**Score: 4 / 10 (borderline reject; up from 3). Confidence: 4 / 5.**

**One-line verdict.** v2 fixes the fatal operator bug: the optimistic, support-gated target is correct, and on my two-stage game it beats hysteretic under environment luck. But once the change is made the method *is* Friend-Q over an anonymous engagement statistic in an action-observable setting:
- the learned DBN and the belief have literally no job on the three benchmarks;
- β ∈ (0, 1) is useless;
- the setting change (B3) removes the difficulty that defines the DTDE line of work the paper wants to beat.

What is left is a sound, but small and largely known, idea.

---

## 0. What improved (credit)

- **The operator is now right.** V_β is a max over a Q-independent support, so it is a γ-contraction (Mệnh đề 2a), and β = 1 is luck-free distributed-Q / Friend-Q on feasible engagements. My round-1 F1 and T-F1 are fixed (§2, table A).
- **M2 is a real conceptual correction.** "Per-context greedy bootstrap is right when the context is a non-anticipative teammate variable, and luck-chasing when it is an outcome" explains RAC and DAC cleanly. Of everything in the paper, this is what the community would remember.
- **Honest scope.** n > 2 is stated as approximate, ties are an open problem, the standard benchmarks lack outcome noise, and Friend-Q is acknowledged.

---

## 1. Re-run: is the optimistic target right? (`r2_M_twostage.py`, 100 seeds, two co-learners, shared ε 1 → 0.05)

**Game.** Stage 1: W (+s per wanderer) or A (approach). Stage 2, for adjacent agents only: S, C (catch) or L (a lottery paying H = 24 with probability 0.2, mean 4.8 per agent, independent of the teammate).
- Two catchers pay R with probability q; one catcher pays −30.
- z₁ = "mate approached" and z₂ = "mate pressed catch" are pre-outcome and visible (B3). F(s₂) = {0} if the mate is not adjacent.
- Cells show the exact expected team return of the joint greedy policy, with P(optimal) in parentheses.

| config | IQL | hysteretic | v1 (exec bootstrap) | **v2 β = 1** | v2 β = 0.5 | v2 β = 0 | v2 max-all (S ≡ Z) |
|---|---|---|---|---|---|---|---|
| A: deterministic, no lottery (opt 11) | 9.80 (.80) | 11.0 (1.0) | 5.06 (.01) | **11.0 (1.0)** | 10.10 | 8.48 | 11.0 |
| B: stochastic capture q = .6, R = 19 (opt 11.4) | 9.74 | 11.4 (1.0) | 5.12 | **11.4 (1.0)** | 9.29 | 9.10 | 11.4 |
| C: lottery, deterministic capture (opt 11.2) | 6.77 (0) | 9.53 (0) | 10.77 | **11.2 (1.0)** | 6.69 | 6.90 | 11.2 |
| D: lottery + q = .8 (opt 11.2) | 6.75 (0) | 9.39 (0) | 9.34 | **10.74 (.97)** | 6.75 | 6.90 | 10.74 |
| E: D with fast ε (20%) | 6.49 | 8.93 | 9.48 | **10.84 (.93)** | 7.03 | 6.90 | 10.77 |
| D2: D with s = 4, 3k episodes | 8.10 | 9.50 (0) | – | 9.56 (.56) | – | – | – |
| D2, 12k episodes, α = .05 | – | 9.52–9.60 (0) | – | **11.05–11.14 (.95–.98)** | – | – | – |

What the table shows:
- The v2 target escapes RO and is **robust to environment luck where hysteretic is not** (C, D, E, D2). This is the first time the core claim holds in a sequential game. Credit.
- **β ∈ (0, 1) is useless.** At β = 0.5 the result is IQL-like (C: 6.69, D: 6.75). The interpolation is not a graceful knob, because the belief-mean branch re-imports RO into the target. The method is β = 1.
- **Max-all = support in every row.** In a tabular learner, Q at an infeasible z is never labelled, so the max over it is inert. The benefit claimed in Mệnh đề 2(d) is a *function-approximation extrapolation effect*, not a property of the operator (F3).
- **Finite-sample sensitivity under outcome noise** (D2 at 3k episodes ties hysteretic). The asymptotics are fine, but the rarely visited z = 1 heads are noisy.
- **Approach-stage engagement does not matter here.** With engagement defined only at the catch step (`teb2_noz1`), results were unchanged (A: 11.0, D: 10.72), so I do not claim the B1 gap in F4 shows up in this toy.

Note: on this game v2 β = 1 *is* Friend-Q. z₁ and z₂ are the mate's full actions, so no gap separates the two.

---

## 2. Findings

### F1. The learned DBN (and the belief) has no job on any of the three benchmarks. MAJOR / high
- **Catch and LOAD are not moves.** In Pursuit (`stag_hunt.py`), catching agents do not move, and adjacency is checked after the moves. In LBF (`lbf.py`), the loading group is the adjacent agents with LOAD pending, and a loader does not move. So **z_t ≥ 1 requires a teammate adjacent to the target already at o_t**, i.e. at Chebyshev distance ≤ 2, which is always inside the 5×5 view. F(s_t) is therefore a deterministic function of o_t. No out-of-view support tracking is ever needed.
- **Even for move-to-engage tasks the job is one cell.** Of the 10 cells from which a teammate could be adjacent to my target after one move, exactly one (e.g. (0, 3) for target (0, 1)) lies outside the 5×5 view (`r2_M_geometry.py`).
- **MPP gives no job either.** MPP-state sees everything. MPP-dac does not see the teammate, so B3 fails and the method does not apply.
- **The β = 1 claims never use the learned parts.** By Nhận xét 6's own argument, β = 1 does not depend on π_ψ, and the support comes from hard-coded kinematics. Every main claim (Định lý 4, Hệ quả 5, the luck robustness) uses β = 1. The deep DBN and b⁻ enter only the β < 1 branch, which F2 shows is harmful.
- **Nhận xét 6 is wrong for catch/load tasks.** A teammate that will come back later is handled by bootstrapping over future states, not by the support at t.
- **Fix.** Drop the DBN and the "belief" framing (rename the method), or move to a task where engagement can start from outside view within the reach horizon (e.g. MPP-state with sight radius 1–2 plus stochastic capture). Report the fraction of decision states where S_DBN differs from both S_visible and Z. My estimate is that on standard Pursuit and LBF this fraction is 0.

### F2. β ∈ (0, 1) re-imports RO into the target. MAJOR / high
Any β < 1 averages teammate behaviour in the bootstrap. In the table above β = 0.5 performs at the IQL level. The "IQL ↔ Friend-Q interpolation" is mathematically true (Mệnh đề 2b, c) but has no use. The β = 0 ≡ IQL identity now serves only as a sanity limit.

**Fix.** Present β = 1 as the method and β = 0 as a check. Drop b⁻ from the method, or give it a specific role, e.g. tie-breaking.

### F3. Mệnh đề 2(d) and M3 (feasibility vs max-all) are ill-posed as operator statements. MAJOR / high
For z ∉ F(h), (𝒯Q)(h, z, a) = E[r + γV | h, z, a] conditions on a probability-zero event. The data never define Q there, so "max-all overvalues infeasible states" is a statement about how a network *extrapolates* untrained heads. In tabular form max-all equals support (my runs; also by construction).

Friend-Q on the *true* state is automatically feasibility-correct: if no teammate can engage, all teammate actions give z = 0. The feasibility mask therefore adds something only relative to DAC's latent contexts, whose state lacks teammate positions.

**Fix.** Restate Mệnh đề 2(d) as a claim about *function approximation* (untrained z-heads take extrapolated values) and test it empirically (DAC with z vs mask). Drop the claim that it is a property of the operator.

### F4. Định lý 4 does not hold for the template's binary z: B1 sufficiency fails. MAJOR / high
- **Why it fails.** B1 requires P(s' | s, a) to depend on a^{−i} only through z, plus parts whose distribution does not depend on (a_i, z). With z = 1{teammate adjacent and catching}, all of the teammate's *movement* sits in z = 0, and it changes s' (the teammate's position). Its law is the teammate's current policy, which is non-stationary.
- **Consequences.**
  - Q^F then averages over teammate movement, so (iii), independence from teammate policy, fails.
  - Optimism does not cover the teammate *approaching*, which is the temporal part of RO in MPP and Pursuit.
  - The "tight for n = 2" statement holds only when z is the teammate's full action, i.e. exactly Friend-Q.
- **Fix.** State the theorem for z = the teammate's full (visible) action, and acknowledge that this is Friend-Q. Then prove what the projection costs: a bound on the suboptimality of the engagement projection, or conditions (e.g. approach handled by an engagement variable on moves) under which the binary z is sufficient. My toy did not show a failure, so a counterexample with timing costs (an early arrival pays −P per step, as in MPP) is the test to run.

### F5. B3 changes the problem class; it is legitimate only if the paper is repositioned. MAJOR / high
- **What the DTDE line assumes.** DAC's abstract defines the setting as each agent observing only "the states, its local actions, and the shared team rewards". Lack of access to teammates' actions *is* the problem DAC, I2Q, RAC, MMQ and BQL address.
- **What B3 does.** Rendering the teammates' last actions moves the work into the **action-observable** setting that Zhai et al. explicitly label as different. The natural baselines are then **JAL / Friend-Q / distributed Q over visible neighbours' actions, MF-Q, Zhai's dynamic belief, and opponent modelling**, not IQL, I2Q or DAC.
- **What Định lý 3 does and does not show.** It shows that *some* teammate-attributable, non-anticipative evidence is necessary for *guaranteed* noise-robust escape. It does not show that observing *actions* is needed (positions suffice for move-to-engage coordination), and it does not make the B3 setting non-trivial.
- **Is it trivial under B3?** For n = 2 under B3 with an observed state, TEB-Q v2 β = 1 **is** Friend-Q (my toy is literally that). What differs from Friend-Q is only the anonymous projection for n > 2 (F4, F6) and partial view (F1: no job).
- **Where B3 holds without an env modification.** In **MPP-state**, coordination is adjacency, and the teammate's move is visible through positions.
- **Fix.**
  - Either (a) reposition explicitly as "local, action-observable cooperative MARL" (robots that see their neighbours), and make deep Friend-Q / distributed Q over visible neighbour actions the main baseline;
  - or (b) restrict to tasks where z is revealed by *positions* (MPP-state family plus stochastic capture), which keeps the standard DTDE information set: own obs, own action, reward, with the teammate visible in obs as in MPP-state.

  In either case, B3-modified Pursuit and LBF must not be presented as standard benchmarks.

### F6. New design flaw in Pursuit: the binary anonymous z causes over-commitment and equilibrium-selection failures. MAJOR / medium-high
- **Over-commitment.** In `stag_hunt.py`, *every* adjacent catcher freezes on a capture and leaves the grid. With z = 1{≥ 1 other catches}, each of three adjacent agents best-responds to z = 1 with catch. All three catch and freeze, wasting an agent that the team optimum keeps. The binary statistic cannot express "exactly two should catch".
- **Equilibrium selection.** With 8 symmetric agents and stags there are many optimal joint actions. Friend-Q-style agents pick components of *different* optima: Littman 2001's known limitation, which is why Lauer & Riedmiller add a policy-update rule.
- **Why the tie-break fix does not hold.** The proposed "fixed tie-break by action order" is egocentric, so it is not a joint convention. With function approximation, near-ties are what actually occurs, not exact ties.
- **Fix.**
  - Use a count-valued z with the optimism on "the needed number of others" (z = number of other catchers, and the max picks the minimal sufficient count).
  - Add a Lauer–Riedmiller-style "change the greedy action only on strict improvement" rule (implementable as a hysteresis on argmax switches), or an allocentric convention.
  - Treat Pursuit as a secondary benchmark.

### F7. The novelty is now smaller, and honestly stated. MAJOR (for ICML) / high

| Component | Prior | Verdict |
|---|---|---|
| β = 1 target over teammate actions, convergence in coordination games | **Friend-Q** (Littman 2001); distributed Q (Lauer & Riedmiller 2000); optimistic JAL | Known. Under B3 with n = 2 it is identical |
| Robustness to reward and transition noise | Q-learning over joint actions learns expected values (JAL); the stochasticity dilemma (Wei & Luke 2016; Palmer et al. 2018) | The property is inherited from JAL. New only as the contrast with lenient and hysteretic Q |
| Anonymous neighbour-action statistic | **MF-Q** (Yang et al. ICML 2018) | MF-Q averages; here the max is taken. Small delta |
| Feasibility mask | Friend-Q on the true state is already feasibility-correct (F3) | New only vs DAC's latent contexts |
| Belief over teammates' current behaviour | Zhai et al. IJCAI 2023 (action-observable); Deep BPR+; Ren et al. 2022 | Unused at β = 1 (F1, F2) |
| Necessity (Định lý 3) | Identifiability folklore (the proposal says so) | A short lemma |
| State-vs-outcome hindsight taxonomy (Mệnh đề 1, M2) | Brown, Smith & Sun 2010 (information relaxation); Baisero & Amato 2022 | **The most useful new piece for the context-MARL community** |

**Are the contributions in §6 credible for ICML?**
- (1) The necessity/sufficiency pair: the sufficiency half is Friend-Q plus a projection that does not hold as stated (F4), and the necessity half is folklore. Workshop or AAMAS strength as it stands.
- (2) The taxonomy: credible and interesting, *if demonstrated*: RAC and DAC should degrade under outcome noise, and a z-conditioned operator should not.
- (3) TEB-Q as a method: thin.

The most promising ICML framing is an **analysis paper with a fix**: "Context-based optimism in DTDE is luck-biased; non-anticipative teammate contexts remove the bias; here is the necessity lemma and a minimal operator." The DBN should not be in the paper.

### F8. Smaller issues. MINOR
- n_min "counted by state clusters" is an unspecified hand-tuned component.
- Min-of-two-heads (online and target) inside the max is reasonable, but the target head lags, so this is a bias-variance trade-off that needs an ablation.
- In MPP the prey's move can block predator moves, so z depends mildly on exogenous noise (B2 is mildly violated). Say so.
- The template still needs per-task choices (the interaction actions, the target rule, the threshold). Call it a template with three slots, not "general".

---

## 3. Round-1 findings: fixed or not

| Round-1 finding | Status in v2 |
|---|---|
| F1 acting-only optimism kills multi-step escape | **Fixed** (verified: 11.0 / 11.4 / 11.2 in the table above) |
| F2 A2 stickiness on a per-step action | **Fixed** (latent = teammate state; z is not sticky) |
| F3 the DBN is not needed | **Not fixed, now worse.** Its new job is provably empty on Pursuit and LBF (engagement needs a teammate already adjacent, always in view); MPP-state is fully visible; MPP-dac violates B3 (F1) |
| F4 A3 false (catch looks like stay) | **Resolved by changing the setting** (B3). Legitimate only with repositioning (F5) |
| F5 credible set vs support | **Fixed** (support); but support vs max-all is not an operator property (F3) |
| F6 hand-designed z | **Partly.** Template plus equal features plus a learned-z control are promised. The template has three task-specific slots (F8) |
| F7 reward excluded | **Acceptable** as a choice under outcome noise |
| F8 winner's curse, contraction, frozen agents, A1 | **Mostly fixed.** Contraction holds, frozen agents are masked, min-of-heads and n_min are added. Finite-sample noise in z-heads still visible (D2). B2 is mildly violated in MPP |
| Novelty vs JAL / MF-Q / FMQ / DAC / Zhai | **Repositioned honestly**, which makes the delta smaller (F7) |
| Benchmark with outcome noise | **Acknowledged** (§5.3), not yet specified |

---

## 4. Killer baselines (equal features: every arm gets the same visible teammate positions and last actions)

1. **Deep Friend-Q / distributed Q over visible neighbours' actions**: Q(o, a_i, a_visible) with a max over the visible teammates' actions (joint max for ≤ 2 neighbours). *If it ties TEB-Q, the projection and mask add nothing.*
2. **Hysteretic / lenient / expectile IQL with the teammates' last actions as input.** These show whether the robustness comes from the operator or from the feature.
3. **MF-Q** with ā = the visible neighbours' action histogram (mean-based).
4. **DAC** (its own contexts), and **DAC with z as the context** (max-all): tests F3 under function approximation.
5. **RDO** (upper-CVaR of the return), **MMQ**, **BQL**, **I2Q**, **RAC**, **HC-RAC** (Pursuit p = −1: 35.8), IQL.
6. **Ablations:** β ∈ {0, 0.5, 1}; mask vs max-all vs visible-only; binary vs count z; with and without the argmax-hysteresis rule; with and without outcome noise.

**Kill conditions:**
- (1) or (2) is within 2 SE of TEB-Q on the outcome-noise benchmark.
- TEB-Q does not beat hysteretic and RDO there by more than 2 SE.
- β < 1 or the DBN never helps (expected).

---

## 5. To reach ≥ 6 the next version must:

1. **Choose and defend the information setting** (F5). Either reposition as action-observable local MARL with Friend-Q-family baselines, or restrict to tasks where z is revealed by positions (MPP-state family with stochastic capture). Do not present B3-modified Pursuit or LBF as standard DTDE benchmarks.
2. **Drop the DBN, b⁻ and the β-interpolation from the method** (F1, F2), or show a task where S_DBN differs from S_visible and from Z on a non-negligible fraction of states *and* this changes returns.
3. **Fix Định lý 4's scope** (F4). State it for the full teammate action (= Friend-Q, cited as such), and add a projection result for the anonymous engagement statistic (sufficiency conditions or a suboptimality bound), including the approach (movement) phase.
4. **Fix the Pursuit design flaws** (F6): a count-valued z with "minimal sufficient count" optimism, plus an argmax-hysteresis or allocentric convention for equilibrium selection.
5. **Restate Mệnh đề 2(d)** as a function-approximation claim and test it (F3).
6. **Specify the headline benchmark with outcome noise and a luck source**: e.g. MPP-state with capture probability q < 1, a high-variance solo option (lottery or hare), P ∈ {0.5, 1}. Include the two-stage tabular ladder above in the paper.
7. **Run the equal-feature killer baselines** (§4), with deep Friend-Q over visible actions as the main one.

## To reach ≥ 7, additionally:

8. **Make the state-vs-outcome hindsight result an empirical headline.** RAC, DAC and HC-RAC lose under outcome noise, and their z-conditioned (non-anticipative) counterparts do not, using the same architectures.
9. **Give a non-trivial theorem beyond Friend-Q.** For example: n > 2 anonymous engagement with bounded projection error, or convergence with argmax hysteresis under multiple optima.
