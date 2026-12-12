# Review R3 (Reviewer M: method design and novelty), TFQ (v3)

*Reviewed: `loop/teb_q_v3.md`, against `review_r2_method.md`. I re-checked `modified_predator_prey.py` (step order, move resolution, `obs_type="state"`) and `stag_hunt.py` (`capture_action=False` path). Sources I read this round:*
- *BQL (arXiv 2302.01188; UAI 2025): the HTML text, for the operator, the stochastic-environment claim and the neural implementation;*
- *the I2Q NeurIPS 2022 abstract (proof assumes deterministic environments);*
- *MMQ (2411.11099; abstract and search results).*

*I ran no RL training. The new tabular check is `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r3_M_positional.py` (about 50 s).*

**Score: 5 / 10 (borderline; up from 4). Confidence: 4 / 5.**

**One-line verdict.** v3 is the first coherent version. The setting is standard positional DTDE, the operator is sound, and the "optimism over teammate effects, expectation over the environment" story is clean. In a positional two-stage hunt with a luck source it beats I2Q-style next-state optimism, hysteretic Q, BQL and IQL by a wide margin.

It is not yet an ICML accept, for three reasons:
- **BQL already claims luck-free convergence to the global optimum in stochastic environments without observing teammates.** v3 cites BQL only as evidence that I2Q degrades. This is the central novelty threat and it is not addressed.
- **In the only natural F1 benchmark (MPP-state), x' is in one-to-one correspondence with the teammate's action** (up to blocked moves). So TFQ is Friend-Q on actions inferred from position deltas, and "no action observation needed" is a weak distinction there.
- **The scope of F1 and the scaling claims (arbitrary n, local projection, argmax inertia under function approximation) are asserted, not supported.**

---

## 0. Credit (what is now right)

- **Setting.** The information set is standard DTDE: own obs, own action, team reward, with teammates visible in obs. There is no action observability and no rendered actions. Round-2 F5 is resolved.
- **The variable.** z = x' (the teammate's full next-position effect) with exact lumpability F1 removes the binary-engagement gap (round-2 F4) and covers the approach phase.
- **Leaner method.** β, b⁻ and the DBN are out of the method (round-2 F1, F2). The DBN now appears only in a graded identifiability result (Định lý 5), which is the honest place for it.
- **The contrast table in §3** (IQL / I2Q / MMQ / DAC / RAC / Friend-Q / TFQ, "optimism over what") is the best artefact of the whole loop. Analysis paper plus minimal fix is the right framing.
- **Honest statements.** Nhận xét 7 (F vs max-all) is now labelled an empirical hypothesis, and the F2 violation in MPP is acknowledged.

---

## 1. Re-run: positional two-stage hunt (`r3_M_positional.py`; 100 seeds; two co-learners; shared ε 1 → 0.05 over 60%)

**Game.**
- Stage 1: go NEAR the stag, or go to the HARE area. The position is visible, so it is the teammate's effect x'.
- Stage 2 at NEAR: hold back, or step adjacent (visible). Both adjacent: capture with probability q, paying R. Exactly one adjacent: −30.
- Stage 2 at HARE: idle (+4 per agent, safe), or chase (visible move; catches with probability 0.2 for H = 24 each, mean 4.8). This is pure environment luck.
- Optimum: both NEAR and adjacent, 11.2.

Methods:
- **TFQ:** Q(s, a, x'), with the target max over a' and over x'' ∈ F, and the expectation over outcomes.
- **I2Q-style:** Q(s, a, s'), with a max over the full observed s', outcome flags included.
- **BQL:** the neural-style simplified BQL (mean tracker Q^e, asymmetric pull with weight λ).
- **Hysteretic** (β = 0.1) and **IQL**.

Cells show the exact expected team return of the joint greedy policy, with P(optimal) in parentheses.

| config | IQL | hysteretic | BQL λ = .1 | BQL λ = .01 | I2Q-style | **TFQ** |
|---|---|---|---|---|---|---|
| RO, deterministic capture, no lottery | 9.22 (.38) | 11.20 (1.0) | 8.13 | 8.00 | 11.20 (1.0) | **11.20 (1.0)** |
| RO, q = .8, no lottery | 9.12 | 11.20 | 8.16 | 8.00 | 11.20 | 10.69 (.84) |
| RO, deterministic capture + lottery | 8.80 (.23) | 9.39 (0) | 9.18 | 9.58 | 9.22 (0) | **11.20 (1.0)** |
| RO, q = .8 + lottery | 8.84 | 9.39 (0) | 9.18 | 9.58 | 9.20 (0) | **10.83 (.88)** |
| same, fast ε (20%) | 8.58 | 9.33 | 9.21 | 9.49 | 8.06 | **10.35 (.73)** |
| same, 12k episodes, α = .05 | 8.51 | 9.38 | 9.31 | 9.60 | 9.59 | **11.20 (1.0)** |

**Reading.**
- **Luck separation.** With a luck source, every outcome-optimistic method (hysteretic, I2Q-style, BQL) falls into the lottery trap (≈ 9.4–9.6). TFQ reaches the optimum. This is exactly the separation the paper needs, and it is clean.
- **Without a luck source**, I2Q and hysteretic tie TFQ, so the benchmark must contain luck.
- **TFQ has a finite-sample cost under outcome noise** (q = .8: 84–88% at 4k episodes, 73% with fast ε, 100% at 12k). Its z-conditional values are averaged over noise while the competitors' optimistic values are not. Report sample efficiency honestly.
- **Caveat on BQL.** My tabular "neural-style BQL" fails plain RO (8.0–8.2). That may understate BQL, whose theory uses epoch-wise deterministic exploration policies, which violates the user's ε-greedy constraint. The deep comparison must use the authors' implementation.
- **In this game TFQ = Friend-Q on inferred teammate actions.** Positions are in one-to-one correspondence with the teammate's actions (see F2).

---

## 2. Findings

### F1. BQL pre-empts the luck-robustness claim, and v3 does not engage with it. MAJOR (novelty-critical) / high
- **What BQL claims.** The best-possible operator (Eq. 6 of BQL) takes the max over transition distributions P_i(·|s, a_i) **induced by the other agents' deterministic policies**, and the expectation over s' under each. That is "optimism over teammates, expectation over the environment", in stochastic environments, without observing teammates. The paper calls itself the first decentralized algorithm with guaranteed convergence to the global optimum in stochastic environments.
- **The real distinction from TFQ** is the route to identification:
  - (a) BQL needs coverage of the others' *deterministic policies* (epoch-wise random deterministic exploration, i.e. exponential coverage of policy space), and in its neural form relies on buffer non-stationarity with a hysteretic-like λ. TFQ needs F1 (an observable, lumpable teammate effect) and works with plain ε-greedy.
  - (b) TFQ's kernel is stationary per step; BQL's guarantee is asymptotic over policy enumeration.
  - (c) BQL needs a unique optimum; TFQ adds argmax inertia.
- **Positioning.** §1 M1, §7.1 and the §3 table must place BQL as "luck-free in theory, by brute-force policy coverage", and TFQ as "luck-free by observing effects, with standard exploration".
- **Fix.** Add BQL as a row in the §3 table. State the trade-off (observability vs policy coverage) as a proposition: e.g. under F1, TFQ needs O((ε/|A|)^{−(n−1)L}) samples per tuple, while BQL needs coverage of |A|^{|S|(n−1)} deterministic joint policies in the worst case. Run BQL's own code in the deep experiments.

### F2. In MPP-state, TFQ is "effect-lumped Friend-Q". The novelty claim "no action observation needed" must be stated as a lumping result, not as a capability. MAJOR / high
- **Why.** Predators move deterministically by action (5 moves), and blocked moves end in the same cell as stay. So x' = teammate position is the teammate's action modulo effect-equivalence. Friend-Q on actions inferred from Δposition (inverse dynamics), with blocked moves labelled "stay", is literally TFQ.
- **Where TFQ genuinely adds something:** (i) many-to-one action→effect maps (collisions, walls), where Q over x' is the correct sufficient statistic and inferring actions is ill-posed; (ii) anonymous occupancy for n > 2; (iii) luck-free optimism via F2 when actions are observed but outcomes are noisy. Friend-Q has (iii) too.
- **Fix.** Frame TFQ as **Friend-Q over effect classes** (Mệnh đề 2(b) already says so) and make "Friend-Q on inferred actions" a baseline. The contribution is then the *analysis*: which variable must optimism range over (non-anticipative teammate effects) and why I2Q, MMQ, RAC and DAC range over the wrong one. That is a fine ICML analysis contribution if the experiments show it. It is not a new algorithmic capability.

### F3. F1 holds on few standard tasks, and its F2 part is violated more than "mildly" in MPP. MAJOR / high
From the code:

| Env | F1 (teammate acts only through visible positions)? | F2 (x' fixed before the noise)? | Notes |
|---|---|---|---|
| **MPP `state`** | Yes: capture = adjacency after the moves; positions are in obs | **Violated when a predator targets the prey's cell.** Move resolution lets the unprocessed prey move first (recursively), so the teammate's x' depends on the prey's random move | **The prey's random move happens inside the same step, before adjacency is counted**, so standard MPP already has a native luck source in y'. Good: I2Q's max over s' will chase "the prey steps next to me" |
| **StagHunt `capture_action=False`** (PyMARL `pred_prey_original`) | Yes: capture = stag surrounded (≤ `capture_conditions` free neighbours); occupancy grid | Partly: random agent move order and prey moves | 8 anonymous agents with a 5×5 view, which is the natural test for the local projection. **But no miscapture penalty, so RO is weak.** It needs `reward_time` or a collision cost to create RO |
| StagHunt / Pursuit with catch | No (catch is invisible) | – | Excluded (§6.1), correctly |
| LBF | No (LOAD is invisible unless it succeeds) | – | Excluded |
| MPE spread / tag | Approximately (relative positions and velocities in obs) | Yes | **Continuous x'**: the max over F(s) becomes a continuous inner optimisation. Not covered by §3 |
| SMAX | No (attacks change enemy health) | – | Excluded |
| Overcooked | Partly (shared objects changed by a teammate's interact action) | – | Factorising s' = (x', y') is ambiguous for shared objects |

So the headline lives essentially on MPP-state variants, plus possibly StagHunt without the catch action and with an RO-inducing cost.

**Fix.**
- State this table in the paper.
- Use MPP-state with the native prey-move luck as the *natural* benchmark, then add stochastic capture and a lottery (hare) as controlled variants.
- Add StagHunt (`capture_action=False`, with a time or collision cost) as the many-agent, partial-view test of the local projection.
- Quantify the F2 violation in MPP: the fraction of steps where a teammate targets the prey cell.

### F4. Scaling of the max over F and of the evaluation over all x''. MAJOR / medium-high
- **Compute is fine for small n.** For n = 2 (MPP), |F| ≤ 5. For n = 4 (QTRAN's 7×7 MPP), |F| ≤ 125. Evaluating a hypernetwork head on 125 candidate x'' per transition is cheap if o generates the weights and x'' is the *input* to the generated MLP (one hypernetwork forward per sample). If x'' conditions the hypernetwork, it costs 125 forwards: say which.
- **Statistics are the binding constraint, not compute.**
  - (a) The tabular condition "every (s, a_i, x') is visited infinitely often" needs a probability of about (ε/|A|)^{n−1} per specific joint teammate move, which is exponential in n.
  - (b) With function approximation, most x'' ∈ F at a given o are *never co-observed* with o, so the max ranges over |F| extrapolated values. The winner's curse grows with |F|, which is exactly the RAC-teacher pathology that Nhận xét 7 blames on max-all, now inside F. Clipped double-Q helps but does not remove it.
- **Fix.** Enumerate F only for teammates inside R_loc, and cap k_loc (e.g. ≤ 2, so |F| ≤ 25). Report the overestimation (Q at the chosen x'' minus the realised return) against |F|, and give an ablation over R_loc. Consider replacing the hard max with a max over x'' that have at least n_min nearby samples (a density or count model); this is the honest version of "feasible".

### F5. The local projection (§5) bound is incomplete. MAJOR / medium
The bound γ/(1−γ)·sup|R dependent on teammates outside R_loc| counts only reward. Teammates outside R_loc at t can **enter** R_loc at t+1 (or block i's moves), so x'_loc depends on their actions. F1 then fails for the projected variable through the *transition*.

**Fix.** Define x'_loc over a radius R_loc + 1 (the reach ring), or add a transition term to the bound: γ/(1−γ)² · Rmax · sup TV(P(x'_loc, y' | s, a_i, x'_loc-teammates) − P(… | all teammates)). State the projection as a heuristic with this coupling term.

### F6. Argmax inertia (Lauer–Riedmiller) is not specified for function approximation. MINOR–MAJOR / medium
- **What LR needs.** LR's rule keeps a *policy table* and changes π(s) only on strict improvement. With a network over o there is no stored per-state greedy action, and "only switch if the gain exceeds η" needs either a separate policy head (trained by distillation, with switches gated by η) or recurrence on the previous action, which only gives temporal inertia, not per-state inertia.
- **Different agents can still settle on different conventions** at near-ties early on. LR's argument requires Q already within η/2 of Q^TF everywhere, which never holds during deep training.
- **Fix.** Specify the implementation (a policy head π_φ(o) updated only where max_a Q_opt(o, a) − Q_opt(o, π_φ(o)) > η), ablate it, and measure miscoordination at ties in MPP (two symmetric approach sides).

### F7. Theorems: mostly correct for the stated scope, but (iii) and Định lý 5(b) overreach. MINOR–MAJOR / medium
- **Định lý 4(i)–(ii) for n = 2** under F1–F2 is effect-lumped Friend-Q / distributed Q convergence. Correct, but it should be acknowledged as an adaptation (Littman 2001; Lauer & Riedmiller 2000).
- **(iii), "n arbitrary" with anonymous occupancy.** This needs the world to depend on teammates only through occupancy (true for MPP and StagHunt without catch) *and* the exploration condition above. The ε_k ≥ c·k^{−1/(nL)} condition is right in form, but makes the guarantee vacuous in practice for n ≥ 4. Say so.
- **Định lý 5(b).** HMM identifiability (Allman et al. 2009) holds for a *stationary* HMM. Under co-learning the teammate kinematics *within* the support are non-stationary. v3 admits this; I would demote 5(b) to a remark and keep 5(a), (c), (d).
- **The deviation bound under an F2 violation** (Q^TF − Q*_team ≤ γ/(1−γ)·EVPI(ν)) is plausible, but EVPI must be defined per step on x' and summed. This is a theory-reviewer item; I flag only that it is the formal version of F3's MPP issue and should be evaluated numerically for MPP's prey-blocking.

### F8. The equal-feature baselines are now natural, so they should be stated precisely. MAJOR (for acceptance) / high
In MPP-state, every baseline already observes teammate positions, so "equal features" holds by construction. The comparison is then purely about the operator, which is the paper's cleanest selling point. Required arms:
1. **Friend-Q / distributed Q on inferred teammate actions** (Δposition, with blocked moves as stay). This tests F2.
2. **I2Q** (official), **MMQ** (official), **BQL** (official neural), the three "next-state optimism" members.
3. **Hysteretic / lenient / expectile IQL** and **RDO** (upper CVaR of the return).
4. **DAC** with its own contexts and with c = x', and **RAC** / **HC-RAC**. These test the hindsight taxonomy (outcome context vs non-anticipative context).
5. **IQL** and **IQL + r_{t−1}**.
6. **TFQ ablations:** F vs max-all vs visible-only; inertia on or off; R_loc; clipped double-Q on or off; label x' vs full s' (TFQ → I2Q-style).

**Benchmark ladder:**
- (i) the tabular games above (deterministic, stochastic capture, lottery);
- (ii) **MPP-state, 2 predators**, P ∈ {0.3, 0.5, 1}: standard (native prey-move luck), plus capture probability q ∈ {0.6, 0.8}, plus a hare/lottery option;
- (iii) **MPP-state, 4 predators / 2 prey, 7×7** (QTRAN), for |F| = 125 and scaling;
- (iv) **StagHunt `capture_action=False`** with a time or collision cost, for 8 agents, partial view and the local projection;
- (v) no-harm checks: MPP-dac (where TFQ does not apply, so report fallback behaviour), LBF and SMAX one map each with x' = visible positions (F1 is violated there; show no harm or report the failure honestly).

**Kill conditions:**
- Friend-Q on inferred actions ties TFQ everywhere. The paper then becomes purely an analysis paper. That is acceptable only if the taxonomy experiments (iv in the table above) are strong.
- On MPP-state with luck, TFQ does not beat I2Q, MMQ, BQL and hysteretic by more than 2 SE.
- TFQ is more than 3% worse than IQL on standard MPP-state at P = 0.

---

## 3. Round-2 findings: fixed or not

| Round-2 finding | Status in v3 |
|---|---|
| F1 the DBN has no job | **Fixed** (removed from the method; kept only in the graded result) |
| F2 β ∈ (0, 1) useless | **Fixed** (dropped; Nhận xét 6) |
| F3 F vs max-all is not an operator property | **Fixed** (Nhận xét 7, an empirical hypothesis) |
| F4 B1 fails for binary z; approach phase not covered | **Fixed** (z = x', exact lumpability F1) |
| F5 B3 changes the problem class | **Fixed** (positional DTDE, no action observability) |
| F6 Pursuit over-commitment / equilibrium selection | **Mostly fixed**: Pursuit is excluded, z is occupancy (no binary count), inertia is added. The inertia implementation under function approximation is unspecified (F6) |
| F7 novelty | **Partly.** Repositioned as analysis plus fix; the Friend-Q delta is stated. **BQL not addressed** (F1); the effect ≅ action equivalence in MPP is not acknowledged (F2) |
| F8 minor items (n_min, min-of-heads, B2 in MPP, template slots) | Mostly fixed. The F2 violation in MPP is stated but not quantified |

---

## 4. To reach ≥ 6 the next version must:

1. **Engage BQL directly** (F1): add it to the §3 table and to the contributions, state the observability vs policy-coverage trade-off (ideally as a proposition), and include official BQL code in the experiments.
2. **Reframe TFQ as Friend-Q over effect classes** (F2). Make "Friend-Q on inferred actions" a baseline, and move the contribution weight onto the hindsight taxonomy and the I2Q/MMQ/RAC/DAC luck-bias analysis.
3. **State the F1 scope table** (F3). Commit to MPP-state (with its native prey-move luck, plus stochastic capture, plus a lottery) as the headline and StagHunt without the catch action (plus a time or collision cost) as the many-agent test. Quantify the F2 violation in MPP.
4. **Make the deep version concrete** (F4, F6): cap k_loc and |F|, use count-gated maxima over x'', specify the hypernetwork input layout, and give a function-approximation implementation of argmax inertia with an ablation.
5. **Fix the local-projection bound** to include transition coupling, or define x'_loc on the reach ring (F5).
6. **List the equal-feature baselines and kill conditions** exactly as in F8, and include the tabular ladder of §1 (with the BQL caveat) in the paper.

## To reach ≥ 7, additionally:

7. **A formal separation result.** A family of positional Markov games with outcome noise on which I2Q/MMQ (max over s'), hysteretic/lenient (TD optimism), RAC/DAC (outcome contexts) and BQL-neural have a suboptimality gap of at least c·EVPI(ω), while TFQ is optimal. Pair it with the matching deep result on MPP-state with luck.
8. **Empirical evidence that the taxonomy is predictive.** Make RAC/DAC/I2Q non-anticipative (condition on x' instead of the outcome or s') and show their luck bias disappears, within their own codebases.
9. **Scaling evidence** on 4-predator MPP and 8-agent StagHunt, showing that the local projection and the count-gated F keep overestimation bounded as |F| grows.
