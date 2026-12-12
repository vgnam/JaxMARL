# Review R1 (Reviewer M: method design and novelty), TEB-Q v1

*Reviewed: `loop/teb_q_v1.md`. Also read: `bcoq_proposal.md` and its three reviews, `00_context.md`, `ccrac_eval_and_improvement.md`, the CCQ-P debate (`README.md`, `merged.md`, the DAC text `dac.txt`), and the environment code (`lbf.py`, `stag_hunt.py`, `modified_predator_prey.py`). I ran no RL training. One tabular numpy check (two learners, about 20 s per configuration) is in `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\r1_M_twostage*.py`. In the DAC text I checked Eq. 10, the TD target with the realised c_{t+1} and a greedy max over actions, and Eq. 11, the max over all c at acting time, both word for word.*

**Score: 3 / 10 (reject). Confidence: 4 / 5.**

**One-line verdict.** This version fixes most of BCO-Q's correctness bugs. But the fix to the bootstrap (executed-policy bootstrap) together with optimism that appears only at acting time defeats itself in sequential coordination: in a two-stage "approach then catch" game TEB-Q does worse than IQL. The deep dynamic Bayesian network (DBN) has no job that a classifier, or the observed e_t, cannot do for the g_i that the proposal itself defines. And the method, as it stands, is an optimistic joint-action learner over a hand-coded teammate-action statistic.

---

## 0. What is good (keep it)

- **G1. A real fix of the semantics.** Anchoring the latent to a designer-defined, anonymous count z = g_i(s, a^{-i}) removes label switching, collapse and the "which teammate" problem in one move (BCO-Q's F4, F8, F9). The idea of optimism over the *teammate's engagement* and expectation over *the environment* is the right idea for the noise-robust RO problem. The tabular evidence from the last round (11.0 vs hysteretic 7.0 on fully stochastic climbing) supports it.
- **G2. Timing and gate fixed.** The method acts on the predictive b⁻_t. The MI gate κ and the "never worse than IQL" claim are both gone, and §5.5 says so honestly.
- **G3. Lemma 1 plus the impossibility/possibility pair (Theorems 3 and 4).** This is still the best part. "Hindsight on a latent state is unbiased, hindsight on an outcome is luck-biased" is a clean way to classify the context-MARL methods.
- **G4. Honest remarks.** The proposal states openly that the ε schedule acts as the leniency schedule.

---

## 1. Novelty table

| Component | Closest prior work | What already exists | What TEB-Q adds | Verdict |
|---|---|---|---|---|
| Q conditioned on own action and a statistic of teammates' actions, Q(τ, z, a) | **JAL**, Claus & Boutilier AAAI 1998 [k]; **Mean-Field Q**, Yang et al. ICML 2018 (Q(s, a, ā), where ā is the neighbours' mean action, an anonymous count statistic; verified) | Joint-action values over observed partner actions or anonymous neighbour-action statistics. MF-Q acts on the previous ā and bootstraps through the policy | z is not observed directly but inferred from own obs through ψ_i, and it is task-filtered by g_i (only engagement in *my* coordination) | **Incremental.** Must cite MF-Q and JAL and position against them; "MF-Q with an inferred, hand-filtered ā" is the obvious reviewer reading |
| Predictor b⁻(z) of the teammate's current action, used to weight Q(·, z, ·) | JAL's empirical frequencies; fictitious play; opponent modelling (DRON, He et al. ICML 2016 [k]); **Zhai et al. IJCAI 2023** (per-step belief over others' current policies, actions observable) | Belief-weighted expected joint-action value | Learned through a DBN instead of counts or a classifier | **Not new** |
| Interpolating mean and max over partner actions | **FMQ**, Kapetanakis & Kudenko 2002 [k] (frequency-weighted max); distributed Q, Lauer & Riedmiller 2000; lenient and hysteretic Q; **BQL** (arXiv 2302.01188); **MMQ** (arXiv 2411.11099, verified); optimism as risk-seeking (arXiv 2509.24047) | Mean-to-max interpolations indexed by outcomes or partner actions | Indexed by a semantic, evidence-supported z set | **Same family**; the credible set is a relative-likelihood truncation |
| Max over contexts to escape RO | **DAC** (2509.15519, Eq. 11, max over all c); **RAC** | Max-all over learned contexts | Support- or credible-restricted max over a semantic z | The δ limit (β = 1, δ = 0) is "DAC with a hand-designed context". **Incremental** |
| Sticky HMM or DBN over a within-episode latent with forward–backward training | **Ren et al. ICLR 2022** (sticky HDP-HMM context); HM-MDP [k]; **Deep BPR+** NeurIPS 2018; MeLIBA [k]; HBA and PLASTIC (ad hoc teamwork) [k] | Filtered latent context or partner type | The emission is pinned by g_i | **Not new**, and not needed here (F3) |
| Hindsight-latent soft labels (Lemma 1) | EM soft labels [k]; Baisero & Amato AAMAS 2022 (asymmetric, unbiased bootstrap) [k]; RAC's outcome hindsight | Known in pieces | The "state vs outcome hindsight" taxonomy for context-MARL | **Small but real conceptual contribution** |
| Twin-games impossibility plus attributable-evidence possibility | Wei & Luke JMLR 2016 and Palmer et al. 2018 (LMRL2, "stochasticity vs miscoordination" dilemma, informal) [k]; arXiv 1809.05096 | The dilemma is known empirically | A formal necessity/sufficiency pair | **The most novel element.** It makes "context is necessary" a theorem rather than a slogan |

**Net novelty.** Low to moderate. Only the necessity pair and the latent-vs-outcome taxonomy are new. The method itself is optimistic JAL / MF-Q over a hand-coded statistic, plus an opponent model, plus a DAC-style max restricted to a support set.

---

## 2. Findings

### F1. Optimism only at acting time plus the executed-policy bootstrap defeats itself in sequential coordination. FATAL (as specified) / confidence high
- **The structural problem.**
  - In §3.2 the target is y(z) = r + γ Σ_{z'} T(z'|z, ·) Q̄(τ', z', a*), with a* = argmax Q_act. So every Q(·, z, ·) is the *value of the executed optimistic policy*, averaged over the teammate's future engagement (Mệnh đề 2(b) says exactly this).
  - Optimism therefore never enters the values. It changes only which action is taken.
  - When the optimistic action fails (the teammate is not yet coordinated), the failure is propagated faithfully to the upstream states. The agent learns to *avoid the states in which it would act optimistically*.
  - Theorem 4 hides this because a repeated matrix game has no upstream states.
- **Tabular check** (`r1_M_twostage*.py`; 100 seeds; two co-learners; shared linear ε from 1 to 0.05).
  - Game: stage 1 is W (wander, +2.5 each, so 5 for the team) or A (approach). Stage 2 is C (catch) or S (stay), and C counts only if adjacent. Two catchers pay 11, one pays −30.
  - z₁ = "the mate approached" and z₂ = "the mate catches". Both are observed exactly, which is the case most favourable to TEB-Q.

  | arm | greedy return (opt 11) | +reward noise ±10 | fast ε (20% of training) |
  |---|---|---|---|
  | IQL | 9.38 | 8.84 | 8.24 |
  | hysteretic | 11.00 | 11.00 | 10.52 |
  | **TEB-Q as specified** (β = 1, δ = 0.2, executed bootstrap) | **5.00** (0% optimal) | **5.00** | **5.00** |
  | TEB-Q, δ = 0 / β = 0.5 / δ = 0.5 / ε_end = 0.2 / 4× episodes | 5.0–5.5 | | |
  | TEB-Q β = 0 (belief-mean, should equal IQL) | 8.96 | 8.00 | 6.26 |
  | same acting, **per-z greedy bootstrap** (the "QMDP" one the proposal removes) | **11.00** | 10.70 | 8.96 |
  | **TEB-Q with evidence-bounded optimism inside the bootstrap** (V' = max_a Q_act(τ', a)) | **11.00** | **11.00** | **11.00** |

  Optimistic acting with an honest bootstrap is *worse than IQL*. A second effect makes this worse: the credible max is also optimistic for the *safe* action ("assume the mate does not wander in and miscatch"), so W looks as good as possible.
- **Consequence for the framing.** M3(ii) calls the per-context greedy ("QMDP") bootstrap a defect of RAC and DAC. In sequential RO it is the *mechanism* by which context optimism propagates through time. The predecessor review was right that the β = 0 arm must equal IQL. Applying the executed bootstrap to the optimistic arm too was the wrong generalisation.
- **Fix.** Separate the two kinds of optimism:
  - Put the evidence-bounded optimism into the target: y(z) = r + γ[(1−β) Σ_{z'} T Q̄(τ', z', a*) + β max_{z' ∈ C_δ(T(·|z))} Q̄(τ', z', a*)], with a* = argmax Q_act. β = 0 then still gives IQL (Mệnh đề 2(b) survives).
  - State the fixed point: distributed-Q over the *feasible* teammate engagements, with expectation over ω. Lemma 1 still removes the luck from it.
  - Re-prove Theorem 4 for a finite-horizon commitment game, not only a repeated stage game.
  - Keep the true "clairvoyance" objection only for the *environment* part of the information, which A1 already separates from z.

### F2. z is a per-step teammate *action*, so A2 ("sticky Markov") is mis-specified; the DBN models an action predictor. MAJOR / high
- All three concrete g_i in §2 count teammates *pressing catch or LOAD at step t*. Under ε-greedy co-learning that is the teammate's greedy action plus i.i.d. noise. It has no persistence of its own beyond what o_t already explains. The BCO-Q review found the same thing (§4 there).
- T_ψ(z_t | z_{t−1}, u_t, o_t) is in practice a classifier of the teammate's action given i's observation. The "sticky, diagonally dominant" structure is a prior that the data will contradict. Under mis-specification, Lemma 1's labels γ_t are no longer the true posterior on the steps where z is not revealed (F4), and that is where the smoother matters.
- **Fix.** Either (a) define the latent as a genuine teammate *state* (relative position or target, with known kinematics), so that A2 holds by construction and z = g(state, action) is derived; or (b) drop the stickiness claims and call it what it is, a learned teammate-action predictor.

### F3. The DBN is not needed for the g_i that the proposal defines (Mệnh đề 6's scenario never occurs). MAJOR / high
Geometry from the code:
- **Pursuit** (`agent_obs = (2, 2)`): the window is 5×5.
- **LBF** (`sight = 2`): the clipped window is 5×5.

z ≥ 1 requires a teammate orthogonally adjacent to a target that is itself orthogonally adjacent to i, i.e. at Chebyshev distance ≤ 2. **So whenever z ≥ 1 is possible, the teammate is in view.** The case "the teammate leaves view and the label is revealed later" (Mệnh đề 6) cannot happen for these g_i. What does happen is:

| Env | When z is revealed | When it is not | Is it ever revealed later? |
|---|---|---|---|
| MPP `state` | always, from o_{t+1} positions | never | n/a: the smoother is the identity |
| MPP `dac` | always, from r_t given own o_{t+1} (r is a noise-free function of positions) | never, **but the proposal bans reward from e**, so e ≡ ∅ | n/a |
| Pursuit | a_i = catch: success means the stag vanishes and i freezes (z ≥ 1), failure means z = 0. If a_i ≠ catch, z ≥ 2 shows as a capture | a_i ≠ catch and z = 1: the lone catch shows only as −2 in the *map-wide* team reward, so it looks like stay | **no**: a failed catch leaves no trace |
| LBF (force_coop) | a_i = LOAD: food vanishes iff l_i + z ≥ food level (only the threshold indicator is revealed) | a_i ≠ LOAD: LOAD looks like NONE, nothing is revealed | **no** |

So either e reveals z at t+1 (a one-step classifier p(z_t | h_t), trained with cross-entropy, gives b⁻ and is calibrated in-distribution), or z is never revealed. In the second case forward–backward fills the label from the (mis-specified, F2) transition prior, which is *model extrapolation, not hindsight*.

**The one legitimate argument for a generative model** is missing-not-at-random labels (A3 allows p(∅ | z)). A discriminative classifier trained only on revealed steps is biased under MNAR. But the MNAR here is *action-dependent* (revealed iff I catch or load). That is a selection effect handled by conditioning the classifier on a_t, not something that needs a DBN.

**Fix.** Either show an environment and a g where z_t is hidden at t and revealed later (e.g. MPP-dac with the teammate's *position* as the latent, inferred from reward residuals), and ablate DBN vs GRU classifier vs observed-z-only; or remove the DBN from the contribution.

### F4. A3 ("teammate in view ⇒ deterministic emission") is false in LBF and Pursuit. MAJOR / high
As the table shows, the emission depends on own action. With teammates in view, catch looks like stay and LOAD looks like NONE unless the coordinated outcome happens. This is partial monitoring.
- It also means the z-conditional heads for non-coordinating actions are trained on prior-filled labels.
- The "evidence excludes engagement" case of Mệnh đề 5 can be certified only from *position* evidence (no teammate near the target), never from action evidence.

**Fix.** Restate A3 as action-dependent identifiability. Make g binary where only a threshold is identifiable (LBF: 1{teammates' adjacent loading level ≥ f − l_i}; Pursuit: z capped at 1, since two catchers suffice).

### F5. Mệnh đề 5 is about *support*, not credibility, and the ε_δ condition pushes δ toward 0. MAJOR / high
- **Where evidence actually excludes engagement.** The states in which TEB-Q beats max-all are those where no teammate can be adjacent to the target after one move. That is a deterministic function of o_t in Pursuit, LBF and MPP-state, so b⁻(z ≥ 1) = 0 there and *any* δ > 0, or a hard feasibility mask, excludes it.
- **What δ > 0 costs.** Beyond the support, δ > 0 only removes optimism when the teammate *is* feasible but its predicted engagement is rare. That is exactly the RO situation:
  - with |A| = 6 (Pursuit) and δ = 0.2, ε_δ = δ|A|/(1 + δ(|A|−1)) = 0.6, so the optimism window closes after the very first part of the ε decay;
  - keeping a non-greedy teammate credible at ε = 0.05 needs δ ≲ 0.009.
- **Fix.** Use the support (δ → 0⁺ or a feasibility mask) as the default and present Mệnh đề 5 as "support-restricted vs unrestricted max". Keep δ > 0 only if some result shows it helps. In both my sims and the BCO-Q sims it never did.

### F6. Is g_i legitimate under DTDE? Yes for information, questionable for generality and fairness. MAJOR / high
- **Information.** Legitimate. z is a latent defined on (s, a^{-i}) and is never observed by the agent. Training and acting use only ψ_i(o_t, a_t, o_{t+1}), which is local. It is not privileged information and not reward shaping, since the rewards are untouched.
- **Knowledge.** But it *is* privileged task knowledge. g_i and ψ_i encode the capture rule ("≥ 2 adjacent catchers"), the target definition ("the food or stag I am adjacent to") and the success signature. In effect the designer hands each agent a hand-coded teammate-action detector and tells the optimism operator *which* teammate behaviour to be lenient about. In Pursuit and LBF this reduces to "lenient on catch/LOAD when a teammate is adjacent, otherwise not": a hand-coded leniency mask.
- **What reviewers will ask.**
  - (a) Do the baselines get the same feature? IQL, hysteretic and DAC all receive e_{t−1} as input, and a "hysteretic gated by e" arm applies leniency only on transitions where e is consistent with teammate-caused failure.
  - (b) Can one generic template cover all tasks? For example "teammates adjacent to the object my interaction action targets, times the outcome of my interaction".
  - (c) Does a *learned* z (DAC's VAE, CORRO, TF-CCRAC) with the same operator match it? If not, the semantic anchor is the contribution, and the paper should say so.
- **Fix.** State g as a domain prior. Give one template. Run baselines with equal features. Ablate learned vs hand z.

### F7. Banning reward from e discards the best-identified case. MINOR–MAJOR / high
In MPP the team reward is a *deterministic* function of post-move positions, and the only randomness (the prey's move) is visible in o_{t+1}. Excluding reward makes MPP-dac unidentifiable by fiat (§5.3), although z is exactly identified from r_t there (BCO-Q review §3).

The right rule is "use the reward *residual* given own transition and visible events, if it is free of ω". In Pursuit that residual is *not* free of ω, because of map-wide events, so the rule must be stated per task.

### F8. Function-approximation and stability issues not addressed. MINOR–MAJOR / medium
- **(a) Winner's curse.** The z ≥ 1 heads, the ones the optimism uses, get the fewest labelled samples (BCO-Q F7 / CC-RAC audit F10). Double-Q over *actions* does not fix selection over z. An ensemble or lower-bound estimate inside the max, or a count threshold, is needed.
- **(b) No contraction.** With β > 0 the operator Q ↦ r + γ Σ T Q(·, z', argmax Q_act(Q)) evaluates a policy that is greedy with respect to a *different* functional. It is not a contraction in general, so Mệnh đề 2(a)'s contraction claim holds only for a frozen π. Chattering is possible, as with any greedy-in-one, bootstrap-in-another scheme.
- **(c) Pursuit-specific.** After a successful capture, i is frozen and sees zeros, so e and T must be masked for frozen steps.
- **(d) A1 is mildly violated in all three environments.** Movement-resolution order and prey moves block predators, so z depends on ω.

### F9. Cost. LOW / high
Forward–backward over |Z| ≤ 3 is negligible. The twin hypernetwork head adds roughly ×|Z| to head cost, and vmapping over 8 Pursuit agents is fine. The cost is not the concern; the unnecessary moving parts (T_ψ, p_ψ, the smoother, the ψ learning rate) are, because each one needs an ablation.

---

## 3. Can g_i be defined concretely? (from the code)

| Env | Concrete g_i | Concrete ψ_i | RO present? | Environment noise in the coordination outcome? |
|---|---|---|---|---|
| **MPP state** (2 predators, 1 prey) | 1{teammate orthogonally adjacent to the prey after the moves at t} | Exact from o_{t+1} positions | Yes, P ≥ 0.3 | **No** (only prey-move blocking) |
| **MPP dac** | same | Exact from r_t (+1 / −P / 0) given own o_{t+1}, *if reward is allowed* | Yes | No |
| **Pursuit** (8 agents, 8 stags, 5×5 view, catch, −2) | target = the stag adjacent to i (a tie rule is needed if there are several); z = 1{≥ 1 other free agent adjacent to it plays catch} | a_i = catch: exact. Otherwise only z-induced *captures* are visible | Yes, p ≤ −1 (IQL 0, HC-RAC 35.8) | **No** in the capture rule (deterministic). The "luck" is map-wide events in the team reward |
| **LBF** 10x10-3p-3f (force_coop, penalty 0) | target = the adjacent food; z = 1{Σ levels of adjacent loading teammates ≥ f − l_i} | a_i = LOAD: exact threshold. Otherwise ∅ | Mild (failed loads are free) | **No** |

**Conclusion.** g_i *can* be defined. But on none of the standard benchmarks is there environment noise in the coordination outcome, which is the condition M1 and Theorems 3 and 4 need for TEB-Q to beat context-free optimism. There, hysteretic or lenient Q is the expected tie.

---

## 4. BCO-Q issues: fixed or not

| BCO-Q issue | Status in TEB-Q v1 |
|---|---|
| F1 QMDP bootstrap | Fixed for β = 0, **but over-corrected** (F1 here) |
| F2 timing | **Fixed** (predictive b⁻) |
| F3 learned prior / escape condition | Partly. No episode-level prior any more, but the ε_δ window remains and is narrow for |A| = 6 (F5) |
| F4 collapse from an h-conditioned emission | **Fixed** (anchored emission, no h) |
| F5 κ gate on luck | **Fixed** (removed; no safety claim) |
| F6 hindsight leakage under mis-specification | **Not fixed.** On unrevealed steps the labels come from a mis-specified prior (F2, F3) |
| F7 per-head data and winner's curse | **Not addressed** (F8a) |
| F8 label switching | **Fixed** |
| F9 anonymous multiple teammates | **Fixed** conceptually (count z) |
| "The belief/credible set adds nothing" (simulations) | **Not fixed.** Mệnh đề 5 is a support effect (F5), Mệnh đề 6 does not apply (F3) |
| No benchmark meeting (a)–(e) | **Not fixed.** Still no environment with noise in coordination outcomes |
| Novelty ≈ DAC + HMM | Now ≈ optimistic JAL / MF-Q + an opponent model + a support-restricted DAC max with a hand-coded z. Still incremental |

---

## 5. Killer baselines (simplest first) and what kills the paper

1. **Observed-z optimistic JAL, no DBN.** Q(τ, z, a) trained only on steps where e reveals z, b⁻ from a GRU classifier head (or a hard feasibility mask), and the evidence-bounded bootstrap. If it ties, the DBN is not a contribution.
2. **IQL / hysteretic / lenient with e_{t−1} (+ r_{t−1}) as input**, plus **e-gated hysteretic** (negative-TD leniency only on transitions whose e says a teammate was adjacent). These give context-free optimism the same hand feature.
3. **DAC** with its own learned contexts, and **DAC with z = g_i** (β = 1, δ = 0), the proposal's own limit. This isolates the support restriction.
4. **MF-Q** with ā = z (the previous z for acting).
5. **RDO** (upper-CVaR of the return at acting time), **BQL**, **MMQ**, **FMQ**, **I2Q**, **RAC**, **HC-RAC** (35.8 on Pursuit p = −1), and plain IQL.
6. **Ablations:** executed vs evidence-bounded-optimistic bootstrap; support vs δ > 0; DBN vs classifier vs observed only; learned z vs hand g; reward allowed in ψ (MPP-dac).

**Results that kill the paper:**
- Baseline 1 or 2 within 2 SE of TEB-Q.
- On the standard deterministic-coordination tasks, hysteretic or lenient with e input ties.
- TEB-Q as specified falls below IQL on sequential RO tasks. This is what F1 predicts for MPP and Pursuit.
- δ > 0 never beats the support max.

---

## 6. What benchmark the claims need

The claims need all of the following in one environment:
- (i) **sequential RO with commitment**, not only a stage game;
- (ii) **zero-mean environment noise in the coordination outcome itself**, e.g. a capture or load that succeeds with probability q < 1 even with enough catchers, plus noisy payoffs, so that hysteretic, lenient and RDO chase luck;
- (iii) z identifiable from local evidence, ideally **delayed or partly hidden**, so that a filter has a job.

Concrete, small changes to the existing code:
- **MPP-state or MPP-dac with stochastic capture** (q ∈ {0.5, 0.8}) at P ∈ {0.5, 1};
- **Pursuit with stochastic capture** (and `observe_walls`);
- **LBF force_coop with `penalty` > 0 and a stochastic load success**.

Standard MPP, Pursuit and LBF serve only as no-harm checks. The tabular ladder (repeated fully stochastic climbing plus the two-stage commitment game above, with and without outcome noise) should come first.

---

## 7. To reach a score ≥ 6, the next version must:

1. **Move the evidence-bounded optimism into the bootstrap** (F1). Characterise the fixed point (distributed-Q over feasible engagements, expectation over ω), keep β = 0 ≡ IQL, and prove Theorem 4 for a multi-stage commitment game. Rewrite M3(ii): per-context-greedy optimism over the teammate is intended, clairvoyance over the environment is not.
2. **Either give the DBN a job or drop it** (F2, F3). Use a latent that is a teammate *state* that is hidden at t and revealed later (e.g. teammate position in MPP-dac), and commit to the DBN vs classifier vs observed-z ablation.
3. **Specify g_i and ψ_i per environment** as in §3, with action-dependent identifiability (fix A3), binary thresholds where only those are identified, and a principled rule for when the reward residual may enter ψ (F4, F7).
4. **Defend the hand-designed z** (F6): one generic template across tasks, equal features for all baselines (IQL, hysteretic, DAC + e input), and a learned-z control.
5. **Replace the credible set by support restriction**, or show a case where δ > 0 helps. State ε_δ for |A| = 6 explicitly (F5).
6. **Reposition the novelty** against JAL, MF-Q, FMQ, DAC, Zhai et al., Deep BPR+ and Ren et al. Lead with the necessity pair (Theorem 3 and the corrected Theorem 4) and the latent-vs-outcome hindsight lemma.
7. **Commit to a benchmark with noise in coordination outcomes** (§6), since none of the standard tasks has it.
8. **Handle selection over rarely labelled z heads** (ensemble or lower-bound max, or a count threshold) and mask frozen agents (F8).
