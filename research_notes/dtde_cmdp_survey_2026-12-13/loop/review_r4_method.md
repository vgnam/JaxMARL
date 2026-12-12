# Review R4 (final; Reviewer M: method design and novelty), v4 "Which variable should optimism range over?" (TFQ)

*Reviewed: `loop/teb_q_v4.md`, against `review_r3_method.md`. BQL was checked against the paper text (arXiv 2302.01188 HTML: operator Eq. 6, simplified Eqs. 7–8, the tabular epoch scheme, the neural λ-update, and the stochastic-environment claim). MPP move resolution was re-checked in `modified_predator_prey.py`. I ran no RL training. New tabular checks (seconds each), all in `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\`:*
- *`r4_M_conv.py` and `r4_M_conv_hare0.py`: symmetric two-stag positional hunt, testing the lexicographic configuration convention;*
- *`r4_M_gate.py` and `r4_M_gate2.py`: the absolute count gate;*
- *`r4_M_dbg.py`: diagnostics.*

**Score: 6 / 10 (weak accept, as a research plan whose experiments come out as predicted). Confidence: 3 / 5.**

**Verdict.** **Acceptable: ≥ 6 and no fatal issue.** v4 is now a coherent analysis paper with a minimal fix:
- a three-way taxonomy of optimism bias (EVPI / support premium / expectile);
- a constructive separation theorem covering the whole DTDE optimism family (hysteretic, lenient, I2Q/MMQ, RAC/DAC teachers, BQL-neural, and by the same argument RDO);
- an honest positioning of TFQ as Friend-Q over effect classes, with Friend-Q-on-inferred-actions as a kill condition.

Two parts are weaker than claimed, and both are fixable:
- **The lexicographic convention** (Mệnh đề 5) is fragile under estimation noise. In my check it *hurts* when a suboptimal configuration ranks lexicographically before the optimum.
- **Mệnh đề 7 is fair to BQL's theory, but understates BQL-neural in co-learning** (teammate drift does segment the data), and the Định lý 6(c) proof does not literally model BQL-neural.

The acceptance rests on the experiments in §7 coming out as the tabular evidence predicts. That evidence is currently the only empirical support.

---

## 1. Novelty and positioning (now credible)

- **Versus Friend-Q.** Correctly framed. For n = 2 in MPP-D, TFQ is Friend-Q on inferred actions. The genuine deltas are many-to-one effects (collisions), anonymous occupancy, and Định lý 4(iv). Making "Friend-Q on inferred actions within 2 SE" an explicit kill condition for the *method* claim, while the analysis stands on its own, is the right call.
- **Versus BQL.** The table row and Mệnh đề 7 fix the round-3 omission. "Identification by labelling (TFQ) vs by policy segmentation (BQL)" is the right axis.
- **Versus I2Q / MMQ / RAC / DAC / hysteretic.** The taxonomy places each operator in exactly one bias class. For the community this is the paper's main value: it explains *why* the RAC/DAC/I2Q line breaks under outcome noise, and it predicts a fix that can be tested in their own codebases (§7).
- **Overall.** Novelty is moderate. The theory is simple (constructive two-point games, Friend-Q-style convergence), but the question and the classification are new and timely for this literature, given RAC (NeurIPS 2025), DAC (2025), BQL (UAI 2025) and MMQ (2024). ICML reviewers will judge it largely on the §7 experiments, especially the "taxonomy is predictive" test.

---

## 2. Findings

### F1. Is Mệnh đề 7 a fair characterisation of BQL? Mostly yes for the theory, too strong for practice. MAJOR / high
- **7(a) is accurate for BQL's tabular theory.** The paper's tabular scheme splits training into epochs in which each agent follows a random *deterministic* exploration policy, with one buffer per epoch. Under a *stationary* ε-greedy teammate the identifiable set of transition laws is the single mixture, so the max over 𝒫 collapses.
- **But in co-learning the teammate is not stationary.** BQL's neural version explicitly treats the non-stationary buffer as a necessary part of the method. Teammate drift across training does provide a (soft) segmentation, and the asymmetric λ-pull keeps the best of the drifting mixtures.
- **Fix to 7(a).** Restate as: "with stationary teammates, BQL ≡ IQL; with drifting teammates, BQL's optimism ranges over the history of mixture values, which mixes teammate drift and estimation noise." This keeps the labelling-vs-segmentation contrast without overstating it.
- **7(b) / Định lý 6(c) for BQL-neural.**
  - BQL-neural's λ-asymmetry acts on Q̄^e, a *regressed mean* of sample targets, not on raw outcomes. So its luck bias is an expectile of the *sampling fluctuation* of a mean estimate, with scale ∝ σ_outcome · √(α/(2−α)) (or σ/√B for batch size B), not e_τ of the outcome law itself.
  - The qualitative separation still holds: the bias grows linearly in the outcome spread at fixed α and B. My tabular "neural-style BQL" falls into the lottery trap (r3: 9.2–9.6 vs 11.2).
  - The two-point expectile proof of 6(c) does not literally apply, so add a one-line lemma for the mean-tracker case.
  - Also add **RDO / upper-CVaR**: with m fixed and p → 0, choosing K large drives CVaR⁺_α to ∞. It belongs to (b3) and 6(c) covers it.

### F2. The lexicographic configuration convention (Mệnh đề 5) is fragile under estimation noise and can be harmful. MAJOR / high (sim) / medium (deep)

**Test** (symmetric two-stag positional hunt; optima (L,L) and (R,R) then (adj,adj); 100 seeds). Values are the exact expected greedy return (opt 11.2), with P(opt) in parentheses. "eval noise" adds independent per-agent N(0, σ²) to the learned Q, as a proxy for function-approximation error.

| config | argmax | conv η = .25 | conv η = 1 | conv η = 3 | argmax, σ = .5 | conv η = 1, σ = .5 |
|---|---|---|---|---|---|---|
| optimum is the lexicographic minimum, q = .8 + lottery | 11.02 (.94) | 11.17 | 11.20 (1.0) | 11.20 | 10.60 (.92) | 10.86 (.97) |
| **hare (suboptimal) ranked first**, q = .8 + lottery | **10.98 (.93)** | 10.88 (.90) | **9.90 (.59)** | **8.85 (.26)** | 10.59 (.90) | 8.98 (.58) |
| hare first, q = 1, no lottery | 11.20 | 11.20 | 11.20 | 11.17 | 5.94 (.53) | 9.97 (.89) |

What the table shows:
- **Plain co-learning breaks the symmetry by itself.** Both agents learn from the same joint episodes, so argmax coordinates in 93–100% of seeds without any convention.
- **The convention helps only against independent per-agent noise when there is no outcome noise** (5.94 → 9.97).
- **With outcome noise it hurts in proportion to η** as soon as a suboptimal configuration sits lexicographically before the optimum (10.98 → 9.90 → 8.85). The reason: with noisy Q, η must exceed the estimation error for the agents' near-optimal sets O_η to agree, but then O_η contains suboptimal configurations whose *label order* decides the choice. Mệnh đề 5 needs sup|Q − Q^TF| < η/2 < Δ/4, and during deep training this holds nowhere.
- **Fix.**
  - Apply the convention only *among configurations whose values are statistically tied*, e.g. confidence intervals from the two heads overlapping, with η_t → 0.
  - Or apply it only to configurations of equal *structural* type: symmetric optima related by a symmetry of s.
  - Default to argmax, keep the convention as an ablation, and report miscoordination at symmetric states (§7 already lists this metric).
  - State in Mệnh đề 5 that it is an asymptotic statement and that finite-sample use can bias selection.

### F3. Count gate: harmless in tabular form, but under-specified for deep use. MINOR–MAJOR / medium
- **Tabular.** With a long high-ε phase the absolute gate (n_min ∈ {10, 30, 100}) changed nothing: positional game 11.20 / 10.75–10.91 (q = .8 + lottery) / 11.20 at 12k episodes; symmetric game 10.98–11.07.
- **Deep.** Two issues:
  - (a) **The fallback when G(o) is empty, or when some action has no gated x'', is unspecified.** It matters: excluding an action altogether is pessimistic.
  - (b) **Pseudo-counts over (o, a, x'') from a density model are noisy, and coordination configurations are rare.** My diagnostics (`r4_M_dbg.py`, q = .6) show the coordinated (a, x'') pair visited only ≈ 9 times per agent in 6k episodes. Its value is biased toward the initialisation (6.6 vs 11.2) and every TFQ variant failed (8.0, safe option). That is the (ε/|A|)^k exploration starvation noted in §5.3. A gate with n_min ≈ 30 would exclude exactly that pair.
- **Fix.**
  - Specify the fallback (use the ungated max, or the clipped double-Q value, for pairs below n_min, not exclusion).
  - In MPP the state space is small (≈ 25³), so use exact counts there and hashed counts (SimHash) only for StagHunt.
  - Report N(o, a, x'') for the coordinated configurations over training.

### F4. Định lý 6 is correct in spirit; tighten its scope. MINOR / medium
- **(a) and (d) need care.** They are stated "with fixed ε > 0 or GLIE". With fixed ε, TFQ's greedy policy is optimal, but the *executed* return is not. With GLIE, (d)'s IQL characterisation (a teammate-ε average) vanishes as ε → 0, and IQL's RO is then a statement about its learning dynamics, not about the fixed point. State 6(d) as "IQL converges to the RO equilibrium from the ε-phase", or drop it: (b) and (c) carry the separation.
- **(b) and (c) are the core** and are fine. Include RDO in (c) (F1).
- **The tabular numbers cited in §4.6** come from reviewer simulations. Reproduce them in the paper's own code with the same table.

### F5. Benchmark realism and the "constructed to win" objection. MAJOR (for reception) / medium
- **The headline needs environment modifications:** MPP-D (moves into the prey's cell are blocked), capture probability q < 1, and a lottery entity. ICML reviewers will push on this.
- **Mitigations already in v4:** standard MPP-state has a *native* luck source (the prey's random move happens inside the step, before adjacency is counted), §7 plans to report the F2-violation rate there, and RO-free / no-luck controls are included.
- **To make it convincing:**
  - (i) Lead with **unmodified MPP-state** results, P ∈ {0.5, 1}, *before* the modified variants.
  - (ii) Keep the modifications minimal and released, each one switched on separately.
  - (iii) Show a *dose-response* curve: the TFQ-minus-baseline gap as a function of outcome-noise magnitude (q, lottery spread), which is what Định lý 6 predicts.
  - (iv) Run the taxonomy-is-predictive test inside the RAC/DAC/I2Q codebases. That is what moves this from 6 to 7.

### F6. The equal-feature evaluation protocol is adequate. MINOR / high
§7 lists the right arms (Friend-Q on inferred actions, I2Q, MMQ and BQL with official code, hysteretic, lenient, expectile, RDO, DAC with c = x', RAC, HC-RAC, IQL), ablations, metrics and kill conditions. Two additions:
- **Sample efficiency must be a primary metric.** TFQ pays for unbiasedness in samples (r3: 84–88% vs 100% at 3× the data; here, failure at q = .6 within 6k episodes). Report the area under the curve, not only final return.
- **Seeds and statistics:** at least 8 seeds per cell with bootstrap CIs, and the 2-SE kill rule applied to pre-registered cells.

### F7. Remaining scope limits. Acknowledged, not penalised. MINOR
- F1 holds for positional tasks only.
- Mệnh đề 5 needs full observability.
- The x-hidden policy problem is open (Định lý 10(a)).
- The local projection has only a design bound (Mệnh đề 8; ε_P is measured).

These are honestly stated.

---

## 3. Round-3 findings: fixed or not

| Round-3 finding | Status in v4 |
|---|---|
| F1 BQL pre-empts luck-robustness | **Fixed** in positioning (table row, Mệnh đề 7, official code in baselines). 7(a)/(b) need the softening in F1 above |
| F2 TFQ ≅ Friend-Q on inferred actions | **Fixed** (reframed as effect-class Friend-Q; baseline and kill condition) |
| F3 F1 scope, F2 violation in MPP | **Fixed** (scope table, MPP-D, violation-rate metric). Benchmark-realism concerns remain (F5) |
| F4 scaling / overestimation over |F| | **Fixed in design** (k_loc ≤ 2, |F| ≤ 25, count gate, hypernet input layout, overestimation vs |G| metric). Gate fallback unspecified (F3) |
| F5 projection bound lacks transition coupling | **Fixed** (Mệnh đề 8, reach ring, ε_P measured) |
| F6 argmax inertia under function approximation | **Replaced** by the lexicographic convention, which is **fragile under noise** (F2) |
| F7 Định lý 4(iii), 5(b) overreach | **Fixed** ((iii) scoped; 5(b) demoted to a remark; Định lý 10 reorganised) |
| F8 equal-feature baselines and kill conditions | **Fixed** (§7) |
| ≥ 7: separation theorem | **Delivered** (Định lý 6). Tighten (d) and the BQL/RDO coverage (F1, F4) |
| ≥ 7: taxonomy predictive in their codebases | **Planned** (§7). Not yet evidenced |
| ≥ 7: scaling evidence | **Planned** (StagHunt 4/8 agents). Not yet evidenced |

---

## 4. Acceptability statement

**I consider v4 acceptable at the weak-accept level (6), with no fatal issue**, provided that:
- (i) the convention is demoted to an ablation or restricted to statistical ties (F2);
- (ii) Mệnh đề 7 and Định lý 6(c) are corrected for BQL-neural and extended to RDO (F1);
- (iii) the count-gate fallback is specified (F3);
- (iv) the experiments reproduce the tabular separation on unmodified MPP-state first, then on the modified variants with a noise dose-response (F5).

**To reach 7:** the taxonomy-is-predictive experiment (swap outcome contexts for x' inside RAC/DAC/I2Q and show the luck bias disappears), plus StagHunt scaling with bounded overestimation as |G| grows.
