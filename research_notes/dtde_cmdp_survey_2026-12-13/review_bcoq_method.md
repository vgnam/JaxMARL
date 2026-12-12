# Adversarial review: BCO-Q (Belief-Credible Optimistic Q-learning), method design and novelty

Reviewer stance: ICML 2027, area chair for MARL / ad hoc teamwork. Draft reviewed: `bcoq_proposal.md` (2026-12-14).
Also read: `00_context.md`, `ccrac_eval_and_improvement.md`, the CCQ-P debate (`cac_debate_2026-12-13/README.md`, `merged.md`, `dac.txt`), `lit_*.md`, the environment code (`jaxmarl/environments/{lbf,stag_hunt,modified_predator_prey}`), and `rac_rnn.py` / `ccrac_rnn.py` (branch `ccrac`).

Sources: web search this session confirmed Zhai et al. IJCAI 2023 (I read the PDF text), Ren et al. ICLR 2022, Deep BPR+ NeurIPS 2018, MMQ and Optimism-as-Risk-Seeking. The DAC limitation sentence was checked verbatim in `dac.txt`. Other citations are from my own knowledge and are marked [k]. No training runs. The numeric checks are in `C:\Users\user\AppData\Local\Temp\claude\s\786937070811\scratchpad\bcoq_checks.py` (pure numpy, under 1 s).

---

## TL;DR verdict

**Reject in its current form. Novelty is low to moderate; the design has two critical correctness problems and one critical problem of fit to the setting.**

1. **Proposition 1 is false as written, so the "falls back to IQL" safety net does not exist.** The per-mode TD target bootstraps with `argmax_{a'} Q(τ', c', a')`. Each mode head therefore values a future in which the agent *knows* the teammate's mode. The belief-mean of such heads is **QMDP** (Littman, Cassandra & Kaelbling, ICML 1995) [k], not IQL.
   - QMDP never pays to gather information. In the probe/wait game (§2, F1) the κ=0 arm "waits" whenever pR < (1−p)P. Exact Bayes, and a well-trained IQL-with-memory, "hunts".
   - So the gated fallback is *more* prone to relative overgeneralisation (RO) than IQL. It also re-imports RAC's value-of-perfect-information bias.
2. **The within-episode sticky "coop / other" teammate type does not exist in ε-greedy self-play.**
   - Within an episode a teammate's parameters are frozen. Its behaviour is a state-driven greedy policy plus i.i.d. ε noise.
   - The thing that makes coordination rare early in training is *cross-episode* drift, and the filter resets every episode, so it cannot see that drift.
   - That rarity reaches BCO-Q only through the learned initial prior π_ψ(c|h₀). Once the prior is learned, the "coop" mode drops out of the credible set unless δ < b₀(coop)/b₀(max) (§2, F3). This is the same escape condition α < w_min that sank CCQ-P.
3. **The emission is conditioned on the GRU history h_t, which invites exactly CCQ-P's collapse.**
   - h_t already summarises the teammate features of the past. With h-dependent switching ρ_ψ(h), nothing forces stickiness, and the likelihood is maximised by a c-invariant emission: the posterior-collapse pattern of VAEs with powerful decoders.
   - The predicted outcome is uniform belief, κ̂ ≈ 0, and the method reduces to QMDP-IQL.
4. **The parts that are new are a transplant, not an invention.**
   - A likelihood-ratio credible set with optimism inside it is UCRL/BOSS/Royall-style optimism applied to a per-step HMM teammate latent.
   - The HMM-teammate belief itself is HM-MDP, Ren et al. 2022, Deep BPR+, MeLIBA and Zhai et al. 2023 territory.
   - What is genuinely new is the **evidence-bounded interpolation between DAC's max-over-contexts and the belief mean, in value-based DTDE**. That is a one-line operator. It needs a correct value-learning backbone and a benchmark where the latent exists before it is a paper.
5. **The toy example argues against the method as stated.** Static credible-max averages 50.3, against 66.4 for belief-mean. The claimed benefit rests entirely on Proposition 4, which is an unproven conjecture.

**Salvageable core.** Recast the method as "**evidence-bounded DAC**":
- an h-free sticky HMM over a *teammate-attributable, per-step* engagement latent;
- a predictive (pre-action) belief;
- a bootstrap with the executed operator (Baisero & Amato-style), which makes Proposition 1 true;
- a fixed, not learned, flat initial prior;
- a crisp δ→0 ⇒ DAC reduction.

Demonstrate it where the twin-games lemma says context is necessary: RO plus environment noise plus a teammate that is observable. §6 gives the details.

---

## 1. Novelty table

| Component of BCO-Q | Closest prior work (venue / id) | What is already there | What BCO-Q adds | Verdict |
|---|---|---|---|---|
| Discrete latent "teammate mode" with a Markov switching prior, Bayes-filtered per step from own observations | **HM-MDP**, Choi, Yeung & Zhang 2000 (hidden-mode MDP) [k]; **I-POMDP**, Gmytrasiewicz & Doshi, JAIR 2005 [k]; **HBA**, Albrecht & Ramamoorthy AAMAS 2013 / Albrecht, Crandall & Ramamoorthy AIJ 2016 [k]; **PLASTIC**, Barrett, Rosenfeld, Kraus & Stone AIJ 2017 [k] | Belief over teammate types or modes, updated by Bayes from observed behaviour and used at decision time | Neural emission and learned switching inside a DTDE value learner | **Not new** as a concept |
| Detecting *switching* non-stationary partners online | **BPR+**, Hernandez-Leal et al. 2016 [k]; **Deep BPR+**, Zheng et al. NeurIPS 2018 (verified: a "rectified belief" from reward plus an opponent model); **DPN-BPR+**, Zheng et al. JAAMAS 2021, doi 10.1007/s10458-020-09480-9 (verified via search); **Bayes-ToMoP**, Yang et al. IJCAI 2019 [k] | Per-step or per-episode belief over a library of partner policies, with switch detection | No policy library; the modes are learned end to end | **Not new**; must be cited and contrasted |
| Sticky HMM over within-episode context switches in deep RL | **Ren, Sootla, Jafferjee, Shen, Wang & Bou-Ammar, "RL in Presence of Discrete Markovian Context Evolution", ICLR 2022, arXiv 2202.06557** (verified) | Sticky HDP-HMM, variational inference, online context inference used by the policy, spurious-context distillation | Multi-agent framing, teammate-centric emission, exact forward-backward instead of VI | **Closest single-agent prior for the belief module.** Section 2.1 is essentially Ren et al. with K fixed |
| Per-step belief about teammates' *current* policy in decentralized cooperative MARL | **Zhai, Peng, Su & Tian, "Dynamic Belief for Decentralized Multi-Agent Cooperative Learning", IJCAI 2023** (verified; PDF read) | Per-agent belief embedding of the others' current policies, conditioned on the policy and used at execution, meta-trained on the last few episodes | Zhai assumes others' **actions are observable** (their "action-observable setting"), uses IPPO, and has **no optimism**. BCO-Q is strictly DTDE, value-based and optimistic | Different setting, but reviewers will raise it. Cite it and state the observability difference |
| Belief over partner latents (permanent plus temporal) via deep Bayes-adaptive RL | **MeLIBA**, Zintgraf et al. 2021, arXiv 2101.03864 [k] (hierarchical latent: persistent plus within-interaction changing); **VariBAD**, ICLR 2020, arXiv 1910.08348; **ODITS**, Gu et al. ICLR 2022 [k] (teamwork-situation encoder updated online from local history); **LIAM**, NeurIPS 2021, arXiv 2006.09447 (needs teammate data during training); **GPL**, Rahman et al. ICML 2021 [k]; **BRDiv**, Rahman et al. AAMAS 2023, arXiv 2207.14138 [k] (teammate-diversity generation, an *evaluation* tool) | Ad hoc teamwork: fixed teammate *populations*, no co-learning | BCO-Q targets co-learning self-play | Setting differs; the belief machinery is not new |
| Value conditioned on a hindsight (smoothed) latent, then averaged over the belief | **QMDP** [k]; asymmetric / privileged critics (Pinto et al. 2018 [k]); **Baisero & Amato, "Unbiased Asymmetric RL under Partial Observability", AAMAS 2022, arXiv 2105.11674** [k]; **RAC** twin Q (NeurIPS 2025) | It is known that a state- or latent-conditioned value bootstrapped with a latent-conditioned greedy policy is *biased* for the history policy. Baisero & Amato give the fix: bootstrap with the history policy | Smoother-weighted per-mode TD | **Not new. As written it inherits the known QMDP bias** (F1) |
| Optimism restricted to a posterior credible set | **UCRL2**, Jaksch, Ortner & Auer JMLR 2010 [k] (optimism within a confidence set of models); **BOSS**, Asmuth et al. UAI 2009 [k] (max over posterior samples); **Bayes-UCB**, Kaufmann et al. AISTATS 2012 [k]; relative-likelihood (1/k) sets, Royall 1997 [k]; likelihood-ratio confidence sets for sequential decisions, Emmenegger, Mutný & Krause NeurIPS 2023 [k] | `C_δ = {c : b(c) ≥ δ b_max}` is a relative-likelihood (Royall) set under a uniform prior; optimism within it is textbook OFU | Applied to a teammate latent, with the stated goal of RO escape | **Not new as an operator**; new as an application |
| Optimism over contexts against RO in DTDE | **DAC**, Li, Bao & Gao, arXiv 2509.15519 (max over all c; fixed window k; verified that its limitations section names "adaptive sliding window" as future work); **RAC**, NeurIPS 2025 | Max over learned contexts | Evidence-bounded max (credible set) and an HMM filter in place of the window | **This is the one real delta.** It is an incremental extension of DAC that answers DAC's own stated limitation. Expect a "DAC + HMM" reviewer reaction |
| Context-free optimism / leniency in DTDE | Distributed Q (Lauer & Riedmiller ICML 2000); hysteretic (Matignon 2007; Omidshafiei, ICML 2017, arXiv 1703.06182); LDQN (arXiv 1707.04402); NUI-DDQN (arXiv 1809.05096); LQN (arXiv 1812.06319); **BQL**, Jiang & Lu, arXiv 2302.01188; **MMQ**, Zhu et al. TMLR 2024, arXiv 2411.11099; **Optimism as Risk-Seeking**, Zhang et al., arXiv 2509.24047; Rowland et al. 2021, TD vs return optimism | Mean-to-max interpolations: expectile, hysteresis, CVaR⁺, divergence-penalised sup | BCO-Q's κ-mix plus credible max is one more mean-to-max interpolation, indexed by a latent | Mandatory baselines (§5) |
| Latent modes for coordinated exploration | **MAVEN**, Mahajan et al. NeurIPS 2019, arXiv 1910.07483 (CTDE, committed shared latent) | Latent conditioning of Q | BCO-Q's latent is inferred, not committed | Cite to pre-empt the question |
| Prior attempt by the same group | **CCQ-P** (debate 2026-12-13): sticky partner HMM, per-mode heads, smoothed mode-consistent targets, upper CVaR over belief | Almost every BCO-Q component | h-conditioned emission, a credible set instead of CVaR, the κ gate, plain ε | BCO-Q ≈ CCQ-P v2. CVaR⁺_α(b) is the sup over reweightings with density ≤ 1/α; the credible max is the sup over Diracs on {b ≥ δ b_max}. They are the same family |

**Precisely what is new:**
- (i) The combination in *strictly* DTDE value-based learning: a per-agent sticky HMM teammate latent, plus smoother-weighted per-mode TD, plus a relative-likelihood credible-set max at acting time.
- (ii) The δ-interpolation between DAC (δ→0) and belief-mean, with a bound that the optimism shrinks with accumulated evidence (Propositions 2–3; correct but standard SPRT/OFU arguments).
- (iii) An MI gate κ as a self-diagnostic.

**What is not new:** the HMM belief, Bayes filtering of teammate modes, credible-set optimism, mode-conditioned (privileged) values, and mean/max mixing.

---

## 2. Design findings (severity / confidence)

### F1. Proposition 1 is false: the belief-mean of per-mode greedy heads is QMDP, not IQL. CRITICAL / high confidence
- **The issue.** In y_t(c) = r_t + γ Σ_{c'} ξ(c'|c) Q̄(τ', c', argmax_{a'} Q(τ', c', a')), the next action is chosen *per mode*. Each head therefore estimates the value of a policy that knows c' from t+1 onwards.
  - Hence Σ_c b(c) Q(τ, c, a) ≥ Q^{π_b}(τ, a): the QMDP upper bound, whose gap is the expected value of future mode information.
  - Tower-property reasoning needs Q(·, c, ·) to be the value of the *executed* history policy. That holds only if the bootstrap uses the agent's actual action rule at t+1 (Baisero & Amato 2022).
- **Numeric check** (`bcoq_checks.py` §1). Setup: a mode fixed per episode, coop with probability p. "hunt" reveals the mode (+1 if coop, −P otherwise); "wait" gives 0 and reveals nothing. γ=0.99, H=100.

  | p | P | exact Bayes (≈ IQL with memory) | QMDP = BCO-Q κ=0 arm |
  |---|---|---|---|
  | 0.1 | 0.3 | hunt (6.07 vs 5.97) | **wait** (6.07 vs 6.24) |
  | 0.3 | 1.0 | hunt (18.32 vs 18.03) | **wait** (18.32 vs 18.72) |
  | 0.5 | 1.0 | hunt (31.20 vs 30.70) | **wait** (tie 31.20) |

  QMDP waits iff pR < (1−p)P. That is the myopic RO criterion, while the Bayes agent probes. So "(1−κ) is exactly IQL" is wrong, and **the κ→0 safety fallback is more RO-prone than IQL.**
- **Why the toy hides it.** In §4 the teammate's action is revealed every step *regardless of own action*, so information is free and QMDP equals Bayes. In LBF, MPP and Pursuit, evidence about teammates depends on one's own action: you learn whether the teammate catches only if you go next to the prey. That is exactly the regime where QMDP fails.
- **Downstream.** Proposition 4's logic ("belief-mean undervalues coop, so the agent never tries it") is partly an artefact of this bias, not a property of IQL with memory.
- **Fix.** Bootstrap with the executed rule: a*_{t+1} = argmax_a Q_act(τ_{t+1}, a; b_{t+1|t}) and y_t(c) = r_t + γ Σ_{c'} ξ(c'|c) Q̄(τ', c', a*_{t+1}). Then Σ_c b Q(c) = Q^{π}(τ, a) for the optimistic behaviour policy itself. This is consistent at train and act time, and the optimism now enters the fixed point (good: that is what changes RO).

### F2. Causality bug: the "filter used at inference" needs x_t, which includes o_{t+1}, r_t and a_t. HIGH / high confidence
- b_t(c) ∝ p(x_t | c, h_t, a_t) · … cannot be computed before choosing a_t. Acting must use the one-step predictive b_{t|t−1} = Σ_{c'} T(c | c') b_{t−1}(c').
- DAC states this explicitly: the context "is available only when the current transition is finished", which is why DAC acts with a max.
- Consequences:
  - (a) Under fast switching (large ρ) the predictive belief is diffuse, so C_δ is nearly everything and BCO-Q behaves like DAC.
  - (b) Training weights γ_t(c) include x_t and future information that acting never has, so the train/act information sets differ by at least one step plus the future (see F6).
  - Propositions 2–3 must be restated for b_{t|t−1}.

### F3. Learned prior × relative credible set gives the CCQ-P escape condition again. CRITICAL / high confidence
- **Sticky within-episode types do not exist here.** Teammate parameters are fixed within an episode. Under ε-greedy, "coordinates this episode" versus "doesn't" is not a latent type that persists. What changes is (a) i.i.d. ε actions, which the proposal itself (§5.1) says create no sticky mode, and (b) the policy across training (cross-episode drift).
- **So the rarity sits in the prior.** The low frequency of coordination early in training, Proposition 4's premise, is a property of the *marginal* over episodes. It enters BCO-Q only through π_ψ(c | h₀), and the filter resets every episode.
- **The credible set then excludes coop.** With the learned prior the coop mode is in C_δ at t=0 iff δ ≤ b₀(coop)/b₀(max):

  | b₀(coop) | δ needed |
  |---|---|
  | 0.2 | ≤ 0.25 |
  | 0.1 | ≤ 0.11 |
  | 0.05 | ≤ 0.053 |

  (`bcoq_checks.py` §2.) With the proposal's δ=0.2, a coop mode seen in under 17% of segments is never credible, optimism never fires, and RO persists.
- **Why the toy works.** It hard-codes a 0.5/0.5 prior.
- **The δ trade-off.** Lowering δ means maxing over almost everything, which is DAC, and Proposition 3's "bounded per-episode cost" degrades as log(1/δ).
- **Self-defeat.** Evidence-shrinking optimism shuts off exactly when the teammate *is* non-cooperative, which is the situation RO is made of. Lenient and distributed Q work precisely by *ignoring* that evidence. Proposition 3 quantifies how fast BCO-Q stops trying, which is the opposite of what an RO fix needs, unless F3's prior issue is solved (fix: a fixed flat initial prior; §6).

### F4. Emission conditioned on h_t, plus h-dependent switching, leads to latent collapse (CCQ-P B2(i) reborn). CRITICAL / medium-high confidence
- **Mechanism.** h_t is a recurrent summary that already contains past teammate displacements, past rewards and so on. A sticky latent is valuable *only* as a summary of the past. If the emission sees h_t, maximum likelihood routes all predictability through h and makes p(x | c, h, a) invariant in c. This is the well-known collapse of latent-variable models with expressive conditioners [k: Bowman et al. 2016; Chen et al. 2017, "Variational Lossy Autoencoder"].
- **The Dirichlet prior does not help.** It acts on mode *usage*. Uniform usage with identical emissions satisfies it perfectly, and the belief equals the prior: precisely B2(i).
- **The h-dependent switch removes stickiness.** T_ψ = (1 − ρ(h)) I + ρ(h) π(c | h) can set ρ → 1 and π(c | h) = f(h), turning c_t into a deterministic function of h_t with no memory of its own. Stickiness, on which Propositions 3, 5 and 6 rely, is not enforced by anything.
- **SCQ Lemma 2 does not address this.** Invariance of the local kernel to one's own policy says nothing about the decomposition between c and h. The SCQ review already noted that Proposition 10 there is wrong for the same reason.
- **Fix.** Make the emission h-free: p(x_t | c, o_t, a_t, env-part of o_{t+1}), with ρ fixed or bounded below 1 and independent of h (or dependent only on observable discrete events such as "food eaten" or "prey captured").

### F5. κ = Î(c; x)/log K is the wrong gate, and in practice reduces BCO-Q to QMDP-IQL. HIGH / medium confidence
- **Per-step MI understates sticky modes.** Per-step MI is small even when cumulative evidence is decisive (D per step small, many steps). Per-transition MI is the wrong quantity; the information in x_{1:t} about c_t is the right one.
- **κ can be high for the wrong reasons.** Pursuit's team reward sums miscapture and capture events over the whole map, so most reward variance comes from out-of-view teammates. MPP and LBF have random prey or food dynamics. A likelihood-trained latent will happily spend its capacity on these (objective mismatch, Lambert et al., arXiv 2002.04523), so κ is high while the latent encodes environment luck: exactly the case where optimism is harmful.
- **One global κ is too coarse.** A single scalar cannot express "identifiable when a teammate is in view, not otherwise". It also changes over training, so the acting operator is non-stationary.
- **Combined with F4** (likely κ̂ ≈ 0), the method is QMDP-IQL (F1): safe-looking but worse than IQL under RO.

### F6. Hindsight leakage: the smoother uses x_{t+1:T}, which depend on a_t and on environment noise. MEDIUM / medium confidence
- Under a correct model, E[γ_t | τ_t, a_t] = p(c_t | τ_t), so there is no leakage. Under a learned, misspecified model (especially with F4's h-dependence), γ_t absorbs consequences of a_t and future environment noise.
- The result is the HC-RAC pathology noted in `rac_rnn.py`'s own docstring: given c the value barely depends on a, so the max over c picks noise.
- **Proposition 5 does not protect.** With K=4 and ρ=0.05 its bound is I ≤ 51.8 nats over T=200 and a Pinsker factor of √(2I/T) = 0.72·span. With ρ=0.01 it is 0.38·span (`bcoq_checks.py` §3). That is vacuous for any realistic ρ, and ρ is learnable up to 1 (F4).

### F7. Data fragmentation and winner's curse in per-mode heads. MEDIUM / high confidence
- Each head is trained with weight γ_t(c). The "coop" head, the one whose value drives the optimism, gets the *least* data, especially early. Its estimate is the noisiest, and the max over the credible set selects its upward errors.
- This is the failure already logged for CC-RAC's KAPPA / ACT_MAX (audit F10).
- Double-Q across heads, or a lower-confidence head estimate inside the max, is needed.

### F8. Label switching and moving targets. MEDIUM / medium confidence
- ψ is trained jointly and continuously. Mode indices can permute or split over training, while the Q heads are keyed by index. Responsibilities are recomputed on replayed episodes with the *current* ψ, so a head's training distribution jumps when ψ re-partitions.
- A slow ψ learning rate or EMA, periodic head-to-mode re-matching, or anchoring modes to interpretable features is needed.
- Note that in DAC the context is also trained jointly, but the max over all c is permutation-invariant at acting time. BCO-Q's credible set is too, but its per-head TD is not.

### F9. Multiple and anonymous teammates break the single-teammate abstraction. HIGH (Pursuit), MEDIUM (LBF) / high confidence
- "The teammate's mode" assumes one identifiable partner. LBF 10x10-3p has 2 teammates. The Pursuit preset has **8 agents and 8 stags**, and teammates come and go from a 5x5 view.
- K modes would have to cover joint configurations of a variable set of partners. Stickiness is violated every time the visible set changes.

### F10. Cost and complexity: acceptable, with engineering pitfalls. LOW / high confidence
- **Compute is fine.** Forward-backward is O(B·T·K²) as two `lax.scan`s in log space. With K ≤ 8 that is negligible next to the GRU. Per-step emission nets times K, and K Q heads for online and target networks, run about 2–4× the IQL head cost. Unshared networks vmap over N agents (8 in Pursuit).
- **Pitfalls:**
  - JaxMARL rollouts span auto-resets (`episode_segments(ep_dones)` in `rac_rnn.py`), so the scans need segment resets.
  - The last, unfinished episode of each chunk gets a truncated smoother, so its responsibilities are inconsistent with the rest.
  - Frozen or removed agents in Pursuit see all-zero observations, which the emission must mask.
  - The held-out MI estimate for κ needs an extra pass.
- **Hyperparameters.** K, δ, κ, the Dirichlet strength, the ρ range, and ψ's learning rate are six new ones on top of IQL. Reviewers will ask for sensitivity analyses on all of them.

### F11. The theory section mostly restates standard results. LOW–MEDIUM / high confidence
- Proposition 2 is correct but a two-line bound.
- Proposition 3 is SPRT/Wald. It assumes a uniform per-step KL ≥ D, which is ~0 on most steps in these tasks (teammate out of view, no events), so it should be stated with cumulative KL.
- Proposition 6 ("a Bayes filter dominates any window") is Bayes optimality under a correct model and is vacuous under misspecification.
- Proposition 4 is the only claim that would matter, and it is a conjecture contradicted by F1 and F3 as written.

---

## 3. Per-environment identifiability (from the code)

| Env (preset) | What agent i's local obs contains about teammates | Teammate-attributable evidence for a mode | Is there a sticky within-episode teammate latent? | Is the RO-relevant variable identifiable? | Verdict |
|---|---|---|---|---|---|
| **LBF** 10x10-3p-3f, sight 2 (`lbf.py` `get_obs`) | Visible players as (row, col, level), **relative to the clipped window origin**, compacted by agent index (self first). Slots shift identity when the visible set changes. Teammates out of view are (−1, −1, 0) | Teammate displacement = Δ(teammate slot) − Δ(origin), which is ambiguous at borders and on slot changes. LOAD and NONE look identical (both "stay"). Food vanishing is visible only in-window. A shared-reward spike with no own load reveals a remote load (attributable but unlocalised) | Partly: a teammate's target food persists until eaten, but it is mostly predictable from visible positions, so it is already in h | Weak. "Will the teammate LOAD now" is a per-step action and is invisible. With full obs everything positional is visible and only intent is hidden, so the latent is redundant with h (B1) | Mode largely redundant or unidentifiable. RO is mild (no failed-load penalty by default). Low upside |
| **Pursuit** = StagHunt, 8 agents, 8 stags, 10x10, 5x5 view, catch action, −2 miscapture, catchers freeze and are removed (`stag_hunt.py`, `ql_rnn_staghunt.yaml`) | **Anonymous occupancy grid** (agent channel), no identities. Frozen agents see zeros | `catch` is visually identical to `stay`. Capture shows as a prey and adjacent agents disappearing. **The team reward sums events across the whole map**, so miscaptures by out-of-view pairs hit everyone | Weakly: "a teammate is converging on the same stag" lasts a few steps, but with 7 anonymous teammates the "teammate" is not a single entity | Poor. The RO-relevant variable, "the adjacent teammate presses catch this step", is a per-step action, not a mode. The reward emission is dominated by remote events | **High risk of repeating CCQ-P's uniform belief, or worse, a latent that encodes remote-event noise.** HC-RAC's 35.8 at p=−1 is the bar |
| **MPP** 2 predators, 1 prey, 5x5, `obs_type="dac"` (`modified_predator_prey.py`) | Own coordinates plus prey relative coordinates; the teammate is invisible (blocking is the only spatial hint) | **Reward given (o_t, a_t, o_{t+1}) reveals teammate adjacency exactly**: if I end adjacent, r = +1 iff the teammate is adjacent, else −P. If I am not adjacent, r = −P iff the teammate is adjacent alone, else 0. Prey motion is visible in o_{t+1}, so the residual randomness is purely the teammate's | Yes, mildly: once a teammate hunts, it hovers adjacent for several steps | **Yes, and better than the proposal thinks** (§5.1 calls MPP-dac the risky case). But the information is exactly r_{t−1}, which IQL + previous reward (CAC K=1, w=0: **91.8 at P=0.3**) already uses | Identifiable but redundant: the belief-mean adds nothing over IQL+r_{t−1}. Optimism matters only at P=1, where leniency 0.5 already reaches 90.4 |
| **MPP** `obs_type="state"` | All positions | No hidden position; only the teammate's next action is hidden | No (only intent) | Intent ≈ f(state), so it is in h | Redundant |

**Overall.** No current benchmark has the conditions the method needs simultaneously:
- (a) a sticky latent,
- (b) that is hidden from h at acting time,
- (c) identified by teammate-attributable evidence,
- (d) on which RO hinges,
- (e) plus environment noise, so that context-free optimism fails.

MPP-dac comes closest on (a)–(c) but fails (b) and (e).

---

## 4. Do sticky within-episode teammate modes exist under ε-greedy co-learning?

Mostly no, for the kind the method needs.

**Sources of teammate variability that i sees, and whether each is sticky:**
1. **ε actions.** i.i.d. per step, so not sticky (conceded in §5.1).
2. **Greedy behaviour driven by the teammate's private observations.** Sticky for a few steps (e.g., chasing an out-of-view stag). This is the only genuinely sticky hidden latent. It is environment-state-driven, so it varies by state rather than by episode type, and it is *not* the cause of RO.
3. **Policy drift across training.** Cross-episode; invisible to a per-episode filter.

**What RO is caused by.** RO comes from (1) and (3): the teammate's coordinated action is rare because of exploration and immature greedy policies. BCO-Q's per-episode HMM can represent (1) only as fast-switching modes, where the predictive belief is diffuse and BCO-Q behaves like DAC. It can represent (3) only through the learned prior, where F3 applies.

**Consequence.** The "coop vs other" type of Proposition 4 must be *created* by the benchmark, for example by scripted partner types or by persistent exploration (z-greedy). The user's constraint forbids the latter, and the former is ad hoc teamwork, not co-learning.

---

## 5. Killer baselines (simplest first) and what kills the paper

| # | Baseline | Why it threatens BCO-Q | Where |
|---|---|---|---|
| 1 | **IQL-GRU + (a_{t−1}, r_{t−1}) input** (= CAC K=1, context weight 0) | Captures all the belief information on MPP-dac (§3). Already 91.8 at P=0.3 and 89.5 at P=0.5 | MPP |
| 2 | **BCO-Q K=1** and **BCO-Q κ≡0 with the consistent bootstrap** | K=1 checks whether the gain is architecture. κ≡0 is IQL with mode heads. If either matches, the latent is decorative | All |
| 3 | **Hysteretic / leniency 0.5** on the same trunk | MPP P=1: 90.4. A context-free mean-to-max interpolation | MPP, Pursuit |
| 4 | **Optimistic expectile IQL** (τ ∈ {0.7, 0.9}) and **Optimism as Risk-Seeking** (arXiv 2509.24047, value-based variant) | Same operator family as the credible max (a sup over reweightings), with no latent | All |
| 5 | **RDO**: upper CVaR of return (IQN), used only at action selection | The debate's mandatory baseline. Persistent teammate effects scale as H², i.i.d. noise as H | All |
| 6 | **BQL** (arXiv 2302.01188, neural) and **MMQ** (arXiv 2411.11099) | Max over teammate behaviour without any latent; recent DTDE state of the art | MPP, matrix games |
| 7 | **DAC** (k=1 and 5, max over contexts) and **DAC + credible set on DAC's own encoder** | Isolates the operator (credible set) from the belief model (HMM vs window). If DAC+credible ≈ BCO-Q, the HMM is not the contribution | All |
| 8 | **HC-RAC** | Pursuit p=−1: 35.8 (5/5 seeds). That is the number to beat on Pursuit | Pursuit |
| 9 | **RAC**, **I2Q**, plain **IQL** | Required by the venue | All |
| 10 | Ablations: emission without h; fixed ρ; reward-only emission; smoother → filter weights; greedy-per-mode vs executed-policy bootstrap; learned vs flat prior; oracle mode (on a synthetic env with true modes) | Each isolates one claim (F1, F3, F4, F6) | — |

**Results that would kill the paper:**
- κ̂ ≈ 0, or the belief stays near the prior, on all natural benchmarks. This is the most likely outcome given F4 and §3; the method is then QMDP-IQL.
- Wherever BCO-Q beats IQL, leniency, expectile or RDO matches it within 2 SE.
- K=1 or κ≡0 matches full BCO-Q.
- On MPP-dac, IQL + r_{t−1} ties.
- On Pursuit p=−1, BCO-Q is below HC-RAC's 35.8.
- DAC + credible set (no HMM) matches BCO-Q: then the paper is a two-line DAC patch.

---

## 6. Recommended fixes and a better-scoped variant (keeps the user's core idea)

The core idea the user wants to keep:
- a deep Bayesian belief network updated per timestep;
- a context used at inference;
- strict DTDE;
- standard ε-greedy;
- RAC untouched.

### 6.1 Mandatory fixes to BCO-Q itself
1. **A consistent bootstrap (fixes F1).** Use y_t(c) = r_t + γ Σ_{c'} ξ_t(c'|c) Q̄(τ', c', a*_{t+1}) with a*_{t+1} = argmax_a Q_act(τ', a; b_{t+1|t}). Then Σ_c b Q(c) is the value of the executed policy, and Proposition 1 becomes "belief-mean = the on-policy value of the BCO-Q behaviour". Restate the proposition with that wording.
2. **A predictive belief at acting time (fixes F2).** Act on b_{t|t−1}, and use the same quantity in the bootstrap at t+1.
3. **An h-free emission and bounded stickiness (fixes F4).** Use p(x_t | c, o_t, a_t, env-part of o_{t+1}) with **no GRU input**. Set ρ ∈ [ρ_min, ρ_max] with ρ_max ≤ 0.2, constant or gated only by observable discrete events (capture, food eaten, a teammate entering or leaving view). Keep teammate-centric features φ only; drop raw reward where its randomness comes from the environment.
4. **A fixed flat initial prior b₀ = uniform, not learned (fixes F3).** This gives "optimism at the start of each episode, until evidence arrives", which keeps the coop hypothesis credible each episode regardless of its marginal rarity. Report the effective credible-set size over t.
5. **Head robustness (fixes F7).** Double-Q across heads; inside the max, use a pessimistic head estimate (mean − β·std over an ensemble of 2–3 heads) or require a minimum effective sample size per head before it may enter C_δ.
6. **Replace the global κ (fixes F5)** with a state-dependent gate: κ_t = 1 − H(b_{t|t−1})/log K, or simply let δ do the work and drop κ. Report Î(c_t; teammate ground truth) through post-hoc probes (positions, adjacency), not Î(c; x).

### 6.2 Better-scoped variant: **EB-DAC (Evidence-Bounded DAC)** or **TEB-Q (Teammate-Engagement Belief Q)**

**Pitch.** "DAC acts with max over *all* contexts and infers contexts from a fixed window, which its authors list as limitations. We replace the window with an exact Bayes filter over a sticky, teammate-attributable engagement latent. We replace the max over all contexts with a max over the evidence-supported (relative-likelihood) set. δ→0 recovers DAC exactly; δ→1 recovers the on-policy belief-mean."

**Latent.** A small K (2–4) per-step **engagement** latent: "the teammate is (not) engaged on my current target this step". This is the variable on which RO actually hinges, unlike episode types. Its evidence is the teammate-attributable reward residual given one's own next observation (MPP: exact, §3), plus visible teammate adjacency or approach (LBF, Pursuit with partner in view).

**Value.** Q(τ, c, a) for c ∈ {engaged, not}, using the consistent bootstrap. At acting time: max over C_δ(b_{t|t−1}) with b₀ uniform. This is DAC-style optimism ("assume the teammate engages") *only while that remains plausible given evidence*. It is a distributed-Q-style fixed point restricted to the evidence-compatible set.

**Why the context is necessary (the claim to prove).**
- Under the twin-games lemma, context-free operators (leniency, expectile, RDO) cannot distinguish teammate-caused shortfalls from environment-caused ones with the same P(r | a).
- EB-DAC can, because the engagement evidence is teammate-attributable. Optimism therefore applies to teammate shortfalls and averages environment shortfalls.
- Theorem target: in a cooperative Markov game with environment noise independent of the engagement evidence, the EB-DAC fixed point = max over teammate engagement of E_env[…]. Leniency's fixed point is biased by the env-noise upper tail, and DAC's by max over noise-laden contexts. (This is the survey's gap A and C; P1–P2 in `ccrac_eval_and_improvement.md` §3.3 already sketch it.)

**Benchmark that the claim requires** (no current one satisfies §3's conditions (a)–(e)):
- MPP with `obs_type="state"` or a teammate-visible view, plus a **slip / noisy-reward** option (e.g., capture succeeds with probability q, or a per-episode hidden prey type as in CCQ-P §3), at P ∈ {0.5, 1}.
- LBF force_coop with a failed-load penalty and noisy loading.
- Show: leniency, RDO and DAC degrade with noise; EB-DAC does not; K=1 and δ→0 fail.
- Keep standard MPP / Pursuit / LBF as no-harm checks.

**Honest risk.** The likely reviewer reaction is "DAC + HMM + OFU", so the paper needs:
- (i) the necessity theorem;
- (ii) the noise-separation experiment;
- (iii) the F1 insight that mode-conditioned (privileged) values must be bootstrapped with the executed policy. Stating that as a lemma, with the QMDP counterexample, is a nice general point for the whole context-MARL line (RAC, DAC and HC-RAC all bootstrap in latent-greedy fashion).

**Survival estimate:**
- ~35% for a clean win on a purpose-built noisy-RO benchmark;
- ~15% for a win on an unmodified standard benchmark;
- the fallback is an analysis paper: QMDP bias of hindsight-context values, plus the escape condition, plus the identifiability table.

### 6.3 Cheap pre-checks before any Kaggle run (CPU, seconds)
1. **Tabular two-learner repeated climbing or penalty game** (T=10), with (a) the per-mode greedy bootstrap and (b) the executed-policy bootstrap. Measure the QMDP gap and the probe rate.
2. **Fit the h-free sticky HMM offline** to logged MPP-dac and Pursuit trajectories from existing checkpoints (or synthetic rollouts). Report Î(c; teammate-adjacency ground truth). Kill the Pursuit variant if it is under 0.3 bit.
3. **Escape-condition sweep** over b₀(coop) × δ in the tabular game, comparing a learned and a flat prior.

---

## 7. Questions I would ask the authors (rebuttal checklist)
1. Does Σ_c b Q(c) equal IQL's fixed point under your bootstrap? (It does not; see F1.) Which action rule is used at t+1 in the target?
2. Which belief is used to act: b_t or b_{t|t−1}?
3. What prevents p(x | c, h, a) from ignoring c, and ρ(h) → 1?
4. In ε-greedy self-play, which concrete within-episode, sticky, hidden variable is "the coop mode" in MPP, LBF and Pursuit?
5. With a learned prior, what is b₀(coop) early in training, and is it ≥ δ·b₀(max)?
6. How do K modes handle 7 anonymous teammates in Pursuit?
7. Is the reported κ high because of teammates or because of remote and environment events? Show probes.
8. Ablations: DAC + credible set; K=1; κ≡0; IQL + r_{t−1}; leniency, expectile and RDO on the same trunk.
