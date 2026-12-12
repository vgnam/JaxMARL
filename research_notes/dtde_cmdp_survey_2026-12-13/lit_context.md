# Context / task representation learning, hindsight conditioning, in-context RL, and their use in (DTDE) MARL

Survey for the 2026-12-13 DTDE-CMDP study. Read `00_context.md` first. Every paper below was checked by web search this session (arXiv ID / venue confirmed from the abstract page or proceedings listing) unless it is tagged **[not re-verified]**: those are well-known papers I did not look up again. No paper was invented. Mechanism descriptions come from abstracts plus my knowledge of the papers. Where I go beyond an abstract, I say so.

---

## 0. One-paragraph takeaway

The literature names three separate failure modes, and each matches one of the user's methods:

1. **Outcome conditioning absorbs luck.** This is Paster et al. 2022, DoC 2023, and Brandfonbrener et al. 2022. It is the core problem of RAC/HC-RAC. A twin conditioned on the hindsight return, then maximised over contexts, is optimistic about *all* randomness: teammates' exploration, environment noise, and its own exploration noise. Theory says it degenerates to "pick the action whose upper tail is longest". That is the same failure the user already saw with FOQ.
2. **Contrastive context encoders take shortcuts and pick up behaviour-policy confounds.** This is CORRO, CSRO, UNICORN, Robinson et al. 2021, Dorfman et al. 2021, and MetaSTAR. It explains CC-RAC: near-perfect InfoNCE accuracy, yet no linear information about teammates.
3. **A likelihood-trained context does not match the control objective, and a context computed from the agent's own history is redundant for TD.** This is Lambert et al. 2020, Grimm et al. 2020, Ni et al. 2024, and the user's own E[y|h,b,a] = E[y|h,a] argument. It explains CAC.

So a context only becomes *necessary* when it is (i) used **counterfactually** (the agent evaluates or acts under contexts other than the one it inferred) and (ii) **restricted to the factor you want to be optimistic about** (teammates), not to environment luck. DoC/ESPER supply the restriction machinery. But in a single-agent framing they treat a stochastic opponent as environment noise. So in DTDE they would remove exactly the teammate optimism that fixes relative overgeneralisation (RO). Separating the two needs extra structure: teammates visible in observations, persistence within episodes, or drift over training. This is the research gap.

---

## 1. Context encoders in meta-RL

| Paper | ID / venue | Mechanism | Failure mode identified / addressed | Relevance |
|---|---|---|---|---|
| **PEARL** (Rakelly et al.) | arXiv 1903.08254, ICML 2019 | Permutation-invariant probabilistic encoder q(z\|c) over transitions; z sampled and held fixed per episode (posterior sampling). Encoder trained by the **critic (Bellman) loss** plus a KL bottleneck, not by reconstruction. | Separates task inference from control; off-policy. Later work shows the encoder sees behaviour-policy-dependent data (context shift). | A precedent for a **value-trained context**, the direct alternative to CAC's NLL-trained HMM. |
| **VariBAD** (Zintgraf et al.) | arXiv 1910.08348, ICLR 2020 / JMLR 2021 | RNN encoder giving a belief q(m\|τ); VAE decoder reconstructs past *and future* rewards and transitions; policy conditions on the belief mean and variance. | Reconstruction objective: the decoder can model the data without the latent (posterior collapse risk) **[general VAE result, e.g. He et al. ICLR 2019 "Lagging inference networks", not re-verified]**. Spends capacity on predictable dynamics. | CAC is a structured VariBAD with a discrete HMM latent. Same objective-mismatch risk. |
| **CaDM** (Lee, Seo et al.) | arXiv 2005.06800, ICML 2020 | Context vector from recent transitions, trained to predict **forward and backward** dynamics. | Single global dynamics model fails across dynamics; the backward loss forces the context to carry dynamics-specific information. | Shows that the prediction *target* decides what the context captures. |
| **TMCL** (Seo et al.) | arXiv 2010.13303, NeurIPS 2020 | Multi-head dynamics model; **trajectory-wise oracle (winner-take-all) loss**, so each head specialises to a cluster of environments; context-conditional head; at test time picks the head that best explains recent data. | Avoids the "average model" collapse of soft mixtures. | Candidate replacement for CCQ-P's soft HMM, whose belief went uniform: hard trajectory-level assignment cannot collapse to uniform. |
| **ESCP** (Luo et al.) | AAAI 2022 (vol. 36, pp. 7637–7646) | Variance minimisation of the context within an environment, plus **relational-matrix determinant maximisation** across environments (anti-collapse), plus a history-truncated RNN. | Lagged and unstable context extraction under sudden changes; trivial (collapsed) contexts. | The determinant term is a cheap anti-collapse regulariser for CAC/CC-RAC context banks. |
| **FOCAL** (Li, Yang, Luo) | arXiv 2010.01112, ICLR 2021 | Deterministic encoder trained with a distance-metric loss (same task close, different tasks far, inverse-power); **gradient detached from the Bellman backup**; behaviour-regularised offline RL. | Prone to encoding the behaviour policy when tasks were collected by different policies (diagnosed by CORRO and CSRO). | Same detach choice as CAC (stop-gradient belief). |
| **CORRO** (Yuan & Lu) | arXiv 2206.10442, ICML 2022 | Transition-level encoder plus aggregation. InfoNCE where **negatives share (s,a) but come from other tasks**, so (s,a), and hence the behaviour policy, cannot discriminate. Negatives are approximated by a **CVAE** over (r,s'\|s,a) fitted on all tasks, or by reward randomisation. | The data distribution mixes behaviour policy and task, so contexts break under out-of-distribution behaviour policies. The paper itself relies on negatives being realistic. | **Basis of CC-RAC.** See section 5b. |
| **MerPO** (Lin et al.) | arXiv 2202.02929, ICLR 2022 | Model-based offline meta-RL: meta-model for task structure, plus a meta-regularised actor-critic regularised toward both the behaviour policy and the meta-policy. | Trade-off between staying near the behaviour policy and exploring out-of-distribution. | Low; the "RAC" acronym there is unrelated to the user's RAC. |
| **BOReL** (Dorfman, Shenfeld, Tamar) | NeurIPS 2021 (arXiv 2008.02598) | VariBAD from offline logs of N single-task agents; reward relabelling and data-collection fixes. | **MDP ambiguity**: when each task's data comes from a different policy with little state-action overlap, the belief cannot be identified. The encoder can tell tasks apart by *which states are visited* rather than by task. | Direct analogue in DTDE: own policy and teammate policy co-evolve, so "which teammates" is confounded with "which own behaviour / training phase". |
| **IDAQ** (Wang et al.) | arXiv 2305.19529, ICML 2023 | Uncertainty-based (greedy, return-based works best) filter keeping only *in-distribution* adaptation episodes; Thompson sampling over task hypotheses. | Transition-reward distribution shift between offline contexts and online adaptation contexts makes policy evaluation unreliable. | CC-RAC's context bank and "max over contexts" can query out-of-distribution (context, history) pairs; IDAQ argues for restricting to in-support contexts. |
| **ContraBAR** (Choshen & Tamar) | arXiv 2306.02418, ICML 2023 | Replaces VariBAD's reconstruction with **CPC**; proves CPC representations are sufficient for Bayes-optimality. | Reconstruction is costly and unnecessary. | Contrastive future prediction (not reconstruction) is enough for a belief. CPC positives here are the agent's *own future*, which also contains own-policy information. |
| **CSRO** (Gao et al.) | arXiv 2311.03695, NeurIPS 2023 | Max-min MI: maximise I(z; task), minimise I(z; behaviour policy) (CLUB upper bound); non-prior context collection at test time. | **Context shift**: the behaviour policy that collected training contexts differs from the test-time exploration policy, so FOCAL and offline PEARL degrade. | An explicit "remove own-behaviour information" regulariser, which CC-RAC lacks. |
| **UNICORN** (Li, Zhang et al.) | arXiv 2402.02429, NeurIPS 2024 | Shows FOCAL, CORRO and CSRO are bounds on (or interpolations of) the same I(Z;M). Derives an information-bottleneck objective: keep I(Z;M), drop the part of I(Z;X) not due to M. Variants UNICORN-SUP and UNICORN-SS (contrastive plus generative). | Prior objectives either over-compress or keep behaviour-policy information. | The principled target for CC-RAC: Z should carry teammate information and *not* own-policy information. |
| **Meta-DT** | arXiv 2410.11448 (2024; venue not checked) | Task representation from a world model (dynamics); sequence model conditioned on it. | Task information entangled with behaviour-policy features in context data. | Supports dynamics-based contexts. |
| **CausalCOMRL** (Zhang et al.) | arXiv 2502.00983 (2025) | Causal task representation with MI and contrastive learning; needs annotated task factors (per CATAL). | Spurious correlations in context. | Low (needs labels). |
| **CATAL** (Cong, Yu, Lan) | AAAI 2026 | Causal disentanglement: each latent dimension maps to one causal factor, without labels. | Entangled latent dimensions blur task identity. | Background. |
| **MetaSTAR** (Qian et al.) | arXiv 2606.00780, ICML 2026 (PMLR 306) | Transformer stochastic world model gives **behaviour-invariant** task latents (follows UNICORN theory); contextual imagination plus conservative policy optimisation. | Behaviour-policy confounding of task representations. | The newest statement of the problem CC-RAC faces. |
| **DREAM** (Liu et al.) | arXiv 2008.02790, ICML 2021 | Exploitation objective identifies *task-relevant* information (bottleneck on what the exploitation policy needs); exploration recovers only that. | Chicken-and-egg problem: end-to-end meta-RL learns task-irrelevant information. | A **decision-relevant context** objective: keep only information the optimal policy needs. |
| **HiP-BMDP** (Zhang, Sodhani, Khetarpal, Pineau) | arXiv 2007.07206, ICLR 2021 | Task-conditioned **bisimulation metric**: tasks close iff rewards and transition distributions are close; the value function is Lipschitz in the task embedding. | Reconstruction-based task encoders encode irrelevant detail. | Bisimulation-based context for CAC (section 5c). |

**When does the encoder capture task information versus behaviour-policy information?** Combining CORRO, CSRO, UNICORN and BOReL:

- It captures behaviour-policy information whenever the behaviour policy differs systematically across tasks *and* the objective can be satisfied using (s,a) statistics. That is true of FOCAL-style metric losses, and of InfoNCE with "other-task" negatives that differ in (s,a).
- It captures task information only when (a) negatives are matched on (s,a) *and look realistic* (CORRO), or (b) a penalty removes I(z; behaviour) (CSRO, UNICORN), or (c) the target is a dynamics/reward model that is invariant to the behaviour policy (MetaSTAR, Meta-DT, CaDM).
- In DTDE the "behaviour policy" is the agent's *own* policy, and the "task" is the teammates' policy. Both drift together over training, so BOReL-style ambiguity is the default, not the exception.

---

## 2. Return-conditioned / hindsight-conditioned methods (most relevant to RAC/HC-RAC)

| Paper | ID / venue | Mechanism | Failure mode | Relevance |
|---|---|---|---|---|
| **Decision Transformer** (Chen et al.) **[not re-verified]** | arXiv 2106.01345, NeurIPS 2021 | Sequence model conditioned on return-to-go; at test time, condition on a high return. | No stitching; luck in stochastic environments (shown later by Paster and DoC). | Ancestor of RAC's "condition on the return bin". |
| **RvS** (Emmons et al.) | arXiv 2112.10751, ICLR 2022 | An MLP doing conditional behaviour cloning on a goal or reward is competitive. The choice of conditioning variable and model capacity matter most. | Weak on random data. | The conditioning variable is the main design choice. |
| **Generalized DT / hindsight information matching** (Furuta et al.) | arXiv 2111.10364, ICLR 2022 | Unifies HER, DT, etc. as matching statistics of the future, through a feature function plus an anti-causal aggregator (sum gives DT, binning gives CDT, a transformer gives BDT). | — | HC-RAC's [return cosine features; TCL trajectory embedding] is an instance of this with a learned aggregator. HIM says nothing about luck, so this inherits Paster's failure. |
| **Brandfonbrener et al.** | arXiv 2206.01079, NeurIPS 2022 | Theory of return-conditioned supervised learning (RCSL). | RCSL recovers the optimal policy only under assumptions stronger than dynamic programming needs: **near-deterministic dynamics** and **return coverage**. Counterexamples with stochastic transitions in which conditioning on high return selects suboptimal actions. | Gives the conditions under which HC-RAC can work: Pursuit (close to deterministic given teammates) vs MPP with stochastic miscaptures. |
| **"You Can't Count on Luck" + ESPER** (Paster, McIlraith, Ba) | arXiv 2205.15967, NeurIPS 2022 | **ESPER**: learn trajectory representations that are adversarially made *uninformative about environment transitions* (a dynamics predictor given the cluster must do no better than without it). Cluster on them, relabel each trajectory with its **cluster-average return**, then run RCSL. | Conditioning on outcomes chooses actions that were *lucky*, regardless of data or model size. Tested on 2048 and on Connect Four **against a stochastic opponent**: the opponent's randomness counts as environment randomness. | Core to section 5a. |
| **Dichotomy of Control (DoC)** (Yang, Schuurmans, Abbeel, Nachum) | arXiv 2210.13435, ICLR 2023 | Condition the policy on a latent z of the future, under an MI constraint so that z carries **no information about environment stochasticity** (per step, z is uninformative about (r_t, s_{t+1}) beyond what the history and a_t predict; implemented with a contrastive penalty). Learns a prior over z and a value V(z); at inference picks the z with the highest V among prior samples. Theorem: DoC policies are **consistent with their conditioning input**. | DT/RCSL are inconsistent in stochastic environments. | The closest single-agent analogue of HC-RAC's "max over contexts" done correctly. Section 5a. |
| **Q-learning Decision Transformer** (Yamagata et al.) | arXiv 2209.03993, ICML 2023 | Relabels return-to-go with dynamic-programming Q estimates, then trains DT. | DT cannot stitch. | Relabelling with a learned value instead of the realised return also removes part of the luck (it replaces an outcome by an expectation). |
| **Hindsight Credit Assignment (HCA)** (Harutyunyan et al.) | arXiv 1912.02503, NeurIPS 2019 | Value rewritten through the hindsight distribution h(a\|s, outcome); credit ∝ h/π. | — | h(a\|τ, c)/π(a\|τ) measures how *informative own action is about the context*. When c is pure luck, h ≈ π. A diagnostic and a weight for HC-RAC. |
| **Counterfactual Credit Assignment (CCA)** (Mesnard et al.) | arXiv 2011.09464, ICML 2021 | Future-conditional baselines and critics with a hindsight statistic Φ constrained to be **independent of the agent's own action** (Φ ⟂ A \| S); otherwise biased. | Conditioning on hindsight that reveals the action gives a biased critic. | The **opposite** constraint to DoC: Φ captures what is *not* under own control (environment plus teammates). |

**Why return-conditioning fails, in one line.** Conditioning on G ∈ bin_high makes Q_twin(τ, c_high, a) ≈ E[G | τ, a, G ∈ bin_high] ≈ the value of the bin, for *every* action whose probability of reaching that bin is above zero. That is why the twin's value barely depends on the action (as noted in the HC-RAC docstring). Whatever action preference remains comes from P(G ∈ bin_high | τ, a). The return-conditioned behaviour-cloning teacher (HC-RAC's policy-teacher option) picks argmax_a P(a | τ, c_high) ∝ π(a|τ) · P(c_high | τ, a). That is a chance-constrained, upper-tail objective: it favours high-variance actions. The same objective selects lucky environment noise in fully stochastic climbing, which is why FOQ failed there.

---

## 3. In-context RL

| Paper | ID / venue | Mechanism | Failure / limitation | Relevance |
|---|---|---|---|---|
| **Algorithm Distillation** (Laskin et al.) | arXiv 2210.14215, ICLR 2023 | Transformer trained on *learning histories* of an RL algorithm across many tasks; improves in context without weight updates. | Needs many tasks and long multi-episode contexts; inherits the source algorithm's weaknesses. | In DTDE the "tasks" are the teammates' policies over training. A cross-episode context could track teammate learning progress. |
| **DPT** (Lee et al.) | arXiv 2306.14892, NeurIPS 2023 | Supervised pretraining to predict the *optimal* action given a query state and an in-context dataset; approximates posterior sampling. | Needs optimal-action labels. | Posterior-sampling view of contexts; no labels exist in DTDE. |
| **AMAGO** (Grigsby, Fan, Zhu) | arXiv 2310.09971, ICLR 2024 | Off-policy end-to-end RL with long Transformers over full rollouts; memory-based meta-RL with no explicit context loss. | — | A strong "context-off" counterpoint: an expressive history model already does implicit task inference, which is the CAC redundancy argument. |
| **S-ICQL** (Liu et al.) | arXiv 2506.01299, ICLR 2026 | In-context Q-learning: prompt transformer with policy and value heads, pretrained world model for compact prompts, expectile value, advantage-weighted regression. | — | A value-based in-context learner; the world model makes the prompt task-relevant. |
| **RAC** (Li et al.) | NeurIPS 2025 poster 119882 (code github.com/vgnam/RAC) | Each agent's local view is a contextual MDP; **contexts are discretised episodic returns**; individual optimistic marginal value over contexts targets non-stationarity and RO. Tested on matrix games, predator-prey, SMAC. | Not analysed by its authors; sections 2 and 5a show it inherits Paster's luck problem. | External baseline; parent of HC-RAC. |
| **DAC** (Li, Bao, Gao) | arXiv 2509.15519 (2025) | Latent "dynamics-aware contexts" model the step-wise local dynamics distribution in DTDE; optimistic use of contexts against RO. | Unverified by me beyond the abstract. If contexts come from [o,a,r,o'], they also absorb environment noise. | Closest prior work to CC-RAC; any new method must separate itself from it. |
| **MAICC** | arXiv 2511.10030, AAAI 2026 | Multi-agent in-context coordination through *decentralized memory retrieval*. Training details (centralized or not) **[unverified]**. | — | The only other "in-context MARL" paper I found; check its training assumptions before calling it DTDE. |

---

## 4. Context / representation learning in MARL

| Paper | ID / venue | Mechanism | DTDE-compatible? | Notes |
|---|---|---|---|---|
| **SOM** (Raileanu et al.) | arXiv 1802.09640, ICML 2018 | Infers the other agent's hidden goal online by running **its own policy network** in inference mode. | Yes at execution (assumes the others resemble oneself; needs to see their actions). | "Model others with oneself": a DTDE-friendly teammate prior. |
| **LIAM** (Papoudakis, Christianos, Albrecht) | arXiv 2006.09447, NeurIPS 2021 | Encoder-decoder from the *ego's local* trajectory, trained to reconstruct the **modelled agents' observations and actions** (available in training only). | No: training needs teammates' data (CTDE-like). | Shows local information suffices *if* the training target is teammate-specific. Evaluated on LBF. |
| **ODITS** (Gu, Zhao, Hao, An) | ICLR 2022 | Teammate latent learned from teammates' behaviour; information-based regulariser gives a proxy latent from local observations. | No (training uses teammate or global information). | Ad hoc teamwork. |
| **CLAM** (Ma et al.) | arXiv 2401.00132 (2023/24) | Contrastive agent modelling from **ego-local observations only**: transformer plus attention pooling; positives from asymmetric augmentation. | Yes. | Closest to CC-RAC's encoder. Augmentation-based positives also risk shortcuts. |
| **Partner modelling emerges in recurrent agents (but only when it matters)** (Mon-Williams et al.) | arXiv 2505.17323, NeurIPS 2025 | Probes hidden states of model-free RNN agents in Overcooked. | Yes. | **Key finding**: partner-ability representations emerge *only when the agent can act on them* (when it controls task allocation). This is empirical support for "context helps only if decision-relevant", and for why an explicit context adds nothing on LBF sight 2. |
| **ROMA** (Wang et al.) / **RODE** (Wang et al.) | arXiv 2003.08039, ICML 2020 / arXiv 2010.01523 (2020 preprint, later ICLR 2021) | Latent roles from local observations (ROMA); action-space decomposition then roles (RODE). | No (CTDE with a mixer). | Note only. |
| **N-agent ad hoc teamwork** | arXiv 2404.10740 | Agent-modelling network over varying teammates. | CTDE-ish. | Background. |
| "Contrastive teammate modeling" as a named paper | — | No paper with that name found; CLAM is the closest. | — | Nothing verified. |
| "MAPE / CTM" | — | Not found under these acronyms. | — | Omitted. |

**DTDE context learning specifically:** RAC, DAC and (possibly) MAICC are the only works I found that learn contexts under fully decentralized training. None of them constrains the context against environment luck. None tests whether the context is *necessary* (a context-off ablation with matched architecture, plus an oracle context).

---

## 5. Implications for the user's methods

### (a) HC-RAC / RAC: maximising over hindsight contexts is optimistic about environment luck

1. **Is max_c Q_twin optimistic about environment luck as well as teammates? Yes, in theory.** c (a return bin, or HC-RAC's [return features; trajectory embedding]) is a function of the realised trajectory. The realised trajectory depends on (i) teammates' actions, (ii) environment randomness (prey moves, miscapture draws, spawns, stochastic payoffs) and (iii) own exploration noise. Paster et al. prove that outcome-conditioned policies make wrong decisions in stochastic environments no matter the data size. DoC calls them *inconsistent*: conditioning on high return does not produce high return.

   RAC's teacher is softmax(max_c Q_twin(τ,c,a)) over a bank, so it is the value-based version of "condition on the best outcome". With per-step environment noise it rewards actions whose outcome *distribution has a high tail*, not actions that are best when teammates coordinate.

   This predicts what the user sees:
   - **MPP no-respawn P ≥ 0.3 collapses.** A miscapture is a lucky or unlucky draw that also depends on the teammate. The upper tail of "attempt capture" includes lucky successes, and the twin cannot tell them from teammate coordination. The −P outcomes are averaged into the bins.
   - **Pursuit p = −1 succeeds.** Given teammates, capture is close to deterministic, which is Brandfonbrener's near-deterministic regime. The return's variability comes mostly from teammates, so the optimism lands on the right factor.
   - **Fully stochastic climbing is unsolvable for this class.** This was already seen with FOQ.

2. **Winner's curse over a FIFO bank.** max_c over K noisy twin estimates is biased upward, like Q-learning overestimation. It picks the c whose twin estimate is noisiest, which matches the docstring's "max mostly picks noise". Cheap fix: double-twin decoupling (choose c* with twin A, evaluate with twin B), or a soft upper quantile over c instead of a hard max.

3. **What DoC/ESPER suggest, and why a direct transfer fails in DTDE.**
   - DoC: learn z under the constraint I(z; r_t, o_{t+1} | τ_t, a_t) = 0, keep a prior p(z|τ) and a value V(z). Choose z by maximising V over *prior samples*, not over a bank of past hindsight contexts. Then the conditioned value equals the achievable value.
   - ESPER: relabel each episode by the average return of its environment-independent cluster.
   - **Caveat (central to this project):** in both papers a stochastic opponent counts as environment (ESPER's Connect Four experiment). From a DTDE agent's local view, teammates' exploratory actions are *part of* (r_t, o_{t+1}) given (τ_t, a_t). Applying DoC's constraint naively therefore removes teammate information too. max_z then equals the best response to the *current* teammate mixture, which is plain IQL plus RO. The prediction is that DoC-RAC equals IQL on climbing and penalty games. This agrees with the debate's "twin games" lemma: from P(r|a) alone, teammate-caused and nature-caused variation cannot be told apart.

4. **The fix the literature points to, adapted to DTDE:** constrain c to be independent of the *nature* part of randomness but allowed to depend on the *teammate* part. This needs a structural handle. Options, in increasing generality:
   - **Observability**: in MPP, Pursuit, LBF and SMAX, teammates' positions and movements appear in the agent's own observation. Build c only from the teammate-attributable observation channels (their motion), never from rewards or returns or nature-driven channels (prey, food spawns). Environment luck then cannot enter c *by construction*. This is ESPER's idea with a hand-specified, not adversarially learned, independence.
   - **Persistence**: teammates' policy mode persists across steps within an episode (and drifts slowly over training), while nature's noise is i.i.d. per step. Use a DoC-style constraint against the per-step *innovation*: c may explain the cross-time correlation of outcomes but must be uninformative about the per-step residual given (τ_t, a_t, c).
   - **CCA-style action independence** (Mesnard et al.): additionally require c ⟂ a_t | τ_t, so that c does not encode own exploration noise. HC-RAC's TCL embedding currently can encode own actions.
   - **Value relabelling** (QDT-style): replace the realised return in c by a bootstrapped estimate. This removes the luck that comes after the decision point.

5. **Diagnostics before building anything**:
   - The HCA ratio h(a|τ,c)/π(a|τ) per context: if it is close to 1 for the contexts the max selects, the teacher is acting on luck.
   - Train HC-RAC on a "nature-only noise" control, i.e. a matrix game with deterministic teammates and a stochastic payoff. A correct method must give IQL-level answers there. HC-RAC is predicted to be risk-seeking.

### (b) CC-RAC: CORRO accuracy 0.93–0.999, negative probe R² for teammate level, context swap changes return by 0.002

The literature gives four compatible explanations, ranked by how likely I think each is. Each comes with a test and a fix.

1. **Generated negatives are distinguishable from real ones (a real-vs-fake shortcut).** Robinson et al. 2021 (arXiv 2106.11230, NeurIPS 2021) show that InfoNCE does not stop the model from learning "shortcut" features, and that negative difficulty decides which features are learned. CORRO assumes CVAE negatives lie on the data manifold. LBF and MPP observations are discrete grids, and o' contains a large **deterministic, own-action-determined** part (own position, unchanged walls, food). A CVAE fitted over all teammate configurations produces blurry or invalid o'* and r*, so a detector of "is this o' physically consistent with (o,a)?" reaches about 0.99 accuracy and carries **zero** teammate information. This fits all three numbers.
   - *Test:* train a context-free binary classifier (real vs CVAE on (o,a,r,o')). If its accuracy is close to CORRO's, the shortcut is confirmed.
   - *Fix:* (i) negatives from **real** transitions of other episodes with matched (o,a) (nearest-neighbour matching, CORRO's non-generative variant); (ii) restrict o' to the teammate-attributable channels and replace the own-controlled channels by their true values in the negatives; (iii) a discriminator penalty, i.e. reject negatives the CVAE critic can spot (IFM-style hardening).

2. **The encoder captures own behaviour or training phase (BOReL ambiguity, CSRO context shift).** In DTDE the agent's own policy and the teammates' policies co-vary over training. Any feature that tracks training phase or own exploration rate is a valid InfoNCE solution whenever positives are drawn from the same episode or window.
   - *Test:* probe c for own action entropy, ε, episode step, and update index.
   - *Fix:* CSRO/UNICORN regulariser: minimise I(c; own action sequence) with a CLUB bound, or an adversarial head predicting own actions from c with gradient reversal. Keep I(c; teammate-attributable observations).

3. **Positives share episode-level nuisance.** LBF randomises food positions and levels per episode. Positives from the same episode can be matched through layout instead of through teammates.
   - *Fix:* mask nuisance channels in the encoder input, or define positives as same-teammate-mode across *different* layouts. That is possible only with a teammate-identity signal, which DTDE lacks. Masking is therefore the practical route.

4. **The context is redundant and decision-irrelevant, even when it is informative.** Swapping contexts changes return by 0.002, so Q has learned to ignore c. Two reasons:
   - The redundancy argument also covers CC-RAC: c_t is a function of the same local history the GRU sees, so with TD only it cannot change E[y | h, a].
   - LBF sight 2 shows teammates' levels inside sight, so c adds nothing the observation lacks. Mon-Williams et al. 2025 found partner representations emerge only when they change the optimal action.

   The 0.848 (context off) vs 0.51–0.74 (context variants) gap is consistent with context dropout, bank optimism and a noisier input *hurting* when nothing is gained.
   - *Must-run control:* an **oracle context** (true teammate levels or teammate policy ID as c). If the oracle does not beat context-off, LBF-sight-2 is the wrong testbed for context necessity.

**Net recommendation for CC-RAC:** fix (1) and (2) cheaply, but expect little until the context is used **counterfactually**, for example optimism over a bank of in-support teammate contexts (IDAQ-style support filter), *and* the context is restricted to teammate channels (5a.4).

### (c) CAC: HMM/copula emission likelihood trained jointly with TD

1. **Objective mismatch** (Lambert et al., arXiv 2002.04523, L4DC 2020): a model's likelihood does not track control performance. The emission NLL spends capacity on the most *predictable* variance in the outcome (obs-changed driven by own movement) rather than on team-relevant variance. CCQ-P's NLL of 0.03 nats with a uniform belief is the extreme case: the emission is explained without the latent, which is the HMM version of VAE posterior collapse. The binary outcome that lumps −P with 0 adds to this: the decision-relevant event has been coarsened away.

2. **Redundancy:** the belief is a deterministic filter of the GRU's own inputs and enters with stop-gradient, so E[y | h, b, a] = E[y | h, a]. PEARL trains its encoder by the critic loss. Ni et al. (arXiv 2401.08898, ICLR 2024) show that self-predictive (latent-prediction, ZP) objectives are what history representations should satisfy; reconstruction and likelihood are not needed. Both point the same way: if the belief is kept, train it for *value* or *self-prediction*, not emission likelihood. Even then it remains redundant for the TD fixed point, unless optimism or counterfactual use consumes it.

3. **Better objectives, if a context is kept:**
   - *Value-equivalent context* (Grimm et al., arXiv 2011.03506, NeurIPS 2020; VAML, Farahmand et al. AISTATS 2017 **[not re-verified]**): contexts are equivalent iff they induce the same Bellman backups. Train b so that Q_twin(h, b, a) residuals shrink, or so that contexts separate when their *upper-quantile* TD targets differ.
   - *Decision-relevant context* (DREAM): bottleneck the context to the information the optimal or optimistic policy needs.
   - *Bisimulation context* (HiP-BMDP, ICLR 2021; DBC, Zhang et al. ICLR 2021 **[not re-verified]**): distances between contexts equal differences in (team reward, next-context distribution), which ignores outcome channels with no consequence.
   - *Anti-collapse*: ESCP's determinant term, or TMCL's winner-take-all segment assignment instead of soft filtering.

4. **Bottom line:** the CAC ablation (91.8 without context vs 91.3 with) is what the literature predicts. The copula context is likelihood-trained, redundant, and never used counterfactually. Hysteretic leniency, not the context, does the work. CAC's context can become necessary only if it gates *where* optimism is applied (context-specific leniency) and is trained on a decision-relevant target.

---

## 6. Candidate method ideas where the context is necessary (with novelty verdicts)

**Requirement for "necessary":** the context must (i) be used counterfactually (evaluate or act under contexts other than the inferred one), (ii) be restricted to the teammate factor, and (iii) drop out cleanly. Removing it must remove the optimism target, so context-off reduces to IQL.

### Idea 1: TOC-Q, Teammate-Observable Counterfactual context

- **Context.** c is built *only* from teammate-attributable channels of the agent's own observation: relative positions and movements of visible teammates over a window. No rewards, returns, nature channels or own actions. It is trained with a self-predictive objective: predict teammates' future observed motion (ZP-style, Ni et al.).
- **Q-function.** Q(τ, c, a) is trained by ordinary TD on the realised c, so it is action-sensitive. Compare HC-RAC, whose twin is conditioned on its own outcome.
- **Optimism.** Upper quantile over a bank of *in-support* teammate contexts (IDAQ-style support filter), with double-Q decoupling. This is applied at the bootstrap and/or as a policy teacher.
- **Why it avoids luck.** Environment noise cannot enter c by construction, which is ESPER's independence by design. So max_c is optimism about teammates only.
- **Why it is necessary.** Without c there is nothing to maximise over, and the method reduces to IQL.
- **Scope limit (state it up front).** It requires teammates to be visible. On matrix games with hidden actions it reduces to IQL, consistent with the twin-games lemma.
- **Novelty: plausibly novel.** LIAM, ODITS, SOM and CLAM model teammates for *expected* best response, not optimism. RAC and DAC contexts include rewards/dynamics and hence environment luck. Must be checked against DAC's full text.

### Idea 2: Partner-filtered Dichotomy-of-Control RAC (PDoC-RAC)

- **Twin.** Keep the hindsight twin, but replace the bank max with DoC's machinery: a prior p(z|τ), a learned V(z), and a constraint that z is uninformative about the **per-step innovation** of nature-driven channels given (τ_t, a_t). z may still explain cross-step (persistent) structure, which is where teammate policy modes live.
- **CCA term.** Add z ⟂ a_t | τ_t to remove own exploration noise.
- **Novelty: novel as a DTDE adaptation.** No DoC/ESPER work in MARL found.
- **Theoretical risk.** Persistence separates teammate from nature only if teammate behaviour is temporally correlated. With i.i.d. ε-exploration it does not, so the gains would come from teammates' *conventions*, not their exploration noise.
- **Positioning.** A clean paper framing is possible: "RAC is DT; DoC fixes DT; DoC kills RO-optimism in DTDE; here is the partner-filtered middle".

### Idea 3: ESPER-relabelled RAC (cheapest test of the diagnosis)

- **Change.** Replace RAC's return bins by cluster-average returns, with clusters adversarially independent of local transitions given (o,a).
- **Prediction.** It equals IQL on climbing and penalty games (teammate information removed too). It improves on environment-noise-heavy tasks (MPP miscapture, stochastic climbing with a deterministic teammate).
- **Value: scientific, not a final method.** A two-run experiment that confirms or refutes section 5a.
- **Novelty: incremental.**

### Idea 4: Trajectory-wise multiple-choice Q heads with teammate-channel assignment (TMCL-Q)

- **Heads.** K Q-heads. Winner-take-all assignment of episode segments to the head that best predicts *teammate-channel* observations (TMCL). Hard assignment cannot go uniform, which fixes CCQ-P's collapse.
- **Optimism.** Upper quantile over heads, with ESCP's determinant term against head collapse.
- **Novelty: moderate.** TMCL has not been used in DTDE value learning. It overlaps with CCQ-P's "modes" idea, but the assignment signal differs (teammate observations instead of reward class).

### Idea 5: Value-equivalent CAC (repair, not a headline)

- **Change.** Replace the copula NLL by a value-equivalence or bisimulation loss, and use the belief to gate leniency per context.
- **Novelty: low to moderate.**
- **Necessity: weak.** The redundancy argument still applies unless the leniency gate cannot be learned without the context. Recommend only as an ablation.

### Mandatory controls for any of the above

- Context-off with a matched architecture.
- **Oracle context** (true teammate type, mode or action frequency).
- Context swap test.
- Nature-only-noise game, where the method must be risk-neutral.
- Return-level upper CVaR without context (from the debate).
- Hysteretic Q.
- RAC and DAC.

Pick testbeds where teammate information is hidden in the observation but persistent and decision-relevant (the Mon-Williams criterion). LBF sight 2 is a poor choice: teammates are visible and the oracle is likely redundant.

---

## Sources (verified this session)

PEARL arxiv.org/abs/1903.08254 · VariBAD arxiv.org/abs/1910.08348 · CaDM arxiv.org/abs/2005.06800 · TMCL arxiv.org/abs/2010.13303 · ESCP ojs.aaai.org/index.php/AAAI/article/view/20730 · FOCAL arxiv.org/abs/2010.01112 · CORRO arxiv.org/abs/2206.10442 · MerPO arxiv.org/abs/2202.02929 · BOReL proceedings.neurips.cc/paper/2021/hash/248024541dbda1d3fd75fe49d1a4df4d · IDAQ arxiv.org/abs/2305.19529 · ContraBAR arxiv.org/abs/2306.02418 · CSRO arxiv.org/abs/2311.03695 · UNICORN arxiv.org/abs/2402.02429 · Meta-DT arxiv.org/abs/2410.11448 · CausalCOMRL arxiv.org/abs/2502.00983 · CATAL ojs.aaai.org/index.php/AAAI/article/view/39200 · MetaSTAR arxiv.org/abs/2606.00780 · DREAM arxiv.org/abs/2008.02790 · HiP-BMDP arxiv.org/abs/2007.07206 · RvS arxiv.org/abs/2112.10751 · GDT arxiv.org/abs/2111.10364 · Brandfonbrener arxiv.org/abs/2206.01079 · Paster/ESPER arxiv.org/abs/2205.15967 · DoC arxiv.org/abs/2210.13435 · QDT arxiv.org/abs/2209.03993 · HCA arxiv.org/abs/1912.02503 · CCA arxiv.org/abs/2011.09464 · AD arxiv.org/abs/2210.14215 · DPT arxiv.org/abs/2306.14892 · AMAGO arxiv.org/abs/2310.09971 · S-ICQL arxiv.org/abs/2506.01299 · RAC neurips.cc/virtual/2025/poster/119882 · DAC arxiv.org/abs/2509.15519 · MAICC arxiv.org/abs/2511.10030 · SOM arxiv.org/abs/1802.09640 · LIAM arxiv.org/abs/2006.09447 · ODITS mlanthology.org/iclr/2022/gu2022iclr-online · CLAM arxiv.org/abs/2401.00132 · Partner modelling arxiv.org/abs/2505.17323 · ROMA arxiv.org/abs/2003.08039 · RODE arxiv.org/abs/2010.01523 · NAHT arxiv.org/abs/2404.10740 · Robinson et al. arxiv.org/abs/2106.11230 · Objective mismatch arxiv.org/abs/2002.04523 · Value equivalence arxiv.org/abs/2011.03506 · Self-predictive RL arxiv.org/abs/2401.08898.
