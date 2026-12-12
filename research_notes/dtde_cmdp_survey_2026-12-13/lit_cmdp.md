# Contextual / latent-context MDPs, and what they say when the "context" is other learning agents

Survey for the DTDE context-method programme (CAC, HC-RAC, CC-RAC). Written 2026-12-13.
Every paper below was checked by web search (title, authors, venue, arXiv id) unless marked
**[unverified]**. Where only the abstract was checked, mechanisms are described at abstract level.

---

## 0. One-paragraph answer

A belief or context that is a deterministic function of the same within-episode history the GRU sees
**cannot** improve the Bayes-optimal value, and in a TD learner it cannot even change the regression
target (E[y | h, f(h), a] = E[y | h, a]). The CMDP / BAMDP / meta-RL literature agrees with that, and
the empirical evidence agrees too: recurrent model-free RL matches or beats specialised belief/context
methods on 18 of 21 POMDP and meta-RL tasks (Ni et al., ICML 2022). A context helps in exactly four
situations:
1. It carries information the history does not: **cross-episode** information, when the latent persists
   across episodes; or training-time **privileged/hindsight** information.
2. It is used by an **operator that a context-free Q cannot express**: posterior or Thompson sampling
   with commitment, optimism over a set of contexts, or information-directed exploration.
3. It **regularises or speeds up** representation learning (sample efficiency only, not asymptotic value).
4. It enables **transfer** across tasks or partners.

CAC and CC-RAC use the context only as an extra Q input computed from the within-episode history, so
they fall in case 3 at best. That fits the null ablations. HC-RAC is in case 2: max over hindsight
contexts is a known operator. It is an information relaxation (hindsight optimisation), whose bias
does not shrink with data unless the context is constrained to exclude exogenous noise. The cleanest
route to a context that is *necessary* is a context that **persists across episodes** (the teammates'
current policy and convention) and is used by a **sampling or optimism operator**.

---

## 1. Single-agent formulations

### 1.1 Contextual MDP (CMDP): latent and observed variants
- **Hallak, Di Castro, Mannor, "Contextual Markov Decision Processes", arXiv:1502.02259 (2015).** Tuple
  ⟨C, S, A, M(c)⟩. The context is drawn per episode and is **hidden**; the learner seeks a policy that
  does well across contexts and gives algorithms that identify the latent contexts, with bounds for
  naive implementations. *Assumption:* the context is fixed within an episode. Identification relies
  on episodes being long enough for the contexts' models to separate.
- **Modi, Jiang, Singh, Tewari, "MDPs with Continuous Side Information", ALT 2018 (PMLR 83).** Here
  the context is **observed** at episode start and the MDP varies smoothly with it. PAC bounds are
  exponential in the context dimension, and the linear-mixture case is tractable via KWIK.
- **Modi & Tewari, "No-regret Exploration in Contextual RL", UAI 2020 (arXiv:1903.06187).** GLM-CMDPs,
  with optimistic and randomised (posterior-sampling-like) regret algorithms and a lower bound.
- **Levy & Mansour, "Learning Efficiently Function Approximation for Contextual MDP", arXiv:2203.00995.**
  Reduces CMDP learning to supervised ERM; gives sample complexity.
- **Levy & Mansour, "Optimism in Face of a Context: Regret Guarantees for Stochastic Contextual MDP",
  AAAI 2023 (arXiv:2207.11126).** Optimism over a function-approximation confidence set, per context.
  Regret depends on a **minimum-reachability** parameter p_min. Without reachability, regret degrades
  to roughly T^{3/4}.
- **Qian, Hu, Simchi-Levi, "Offline Oracle-Efficient Learning for Contextual MDPs" (2024)**
  [abstract-level verified via citing text; arXiv id not checked]. A near-optimal reduction to offline
  density estimation.
- **Foster, Kakade, Qian, Rakhlin, "The Statistical Complexity of Interactive Decision Making",
  arXiv:2112.13487.** The Decision-Estimation Coefficient (DEC) is necessary and sufficient. Its E2D
  algorithm covers contextual RL.

*Relevance.* Almost all CMDP regret theory assumes the context is **observed**. Its "optimism" is over
**epistemic** uncertainty about the model given the context, never over which context occurred. For
the user's setting, where the context is hidden and is other agents' policies, the relevant theory is
latent MDPs (§1.3) and BAMDPs (§1.4), not observed-context CMDP regret.

### 1.2 HiP-MDP, HM-MDP, DP-MDP: persistence structures
- **Doshi-Velez & Konidaris, "Hidden Parameter MDPs"** (IJCAI 2016; arXiv:1308.3513)
  [arXiv id and venue from memory; the framework itself is confirmed by Killian et al.]. Tasks are
  embedded by a low-dimensional hidden parameter θ that is fixed for an episode or task, and the
  dynamics are T(s'|s,a;θ).
- **Killian, Daulton, Konidaris, Doshi-Velez, "Robust and Efficient Transfer Learning with HiP-MDPs",
  NeurIPS 2017** (also a AAAI 2017 version without Daulton). Models θ and state uncertainty jointly
  with a Bayesian NN, and uses the model to transfer across tasks.
- **Choi, Yeung, Zhang, "An Environment Model for Nonstationary RL", NIPS 1999; "Hidden-Mode MDPs
  for Nonstationary Sequential Decision Making" (LNCS 1828, 2000); "Solving HM-MDPs", AISTATS 2001.**
  A hidden **mode** indexes an MDP and evolves as a Markov chain *within* an episode. It is a special
  case of a POMDP, learned with modified Baum-Welch. CAC's HMM filter is essentially an HM-MDP
  emission model.
- **Ren, Sootla, Jafferjee, Shen, Wang, Bou-Ammar, "RL in Presence of Discrete Markovian Context
  Evolution", ICLR 2022 (arXiv:2202.06557).** Uses a sticky HDP-HMM prior over an unknown number of
  contexts that switch abruptly within an episode, with variational inference. This is the closest
  single-agent analogue of CCQ-P's sticky HMM. **Its working assumption is that contexts are sticky
  and have distinguishable emissions**, which is exactly what failed on Pursuit.
- **Xie, Harrison, Finn, "Deep RL amidst Lifelong Non-Stationarity" (LILAC), arXiv:2006.10701; ICML
  2021 as "Deep RL amidst Continual Structured Non-Stationarity".** Introduces the **Dynamic-Parameter
  MDP (DP-MDP)**. The latent z is constant within an episode and evolves *between* episodes by an
  autonomous dynamical system, z_{k+1} ~ p(z_{k+1}|z_k). A sequential VAE infers z from past episodes
  and SAC conditions on it.

*Relevance.* DP-MDP is the right structural prior for "teammates are learning". The teammates'
parameters θ_{-i} are fixed within an episode (they update between gradient steps) and drift slowly
across episodes. LILAC shows a context helps exactly because it is computed from **previous
episodes**, which the reset recurrent state does not see.

### 1.3 Latent MDPs: identifiability and regret
- **Kwon, Efroni, Caramanis, Mannor, "RL for Latent MDPs: Regret Guarantees and a Lower Bound",
  NeurIPS 2021 (arXiv:2102.04939).** One of M MDPs is drawn per episode and never revealed.
  - **Lower bound:** Ω((SA)^M) episodes are needed even to approximate the optimal policy. This holds
    even when every MDP is deterministic.
  - **Upper bounds:** under a **separation** condition between the MDPs' dynamics, they get sublinear
    regret given a good initialisation. With PSR-style sufficiency plus **reachability**, the
    initialisation can be removed.
- **Kwon et al., "Reward-Mixing MDPs with Few Latent Contexts are Learnable", ICML 2023
  (arXiv:2210.02594).** Only the reward is latent, which is closest to "teammates change my reward
  but not my transitions".
- **Kwon, Mannor, Caramanis, Efroni, "RL in Latent MDPs is Tractable: Online Guarantees via
  Off-Policy Evaluation", arXiv:2406.01389.** The first sample-efficient LMDP algorithm without extra
  distributional assumptions. It uses **optimistic** exploration over LMDP models with a new LMDP
  coverage coefficient.
- **Du, Krishnamurthy, Jiang, Agarwal, Dudík, Langford, "Provably Efficient RL with Rich Observations
  via Latent State Decoding", ICML 2019 (arXiv:1901.09018).** Block MDP: every observation is emitted
  by exactly one latent state, so a perfect decoder exists. This is the opposite regime to the user's,
  because the latent here is *decodable from a single observation*.

*Relevance.* Three take-aways:
1. Latent contexts are **not identifiable in general** from short episodes. That is a formal relative
   of the "twin games" lemma.
2. The positive results always lean on **separation**, meaning the contexts induce distinguishable
   trajectory distributions within one episode, together with **episode length** large enough relative
   to the separation.
3. Even then, optimism is applied over the **model** (epistemic), not over the realised context.

### 1.4 BAMDPs, belief learning, and posterior sampling
- **Duff, "Optimal Learning: Computational Procedures for Bayes-Adaptive MDPs", PhD thesis, UMass
  2002.** The BAMDP augments the state with the posterior, and its Bayes-optimal policy trades off
  exploration optimally.
- **Ghavamzadeh, Mannor, Pineau, Tamar, "Bayesian RL: A Survey", FnTML 2015 (arXiv:1609.04436).**
- **Zintgraf et al., "VariBAD", ICLR 2020 (arXiv:1910.08348); JMLR 2021.** A VAE learns a posterior
  over the task latent from the history, and the policy conditions on the *posterior parameters* to
  approximate Bayes-optimal exploration. **The policy is trained on-policy across multiple episodes of
  the same task (a BAMDP horizon spanning several episodes).** The gain over RL² is in online return
  during adaptation, not asymptotically.
- **Humplik et al., "Meta RL as Task Inference", arXiv:1905.06424.** The belief is trained with
  **privileged task information**, available in training and not at test time. This is the clearest
  statement of *when* a separate belief helps: it injects information the RL loss would not otherwise
  extract.
- **Rakelly et al., "PEARL", ICML 2019 (arXiv:1903.08254).** Posterior over a context z, with **z
  sampled and held fixed for an episode** (posterior sampling) and updated across episodes. The
  context is necessary here because the exploration *operator* needs it.
- **Osband, Russo, Van Roy, "(More) Efficient RL via Posterior Sampling" (PSRL), NIPS 2013
  (arXiv:1306.0940).** Sample one MDP per episode and act optimally for it, giving Õ(τS√(AT)) regret.
- **Osband, Blundell, Pritzel, Van Roy, "Deep Exploration via Bootstrapped DQN", NIPS 2016
  (arXiv:1602.04621).** Deep PSRL proxy: one head is sampled per episode. **Its K heads are a discrete
  "context" whose only job is commitment.**
- **Russo & Van Roy, "Learning to Optimize via Information-Directed Sampling", NIPS 2014; Oper. Res.
  2018 (arXiv:1403.5556).** Chooses actions by the ratio of squared regret to information gain about
  the optimum.
- **Ni, Eysenbach, Salakhutdinov, "Recurrent Model-Free RL Can Be a Strong Baseline for Many POMDPs",
  ICML 2022 (arXiv:2110.05038).** A well-tuned recurrent off-policy agent beats the specialised
  methods on 18/21 environments, including meta-RL ones.
- **Subramanian, Sinha, Seraj, Mahajan, "Approximate Information State...", JMLR 23 (2022).** An AIS
  is a history compression that predicts reward and next AIS. Approximate AIS gives an approximate
  DP, so a context-prediction loss is valuable only insofar as it shapes the history representation.
- **Beck et al., "A Survey of Meta-RL", arXiv:2301.08028** (FnTML 2025 as "A Tutorial on Meta-RL").

### 1.5 Hindsight-conditioned values, and the bias of "max over hindsight"
- **Yoon, Fern, Givan, Kambhampati, "Probabilistic Planning via Determinization in Hindsight", AAAI
  2008.** Hindsight optimisation: sample futures, solve each deterministically, average the values.
  The result is an **upper bound**, E_ξ[max_π V(π;ξ)] ≥ max_π E_ξ[V(π;ξ)].
- **Brown, Smith, Sun, "Information Relaxations and Duality in Stochastic Dynamic Programs", Oper.
  Res. 58(4) 2010.** Relaxing non-anticipativity gives an upper bound. A "dual-feasible penalty" (zero
  for non-anticipative policies) restores tightness, and strong duality holds.
- **Paster, McIlraith, Ba, "You Can't Count on Luck: Why Decision Transformers and RvS Fail in
  Stochastic Environments", NeurIPS 2022 (arXiv:2205.15967).** Conditioning on achieved return
  conflates skill with luck. **ESPER** clusters trajectories so that the conditioning variable (the
  cluster's average return) is independent of environment stochasticity.
- **Yang, Schuurmans, Abbeel, Nachum, "Dichotomy of Control", ICLR 2023** (title and venue verified;
  authors from memory). Future-conditioned learning with a mutual-information constraint, so that the
  latent future encodes only what the policy controls and not environment randomness.
- **Harutyunyan et al., "Hindsight Credit Assignment", NeurIPS 2019 (arXiv:1912.02503); Mesnard et
  al., "Counterfactual Credit Assignment in Model-Free RL" (arXiv:2011.09464).** Hindsight statistics
  used for credit, constrained so that they do not leak the action's own effect.
- **Zhang, Li, Ozdaglar, Shamma, Zardini, "Optimism as Risk-Seeking in MARL", arXiv:2509.24047
  (2025).** Optimistic values are the dual of convex risk measures: a sup over reweighted distributions
  with a divergence penalty. Gives decentralised optimistic actor-critic algorithms.
- **Lauer & Riedmiller, "An Algorithm for Distributed RL in Cooperative Multi-Agent Systems", ICML
  2000** (verified via citing papers). Optimistic independent Q (update only upward) converges to the
  joint optimum in **deterministic** cooperative games.

---

## 2. Multi-agent: partners as latent contexts

Each entry below is tagged **[FIXED]** (partner policy fixed or drawn from a fixed pool),
**[REACTIVE]** (partner changes in response to the ego agent by a stationary rule), or **[CO-LEARN]**
(partner is itself an RL learner updating during interaction).

### 2.1 Type-based reasoning and ad hoc teamwork
- **Albrecht, Crandall, Ramamoorthy, "Belief and Truth in Hypothesised Behaviours", AIJ 235 (2016),
  arXiv:1507.07688. [FIXED]** Harsanyi-Bellman Ad Hoc Coordination (HBA) is a posterior over
  hypothesised types inside a stochastic Bayesian game. The paper studies the effect of priors, wrong
  hypothesis spaces, and statistical tests for whether a type is correct.
- **Barrett, Rosenfeld, Kraus, Stone, "Making Friends on the Fly: Cooperating with New Teammates" (PLASTIC),
  AIJ 2016/17. [FIXED]** A library of past teammates, with Bayesian selection among models or
  policies. Its key assumption is that new teammates resemble a library member.
- **He, Boyd-Graber, Kwok, Daumé III, "Opponent Modeling in Deep RL" (DRON), ICML 2016.
  [FIXED/mixture]** A DQN conditioned on an opponent embedding, by concatenation or mixture-of-experts.
  It is the earliest deep Q-learning analogue of "Q(h, c, a)".
- **Raileanu, Denton, Szlam, Fergus, "Modeling Others using Oneself" (SOM), ICML 2018. [FIXED goal,
  co-trained]** Infers the partner's hidden goal by running one's own policy, online within an episode.
- **Rahman, Höpner, Christianos, Albrecht, "Towards Open Ad Hoc Teamwork Using Graph-based Policy
  Learning" (GPL), ICML 2021. [FIXED]** Graph-network agent models plus a joint-action value model.
- **Papoudakis, Christianos, Albrecht, "Agent Modelling under Partial Observability for Deep RL"
  (LIAM), NeurIPS 2021. [FIXED]** An encoder over **local** trajectory, trained in training to
  reconstruct the modelled agents' observations and actions. Evaluated on LBF and predator-prey. The
  authors list non-reactive partners as a limitation. *Directly relevant:* LIAM's gain comes from
  **privileged reconstruction targets** (others' obs and actions), which the user's DTDE forbids.
- **Gu, Zhao, Hao, An, "Online Ad Hoc Teamwork under Partial Observability" (ODITS), ICLR 2022.
  [FIXED pool]** A latent teammate variable learned from the team's experience, with an
  information-based regulariser to infer a proxy from local observations.
- **Zhang et al., "Fast Teammate Adaptation in the Presence of Sudden Policy Change" (Fastap), UAI
  2023 (arXiv:2305.05911). [FIXED pool, switching within episode]** Teammate policies clustered by
  a Chinese Restaurant Process, with the inferred identity used as context.
- **Gmytrasiewicz & Doshi, "A Framework for Sequential Planning in Multi-Agent Settings" (I-POMDP),
  JAIR 24 (2005).** Models of others are included in the state, generalising types in Bayesian games.
- **Foerster et al., "Bayesian Action Decoder", ICML 2019.** A public belief over private features,
  updated from observed actions. Needs a common-knowledge public agent, so it is CTDE.
- **Amato & Oliehoek, "Scalable Planning and Learning for Multiagent POMDPs", AAAI 2015.** BA-MPOMDP,
  a Bayes-adaptive MAS that assumes centralised (communicating) control.

### 2.2 Latent partner strategy with dynamics (closest to "teammates are learning")
- **Xie, Losey, Tolsma, Finn, Sadigh, "Learning Latent Representations to Influence Multi-Agent
  Interaction" (LILI), CoRL 2020 (arXiv:2011.06619). [REACTIVE]** The partner's latent strategy z is
  **constant within an episode and changes between episodes** as a function of the previous
  interaction. The ego agent learns an encoder z_k = E(τ_{k-1}) and a latent dynamics model, conditions
  its policy on the predicted z_{k+1}, and learns to *influence* it. The environment is a sequence of
  HiP-MDPs.
- **Wang, Shih, Xie, Sadigh, "Influencing Towards Stable Multi-Agent Interactions", CoRL 2021
  (arXiv:2110.08229). [REACTIVE]** Steers the partner's latent strategy toward **stability** to reduce
  non-stationarity.
- **Zintgraf, Devlin, Ciosek, Whiteson, Hofmann, "Deep Interactive Bayesian RL via Meta-Learning"
  (MeLIBA), AAMAS 2021 ext. abstract (arXiv:2101.03864). [FIXED pool, with temporal latents]**
  Hierarchical VAE with *permanent* and *temporal* latents for the other agent. The policy conditions
  on the approximate belief.
- **Shih, Sawhney, Kondic, Ermon, Sadigh, "On the Critical Role of Conventions in Adaptive Human-AI
  Collaboration", ICLR 2021 (arXiv:2104.02871). [FIXED partners]** Separates rule-dependent from
  convention-dependent representations. Conventions are the partner-specific latent.
- **Zheng et al., "A Deep Bayesian Policy Reuse Approach Against Non-Stationary Agents" (deep BPR+),
  NeurIPS 2018. [switching among a fixed set]** A belief over which opponent policy is active, with
  policy reuse.

### 2.3 Co-learning partners (the user's actual regime)
- **Hernandez-Leal, Kaisers, Baarslag, Munoz de Cote, "A Survey of Learning in Multiagent
  Environments: Dealing with Non-Stationarity", arXiv:1707.09183.** A five-level taxonomy: ignore,
  forget, respond to target, learn models, theory of mind. Also Papoudakis et al., arXiv:1906.04737.
- **Foerster, Nardelli, Farquhar, Afouras, Torr [Torr from memory], Kohli, Whiteson, "Stabilising
  Experience Replay for Deep MARL", ICML 2017 (arXiv:1702.08887). [CO-LEARN]** A **fingerprint**
  (ε, training iteration) is appended to the Q input so that replayed transitions are disambiguated
  by the teammates' learning stage. *This is literally "a context that persists across episodes and
  is not in the history"*, and it works with hand-crafted features.
- **Kim et al., "A Policy Gradient Algorithm for Learning to Learn in MARL" (Meta-MAPG), ICML 2021.
  [CO-LEARN]** Differentiates through the partners' learning updates.
- **Kim et al., "Influencing Long-Term Behavior in MARL" (FURTHER), NeurIPS 2022 (arXiv:2203.03535).
  [CO-LEARN]** An **active Markov game**: the other agents' policy parameters are part of the state
  and evolve by their learning rule. Optimises average reward over the limiting policies.
- **Weis et al., "Multi-agent cooperation through in-context co-player inference", arXiv:2602.16301
  (Feb 2026).** Decentralised RL on sequence models against diverse co-players yields in-context best
  responses. The abstract does not say whether co-players learn during training.
- **Mahajan, Rashid, Samvelyan, Whiteson, "MAVEN", NeurIPS 2019. [CTDE]** A latent sampled per
  episode by a hierarchical policy conditions all agents' Q, giving **committed, episode-long joint
  exploration modes**. It is the CTDE version of "context as exploration coordinator", and it needs a
  shared latent.
- **Dimakopoulou & Van Roy, "Coordinated Exploration in Concurrent RL" (seed sampling), ICML 2018;
  Dimakopoulou, Osband, Van Roy, NeurIPS 2018.** Requirements: adaptivity, commitment, diversity.
  Naive per-agent PSRL or optimism fails. **These are concurrent agents in separate copies of one MDP
  that share data**, not a joint game, so the setting differs.
- **Tian et al., "ROMMEO", IJCAI 2019; Wen et al., "Probabilistic Recursive Reasoning for MARL"
  (PR2), ICLR 2019** (PR2 title and venue verified through a reference list only). Opponent models
  with max-entropy or recursive reasoning. They need the opponents' actions, so they are not DTDE.

**Gap.** Almost all latent-partner methods assume a **fixed or reactive partner**, and most use
privileged access to partner actions and observations in training. Co-learning is handled either by
hand-crafted fingerprints (Foerster 2017), by differentiating through partners' updates (Meta-MAPG,
FURTHER; these need partner gradients or models), or by CTDE latents (MAVEN). I found **no**
value-based DTDE method in which each agent infers a cross-episode latent of its co-learning
teammates purely from its own (obs, action, team reward) stream. Searches for decentralised posterior
sampling found only communication-based or bandit or LQ variants.

---

## 3. When does conditioning on an inferred context strictly help?

Let h_t be agent i's within-episode history and H^{<k} its previous episodes. Let z be the latent:
teammates' policy parameters, convention, or exploration state.

**Proposition (no free lunch).** If c_t = f(h_t) for a measurable f, then
- the Bayes-optimal values agree, V*(h_t) = V*(h_t, c_t); and
- for any replay distribution D, the regression target agrees, argmin_Q E_D[(y - Q(h,c,a))²] = E_D[y | h, a].

So c can only change the learned Q through function-class or optimisation effects. This is the CAC
finding, and it is implicit in Ni et al. 2022 and the AIS framework.

A context strictly helps when **one** of the following holds:

| Mechanism | Formal condition | Literature |
|---|---|---|
| (A) Cross-episode information | I(z; H^{<k} \| h_t^{(k)}) > 0. This needs z to persist across episodes (mixing time of z across episodes > 1) and the GRU to be reset each episode. | LILAC (DP-MDP), LILI, VariBAD multi-episode BAMDP, fingerprints |
| (B) Replay disambiguation | D is a mixture over teammate eras e, and E_D[y \| h, a] ≠ E[y \| h, a, e_now]. A context c ≈ e removes the stale-mixture bias. | Foerster 2017 fingerprints |
| (C) Privileged / hindsight supervision | c is trained on targets not in h_t (others' actions, true task, the episode's future). | Humplik 2019, LIAM, ODITS, RAC/HC-RAC |
| (D) Operator needs it | Acting or bootstrapping uses sample-and-commit (PSRL, PEARL, bootstrapped heads, MAVEN), max over a context set (UCRL-style optimism, Lauer-Riedmiller), or IDS. | §1.4, §2.3 |
| (E) Sample efficiency | An auxiliary prediction loss shapes the recurrent state (AIS). There is no asymptotic gain. | AIS, VariBAD vs RL² |

The user's results line up with this table. CAC and CC-RAC at best get (E), which their ablations
show to be zero; the context-off control beats every context variant on LBF. HC-RAC's one win
(Pursuit p = -1) comes from (C) plus (D).

---

## 4. Implications for the user's methods

### (a) When can a CAC / CC-RAC context carry information the GRU cannot use?

**Precise statement.** Let the GRU state be g_t = G(h_t^{(k)}), reset at each episode, and let the
context be c_t = F(·). The context-conditioned learner Q(g_t, c_t, a) can have a *different TD fixed
point* from Q(g_t, a) **only if** c_t ∉ σ(h_t^{(k)}). That means c_t must depend on at least one of:
- (i) data from **other episodes**, i.e. a cross-episode memory or the replay-time era of the
  transition;
- (ii) the **future** of the current episode (hindsight) during training;
- (iii) an **exogenous random seed**, i.e. sampling.

Even with (i), the gain at *acting* time is non-zero only if the latent persists across episodes
(I(z_k; H^{<k}) > 0) **and** the current prefix does not already reveal it (I(z_k; H^{<k} | h_t) > 0).
The second condition fails late in long episodes where teammates are visible, as in LBF and SMAX.

- **CAC** builds its HMM belief from h_t alone: b_t = filter(h_t). It satisfies none of (i)–(iii).
  ⇒ **It provably cannot change the fixed point.** This is consistent with the K=1 ablation.
- **CC-RAC** builds c_t by attention-pooling within-prefix CORRO embeddings: again a function of h_t.
  The CVAE negatives only shape *what* is encoded, not *which information* is available. ⇒ It is
  limited to (E). Ni et al. predict parity, and the result is worse because the extra input adds
  variance. The negative probe R² for teammate level fits: the GRU already sees levels in LBF
  observations, so the encoder has no unique signal to carry. CC-RAC's optimism over a context *bank*
  (KAPPA, ACT_MAX) does reach (i), because the bank holds other episodes' contexts. However, Q was
  trained with c = f(h), so Q(h, c', a) for a foreign c' is off-distribution extrapolation. That
  explains why swapping contexts changes return by only 0.002: the network learned to ignore c.
- **HC-RAC** uses (ii), since the twin context is the episode's own hindsight, and its teacher uses
  (i) through the FIFO bank. This is the only one of the three that is structurally able to matter.

### (b) Is "max over hindsight contexts" a known operator, and what is its bias?

Yes, it is two known operators depending on what c encodes.

1. **If c contains exogenous outcome information** (return bins, as in RAC; return features plus
   trajectory embedding, as in HC-RAC), then max_c Q_twin(τ, c, a) is **hindsight optimisation, an
   information relaxation** (Yoon et al. 2008; Brown-Smith-Sun 2010). Its upward bias is the expected
   value of perfect information about the relaxed variable, and **it does not vanish with data**,
   because it is aleatoric, not epistemic. This is the "you can't count on luck" failure (Paster et al.
   2022). The HC-RAC docstring observation also follows: given c, Q barely depends on the action, so
   the max picks noise. That is what one expects once c already encodes the outcome, since the outcome
   screens off the action. Brown-Smith's remedy is a dual-feasible **penalty**: subtract the
   martingale term E[Q(τ,c,a) | τ, a] - Q(τ,c,a). With the exact penalty the operator collapses to the
   unconditional value. With a partial penalty it becomes a tunable optimism. The penalised-relaxation
   view gives HC-RAC a principled "optimism knob" that is better than a KL-weight heuristic.

2. **Mixture or risk view.** Write P(Z | τ, a) = Σ_c p(c|τ) P(Z | τ, a, c) and assume every context
   in the bank has mass at least α. Then each P(·|τ,a,c) is a reweighting with density ratio at most
   1/α, so **max_c E[Z | τ, a, c] ≤ upper-CVaR_α(Z | τ, a)**. Equality holds when the context set
   contains the upper α-tail event itself, **which is exactly what RAC's return bins are**. Hence
   RAC's teacher ≈ return-level upper-CVaR optimism at a level set by the bin mass. This formally
   supports the debate's conclusion that upper-CVaR of return is a *mandatory* baseline: RAC is
   (approximately) a special case of it. The dual representation in Zhang et al. 2025 (optimism =
   divergence-penalised sup over reweightings) makes the bank-max a hard-constraint version of an
   entropic-risk optimistic value.

3. **If c encodes *only* teammate behaviour** (the intended semantics), then max_c is a generalisation
   of **Lauer-Riedmiller distributed Q-learning**: optimism over partners' actions, restricted to the
   partner-policy component of the mixture. Its bias relative to the coordinated optimum is zero iff:
   - (1) the environment's own stochasticity is not captured by c; and
   - (2) the maximising context is *jointly realisable*, i.e. all agents can simultaneously commit to
     the behaviours that the max assumes.

   Condition (1) is exactly the ESPER / Dichotomy-of-Control independence requirement. Nothing in
   HC-RAC's TCL embedding or its cosine return features enforces it, and the return features violate
   it by construction.

So HC-RAC's operator is a known biased relaxation. Its Pursuit win is consistent with Pursuit being
nearly deterministic given teammates, where hindsight bias ≈ teammate optimism. Its collapse on MPP
no-respawn (stochastic prey movement) and on LBF (random spawns) fits the bias predicted by the
information-relaxation view.

### (c) Identifiability conditions in the user's environments

| Env | Within-episode separability of teammate latent | Persistence of latent | Obs reveal teammates? | Verdict |
|---|---|---|---|---|
| Climbing / penalty (deterministic) | Episode length 1, so there is no within-episode history | Teammate *policy* persists across many episodes (slow learning). Teammate *ε-exploration* is iid per episode. | No, but r reveals a_j if payoff entries in a row are distinct | Policy-level z is identifiable cross-episode. The only possible context is cross-episode (mechanism A/B). |
| Partially / fully stochastic climbing | None | As above | No; r is a mixture | **Twin-games lemma**: per-episode teammate exploration is not separable from env noise within a stationary window. Only drift across training separates them. LMDP lower bound in spirit. |
| MPP (no-respawn, miscapture P) | Partial: nearby predators are visible within sight; miscapture depends on teammate adjacency | Teammate competence and exploration level persist across episodes. Exploration *events* are iid per step (mixing time 1). | Partially | The HMM-style within-episode mode the user modelled has mixing time ≈ 1 step and is not separable (so CAC/CCQ-P beliefs go uniform). The persistent factor (teammate policy stage) is cross-episode. |
| Pursuit / StagHunt | As MPP. The emission (reward class given own transition) is ~deterministic (NLL 0.03), so there is no separation. | Same | Partially | Same as MPP. Near-determinism is why hindsight optimism ≈ teammate optimism here. |
| LBF | Levels and positions of teammates in sight are in the obs | Episode-level layout is random; the teammate policy persists across episodes | **Yes**, within sight | A within-episode context is redundant with obs (Block-MDP-like). Only cross-episode z remains. |
| SMAX | Allies visible; enemy policy is a fixed heuristic | Teammate policy persists across episodes | Yes | Same as LBF. |

**Central diagnosis.** CAC, CCQ-P and CC-RAC model a **within-episode, sticky** latent: an HM-MDP or
sticky HDP-HMM structure in the style of Choi 1999 and Ren 2022. In co-learning DTDE, however, the
hidden factor that actually matters splits into two parts:
- a **non-persistent** part: teammates' ε-exploration *events*, iid per step and not identifiable,
  which is the twin-games lemma again;
- a **cross-episode persistent** part: the teammates' current greedy policy and convention, which is
  DP-MDP structure in the style of LILAC and LILI.

The methods model the wrong one of the two. The persistent part is identifiable (it accumulates
evidence across episodes) but invisible to a GRU that is reset each episode.

---

## 5. Candidate method ideas where the context is necessary

Each is grounded in §1–2. Novelty verdicts are honest guesses from the searches above, not exhaustive.

### Idea 1: Cross-episode teammate-era context with anticipatory bootstrapping ("learned fingerprint + LILI dynamics")
- **Mechanism.**
  - Each agent keeps an episode-level encoder c_k = E(τ_{k-M..k-1}) over its *own* last M episodes:
    obs, actions, team reward. It is trained to predict the next episode's reward-given-own-action
    statistics. That makes it a DP-MDP latent learned from local data.
  - Store c_k with every transition. Train Q(h, c_k, a) on replay, so the TD target is disambiguated
    by era (mechanism B).
  - At acting and bootstrapping time, use ĉ_{k+1} = g(c_k), a learned latent drift model (LILAC / LILI
    style). The agent then values actions under *where teammates are heading*, not under the
    replay-averaged past.
- **Why necessary.** Information is not in h_t (condition (i)). Turning c off reduces the method to
  IQL with a stale replay mixture.
- **Risks.**
  - Must beat the ε / iteration fingerprint (Foerster 2017), which is a mandatory baseline.
  - The gain may be confined to the replay-staleness regime.
- **Novelty: moderate.** Learned fingerprints with predicted drift, in DTDE with co-learners, from
  local data only, were not found. The components (fingerprints, LILAC, LILI) are known. It is
  publishable only if it clearly beats ε-fingerprint and hysteretic baselines on MPP and Pursuit.

### Idea 2: Posterior sampling over teammate-convention contexts (decentralised PSRL/PEARL over conventions)
- **Mechanism.**
  - K convention heads Q_k(h, a), or Q(h, c, a) with c a discrete or continuous convention code.
  - Each agent keeps a **cross-episode** posterior p_k(c) over which convention the team is in. It is
    updated from episode-level likelihoods of its own outcome statistics under each head's predicted
    returns.
  - **Each episode, sample c ~ p_k and commit** (act greedily w.r.t. Q(·, c, ·) for the whole
    episode). Heads are trained on episodes weighted by responsibility (EM).
  - Committing makes each agent stationary within an episode, which by the stability argument of Wang
    et al. 2021 cleans up teammates' learning signal. Posterior concentration across agents acts as a
    decentralised convention-selection dynamic, akin to Bayesian fictitious play with Thompson
    sampling.
- **Why necessary.** The sample-and-commit operator cannot be expressed without c (mechanism D).
- **Risks.**
  - Without shared randomness, agents may sample incompatible conventions. Seed sampling
    (Dimakopoulou & Van Roy) shows naive per-agent PSRL fails when coordination is needed.
  - Reduces to bootstrapped DQN if the attribution step adds nothing. Independent bootstrapped DQN is
    a mandatory baseline.
  - MAVEN is the CTDE analogue.
- **Novelty: moderate.** Type-based reasoning (HBA/PLASTIC) with co-learning teammates and no partner
  library is unstudied as far as found. The key demo would be climbing or penalty games, where only
  cross-episode context exists.

### Idea 3: Teammate-only hindsight context with an information-relaxation penalty (repair HC-RAC)
- **Mechanism.** Keep HC-RAC's twin and bank-max teacher, but change two things.
  - (1) Constrain the hindsight context to be **independent of exogenous env noise**, using an
    ESPER-style clustering or a DoC-style MI penalty. Concretely, c is trained so that a c-conditioned
    model of *env-only* transitions (own obs → own next obs, with teammate-attributable features masked)
    gains no likelihood from c.
  - (2) Replace the raw max with a **penalised relaxation**, max_c [Q(τ,c,a) - λ·(Q(τ,c,a) - E_c Q(τ,c,a))],
    following Brown-Smith-Sun. λ = 1 recovers the unconditional value, and λ = 0 recovers RAC.
  - The result is optimism over teammate behaviour only: Lauer-Riedmiller generalised to stochastic
    environments.
- **Why necessary.** The context defines the ambiguity set. Without it, only return-level CVaR remains,
  which the debate made the baseline.
- **Risks.**
  - In one-step games teammate exploration and env noise are not separable (twin games), so gains
    must come from multi-step environments with persistence (MPP, Pursuit).
  - The env-only model needs a partition of the observation into self and teammate parts. In grid
    worlds that is available, since teammate positions are in obs.
- **Novelty: moderate-to-good** for the theory link: RAC as upper-CVaR, HC-RAC as an information
  relaxation, a penalty as a principled knob. No prior work was found that connects these.

### Idea 4: Information-directed exploration over the teammate-era latent
- **Mechanism.** Choose exploratory episodes by the IDS ratio, using information gain about the
  cross-episode teammate latent (Idea 1's c), so each agent explores when teammates' policy is
  uncertain and exploits when it is identified.
- **Novelty:** likely novel in DTDE, but heavy machinery and hard to make work with deep Q.
  **Speculative.** Treat it as an ablation axis of Idea 1 or 2, not a paper on its own.

### Recommended framing for ICML 2027

> "In co-learning DTDE the hidden factor that matters is not a within-episode mode but a
> **cross-episode** teammate latent (DP-MDP), which a reset recurrent Q cannot see. We infer it from
> local data and use it in an operator (sampling or penalised optimism) that a context-free Q cannot
> express."

This turns the user's negative results into the motivating theory:
- the no-free-lunch proposition, plus the CAC and CC-RAC ablations;
- twin games, plus the LMDP lower bound;
- the information-relaxation view of RAC and HC-RAC.

Mandatory baselines: ε / iteration fingerprint, independent bootstrapped DQN, return upper-CVaR, and
hysteretic / lenient Q.

---

## Sources (all checked 2026-12-13)
- Hallak et al. CMDP: https://arxiv.org/abs/1502.02259
- Modi et al. ALT 2018: https://proceedings.mlr.press/v83/modi18a.html ; Modi & Tewari UAI 2020: https://proceedings.mlr.press/v124/modi20a.html
- Levy & Mansour: https://arxiv.org/abs/2203.00995 ; https://arxiv.org/abs/2207.11126
- Foster et al. DEC: https://arxiv.org/abs/2112.13487
- Killian et al. HiP-MDP: https://proceedings.neurips.cc/paper/2017/hash/2227d753dc18505031869d44673728e2-Abstract.html
- Choi et al. HM-MDP: https://papers.nips.cc/paper/1999/hash/e8d92f99edd25e2cef48eca48320a1a5-Abstract.html ; https://proceedings.mlr.press/r3/choi01a.html
- Ren et al. ICLR 2022: https://arxiv.org/abs/2202.06557
- LILAC: https://arxiv.org/abs/2006.10701 ; https://proceedings.mlr.press/v139/xie21c
- Kwon et al. LMDP: https://arxiv.org/abs/2102.04939 ; https://arxiv.org/abs/2210.02594 ; https://arxiv.org/abs/2406.01389
- Block MDP: https://arxiv.org/abs/1901.09018
- Duff thesis: https://scholarworks.umass.edu/dissertations/AAI3039353 ; Bayesian RL survey: https://arxiv.org/abs/1609.04436
- VariBAD: https://arxiv.org/abs/1910.08348 ; Humplik: https://arxiv.org/abs/1905.06424 ; PEARL: https://arxiv.org/abs/1903.08254
- PSRL: https://arxiv.org/abs/1306.0940 ; Bootstrapped DQN: https://arxiv.org/abs/1602.04621 ; IDS: https://arxiv.org/abs/1403.5556
- Ni et al.: https://arxiv.org/abs/2110.05038 ; AIS: https://jmlr.org/papers/v23/20-1165.html ; meta-RL survey: https://arxiv.org/abs/2301.08028
- Hindsight optimisation: https://mlanthology.org/aaai/2008/yoon2008aaai-probabilistic ; Information relaxations: https://pubsonline.informs.org/doi/10.1287/opre.1090.0796
- ESPER: https://arxiv.org/abs/2205.15967 ; DoC: https://iclr.cc/virtual/2023/poster/10943 ; HCA: https://arxiv.org/abs/1912.02503 ; CCA: https://arxiv.org/abs/2011.09464
- Optimism as risk-seeking: https://arxiv.org/abs/2509.24047
- HBA: https://arxiv.org/abs/1507.07688 ; PLASTIC: https://www.cs.utexas.edu/~AustinVilla/papers/AIJ16-Barrett.pdf ; DRON: https://proceedings.mlr.press/v48/he16.html
- SOM: https://arxiv.org/abs/1802.09640 ; GPL: https://arxiv.org/abs/2006.10412 ; LIAM: https://arxiv.org/abs/2006.09447 ; ODITS: https://arxiv.org/abs/2201.03538 ; Fastap: https://arxiv.org/abs/2305.05911
- I-POMDP: https://arxiv.org/abs/1109.2135 ; BAD: https://arxiv.org/abs/1811.01458 ; BA-MPOMDP: https://ojs.aaai.org/index.php/AAAI/article/view/9439
- LILI: https://arxiv.org/abs/2011.06619 ; Stable influence: https://arxiv.org/abs/2110.08229 ; MeLIBA: https://arxiv.org/abs/2101.03864 ; Conventions: https://arxiv.org/abs/2104.02871 ; deep BPR+: https://proceedings.neurips.cc/paper/2018/hash/85422afb467e9456013a2a51d4dff702-Abstract.html
- Non-stationarity survey: https://arxiv.org/abs/1707.09183 ; Fingerprints: https://arxiv.org/abs/1702.08887 ; Meta-MAPG: https://arxiv.org/abs/2011.00382 ; FURTHER: https://arxiv.org/abs/2203.03535
- In-context co-player inference: https://arxiv.org/abs/2602.16301 ; MAVEN: https://arxiv.org/abs/1910.07483 ; Seed sampling: https://arxiv.org/abs/1802.01282
- ROMMEO: https://arxiv.org/abs/1905.08087 ; Lauer & Riedmiller (via citing papers): https://arxiv.org/abs/2311.01953
