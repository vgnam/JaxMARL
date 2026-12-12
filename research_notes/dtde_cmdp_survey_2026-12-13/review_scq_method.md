# Adversarial review: SCQ (Stationarizing-Context Q-learning)

*Reviewer pass, 2026-12-13. Read-only: no training was run. Reviewed: `scq_proposal.md`, built on `00_context.md`, `README.md`, `lit_dtde.md`, `lit_cmdp.md` and `lit_context.md`, plus the IQL presets in `baselines/QLearning/config/alg/ql_rnn_*.yaml`. I opened the abstract page of every paper cited below. Details I take from a paper's full text or from memory, not from its abstract page, are marked [full text] or [unverified].*

---

## 0. Bottom line

- **Verdict:** not accept-worthy as a standalone method paper in its current form. The analysis is worth keeping, but there are three blocking problems.
  1. **The fingerprint already does the job.** In synchronous DTDE self-play, the hand-crafted fingerprint (update index k, ε) is *already* an exact, exogenous, cross-episode and sufficient era label. Every agent knows it with no communication. SCQ's learned c_k is a noisy re-parametrisation of k. It can beat the fingerprint only if the teammates' kernel *returns* to an earlier state, and nobody has shown that this happens on the user's benchmarks (§2, F1).
  2. **SCQ points at the wrong pathology.** It best-responds more exactly to the current, exploring teammates. On relative-overgeneralisation (RO) benchmarks that best response *is* the bad equilibrium. Every headline benchmark the user has (climbing/penalty, MPP with P≥0.3, Pursuit p<0, LBF-coop) is RO- or coordination-dominated, so SCQ has no plausible win there (F2).
  3. **The "context is necessary" claim does not survive a recency baseline.** Props 7–8 compare SCQ against IQL with a *large* buffer. IQL with a small or recency-weighted buffer also removes the Example 3b bias, without any context. With finite data, SCQ's "now" slice has *no* training data, so its bias comes back as interpolation error in c (F3).
- **Novelty: moderate-to-low.** Each part has a direct precedent:
  - era-labelled replay conditioning: Foerster et al. 2017;
  - DTDE, cross-episode teammate-policy context computed from the steps *before the last update*: Zhai et al., IJCAI 2023. **This paper is not in the earlier surveys and is the closest threat;**
  - latent from previous episodes with off-policy relabelling: LILAC;
  - pooling recurring contexts: RL-CD, MOLe;
  - drift forecasting: TRIO, Prognosticator;
  - "the local task is a contextual MDP whose context is the joint policy": RAC and DAC framing.

  The combination that is new is: learned *only* from own (o, a, r, o') with no teammate actions, plus era-consistent bootstrapping, plus the bias theory. A reviewer will read it as "a learned Foerster fingerprint" unless kernel recurrence is shown and exploited.
- **Recommendation:** fold SCQ's theory (Props 3, 4, 5, 7) and its era-consistent relabelling into the ECO-Q line (README §4) or the "when is context necessary" analysis paper (README §4.5). If a context method is wanted at all, use an exogenous context that is *decorrelated from training time* (see V2: a publicly scheduled ε / exploration context), not a learned era summary.

---

## 1. Novelty against prior work

The threat level is about SCQ's *core claim*: an era context, learned from own past episodes, that conditions Q, with replay relabelled by era.

| # | Work (verified) | What it does | What SCQ adds | Threat |
|---|---|---|---|---|
| 1 | **Foerster et al., "Stabilising Experience Replay for Deep MARL", ICML 2017** (arXiv 1702.08887) | IQL with replay; each transition carries a fingerprint (training iteration e, ε) that the Q-network conditions on, so the teammates' training stage is disambiguated per sample. Inspired by hyper-Q, but rejects conditioning on teammates' weights as too high-dimensional. The authors note that after convergence the network must map many fingerprints to one value [full text, ar5iv]. Test-time fingerprint value is not discussed [full text]. | A *learned* context with a kernel metric, so distant eras with similar kernels can be pooled. That metric is the only property (iv) the fingerprint lacks; the fingerprint satisfies (i)–(iii) exactly in synchronous self-play. | **High** |
| 2 | **Zhai, Peng, Su, Tian, "Dynamic Belief for Decentralized Multi-Agent Cooperative Learning", IJCAI 2023** | Fully decentralised: no shared model or replay. Each agent learns a belief embedding of teammates' *current* policies. It uses attention over historical steps from recent episodes; the paper says roughly that the most recent 800 steps before the last optimization are the reference histories [full text]. Belief PPO conditions policy and value on it. Trained by predicting *visible* teammates' actions. SMAC. | No teammate-action supervision (pure own (o, a, r, o')); value-based off-policy with replay relabelling; era-consistent bootstrap; theory. **Not in `lit_*.md`. It must be cited and probably run as a baseline (its loss needs teammates' actions, which SMAX obs do expose for visible allies).** | **High** (mechanism) |
| 3 | **Xie, Harrison, Finn, LILAC, ICML 2021** (PMLR 139; arXiv 2006.10701) | Single-agent lifelong non-stationarity: latent environment representation from "current and past experience"; off-policy RL conditioned on it. [full text, unverified detail: z_i inferred from episode i−1, with a latent-dynamics prior.] | Multi-agent co-learning, era = update, kernel-sufficiency theory. The proposal itself names LILAC as nearest. | **High** (conceptual) |
| 4 | **Li, Bao, Gao, RAC, NeurIPS 2025**; **DAC, arXiv 2509.15519** | RAC: the local task is a contextual MDP whose contexts "correspond to different joint policies", assuming the joint policy changes only between episodes; context = return bin. DAC: latent dynamics contexts plus an optimistic marginal value. | A different context estimator: exogenous and cross-episode, versus hindsight (RAC) or windowed in-episode (DAC). Props 4–5 separate them formally. **But the framing "DTDE = contextual MDP over the joint policy" is RAC's, and the user's paper would be the third in that line.** | **Medium–high** (framing) |
| 5 | **Tesauro, Hyper-Q, NIPS 2003** | Q over mixed strategies, with others' strategies estimated from observed actions by Bayesian inference; aimed at adaptive opponents. | Neural, DTDE without observing others' actions, replay. It is the conceptual root that Foerster cites. | Medium |
| 6 | **Davies, Tian, Wang, LeMOL, AAAI 2020 student abstract** (arXiv 2006.03923) | Models the opponent's *learning process*. [full text: the episode-processing variant summarises each episode with a bi-LSTM and updates an opponent representation across episodes with a core LSTM; trained by predicting opponent actions.] | No opponent actions; value-based; cooperative DTDE. "Cross-episode embedding of a learning co-player" is LeMOL's idea. | Medium |
| 7 | **Xie, Losey, Tolsma, Finn, Sadigh, LILI, CoRL 2020** | Partner's latent strategy, inferred from past interaction; latent dynamics; policy conditioned on the predicted next latent; partner reactive. | Co-learning partner, not a fixed reactive rule; replay relabelling; theory. | Medium |
| 8 | **da Silva et al., RL-CD, ICML 2006**; **Nagabandi, Finn, Levine, MOLe, arXiv 1812.07671**; **Padakandla et al., Applied Intelligence 2020** (arXiv 1905.03970) | Context detection: one partial model per detected stationary context, selected by prediction quality; MOLe *reuses earlier models when tasks reappear*; Padakandla detects change points in the environment model. | Prop 8's selling point, pooling eras whose kernels recur, *is* the RL-CD/MOLe idea. SCQ makes it soft and continuous. | **Medium** (for the Prop 8 claim) |
| 9 | **Poiani, Tirinzoni, Restelli, TRIO, IJCAI 2021** (arXiv 2105.08834); **Chandak et al., Prognosticator, ICML 2020** (arXiv 2005.08158) | TRIO tracks latent task parameters over time to optimise for future tasks. Prognosticator forecasts future performance, which amounts to reweighting past data non-uniformly. | §3.4 drift extrapolation and Prop 9's "first-order forecast" are covered here, with LILAC. | Medium (for §3.4) |
| 10 | **Papoudakis & Albrecht, "VAEs for Opponent Modeling", AAAI-20 RLG workshop** (arXiv 2001.10829) | Opponent embedding by VAE; includes a variant that identifies the opponent model "using only local information" (own obs, actions, rewards); fixed opponents. | Co-learning, eras, replay. Shows that local-only opponent embeddings already exist. | Low–medium |
| 11 | **Grover et al., "Learning Policy Representations in Multiagent Systems", ICML 2018** | Unsupervised policy embeddings from interaction episodes (imitation plus agent-identification objectives); used to condition RL policies. | Embeds the co-learning teammate's *era* without seeing its actions. | Low–medium |
| 12 | **Hong et al., DPIQN/DRPIQN, arXiv 1712.07893** | DQN with "policy features" from inferring other agents' policies; robust when collaborators or opponents change policy. [unverified: auxiliary loss on observed others' actions.] | Cross-episode, no others' actions, replay theory. | Low–medium |
| 13 | **Fu et al., GSCU, ICML 2022**; **Jiang, Yu, Lu, MPR, arXiv 2106.05802** | Offline opponent policy embeddings plus a conditional best response, with an online posterior over the embedding (GSCU). MPR: metric policy representations whose distance reflects policy distance, embeddings computed from replayed histories. | Online co-learning; no opponent pool. MPR's "embedding metric ≍ policy metric" is property (iv) in spirit. | Low–medium |
| 14 | **Rabinowitz et al., ToMnet, arXiv 1802.07740** | Meta-learned model of other agents from observed behaviour. [unverified: character net built from past episodes.] | Observer model, not control. | Low |
| 15 | **Al-Shedivat et al., ICLR 2018** (arXiv 1710.03641); **Meta-MAPG, ICML 2021** (2011.00382); **LOLA** (1709.04326); **MBOM, NeurIPS 2022** (2108.01843) | Learning-aware or meta-learning adaptation to *learning* co-players; need gradients or models of others, or observed behaviour. | Fully local, value-based. | Low |
| 16 | **RL²** (arXiv 1611.02779); **PEARL** (arXiv 1903.08254); **CaDM, ICML 2020** (2005.06800); **3RL, CoLLAs 2023** (2205.14495) | Cross-episode recurrent state (RL²); context from task data, off-policy (PEARL); context from recent transitions (CaDM); replay-based recurrent agent strong in task-agnostic continual RL (3RL). | These are the *baselines*: an IQL whose GRU carries over across episodes is the "do-nothing-clever" alternative. | Low (but mandatory baseline) |
| 17 | **BQL** (arXiv 2302.01188), **MA2QL** (2209.08244), **I2Q, NeurIPS 2022** | Per-epoch buffers with an optimistic operator across them (BQL); turn-taking freezes teammates (MA2QL); ideal-state transitions (I2Q). | BQL is the direct precedent for SCQ's §3.5 extension "max over era bank". | High for §3.5; low for the core |
| 18 | **Palmer et al., LDQN, AAMAS 2018** (arXiv 1707.04402) | Per-(s, a) decaying temperatures govern leniency on replayed negative updates. | A staleness signal per sample. | Low |

**Searches that found nothing:** "learned fingerprint", "replay relabelled with teammate-policy embedding", and "cross-episode teammate context in value-based DTDE from own data only". I found no 2022–2026 paper that improves Foerster's fingerprint for independent Q-learning. So the narrow combination looks open. But the narrow combination is "fingerprint with a learned metric", and its value depends entirely on F1.

---

## 2. Method flaws, ranked

Numbers come from the user's presets:
- **MPP** (`ql_rnn_mpp.yaml`): 8 envs, one 100-step episode per env per update, 3.05e6 steps ≈ 3,775 updates, buffer 5,000 episodes ≈ 625 updates. ε anneals over 1.5e6 steps ≈ the first 1,860 updates.
- **LBF**: ≈ 4,900 updates; ε anneals over ≈ 120 updates.
- **Matrix games**: 8 one-step episodes per update, 6,250 updates; ε anneals over the *whole* run.
- **SMAX**: 16 envs × 128-step chunks; episodes span updates.

### F1 (critical). In synchronous DTDE self-play, the era index is already a free, exact, sufficient context. SCQ's c_k is a noisy copy of it.
- Within one run, the teammates' policy at update k is a function of (seed, k). Every agent knows k (its own update counter) and the shared ε schedule. So the fingerprint (k, ε_k) satisfies the proposal's properties exactly:
  - (i) exogenous;
  - (ii) cross-episode;
  - (iii) sufficient, with ε_suf = 0, because P_k is literally indexed by k.

  The only property it lacks is (iv), a metric aligned with kernel distance.
- SCQ instead estimates c_k from 8W finite episodes (MPP: 80 episodes at W=10). So c_k = φ(k) + estimation noise. Errors-in-variables theory says a noisy covariate is *attenuated*: the network learns to rely on it less than on an exact one.
- **Failure scenario.** MPP P=0.5, kernel drift monotone, as IQL learning curves usually are. The window contexts c_k trace a noisy 1-D curve. The hypernetwork can do no better than a fingerprint network fed k, and the noise makes it do worse. The (e, ε) fingerprint ties or wins.
- **When SCQ can win:** the kernel *returns* (P_k ≈ P_{k'} with |k − k'| large). Then the learned metric pools data that a fingerprint keeps separate (Prop 8). The proposal asserts that convention oscillation is "common" but gives no measurement on the user's environments.
- **What must be shown:** a recurrence diagnostic. Take IQL checkpoints every N updates and compute a matrix of teammate greedy-action agreement, or of reward-given-(h, a) statistics, between all checkpoint pairs. Recurrence shows up as strong off-diagonal blocks far from the diagonal. With no such blocks, SCQ ≡ a learned fingerprint.
- **ε confound.** For half of MPP training and *all* of the matrix-game run, the dominant kernel change is the teammates' ε, which is known exactly. Early eras differ mainly in ε, so SCQ there is a learned ε-fingerprint (the question in the brief: yes). On LBF, ε is finished by update ≈120, and later changes are greedy-policy changes. That is the only regime where c could carry information that ε lacks.

### F2 (critical). SCQ makes the agent a more exact best responder to its *current, exploring* teammates. On the user's RO-dominated benchmarks, that best response is the failure.
- Thm 6(b) gives Q(·, c_now, ·) = Q*_{M_now}, the best response to π^now_{-i}, *including its ε-exploration* (Bổ đề 1 explicitly folds exploration into π^k).
- **Climbing game.** Teammate ε-greedy with ε still large (it anneals over the whole run in the matrix preset): the exact best response is the safe action, not the optimum (0, 0) = 11. This is the textbook source of RO. IQL fails *because* it approximates this best response. SCQ approximates it *better*.
- **MPP P ≥ 0.3.** The best response to a teammate that rarely co-captures is "never capture", which is the IQL collapse (−0.3 at P=0.3 no-respawn per `00_context.md`). SCQ has no mechanism to leave this basin. The proposal concedes this (§5.4, Remark 11).
- **Simultaneous best response can cycle where averaging converges.** Remark 11 claims SCQ removes "miscoordination cycles" caused by replay mixing. The reverse can happen.
  - A large IQL replay approximates *fictitious play*, since it best-responds to a long average of past teammate behaviour. That averaging damps oscillation.
  - Best response to the latest window is closer to Cournot / simultaneous best-response dynamics. These are known to cycle in coordination games.
  - **Scenario:** two agents on the 2×2 pure coordination part of Example 3b start miscoordinated (x, y). Both learn with SCQ, small W, low ε. Both switch at about the same update, giving (y, x), and repeat. The §3.4 drift extrapolation makes it worse: each agent anticipates the other's switch and overshoots.
  - Stale replay data is a damper, and SCQ removes it.
- **Is non-stationarity alone enough for a paper here?** In this literature, no.
  - Replay staleness for IQL has been a recognised problem since 2017. The fixes (fingerprints, importance sampling, short buffers) are cheap.
  - The DTDE value-based papers that get accepted (I2Q, BQL, RAC, DAC) all sell optimality or RO avoidance.
  - The user's own evidence points the same way: on MPP only optimism changed the target (leniency fixed P=1); CAC's context contributed nothing.
  - A paper that "fixes non-stationarity" must either show big gains where non-stationarity, not RO, is the bottleneck, or be paired with an RO mechanism. The first case means heterogeneous per-agent SMAX at high kernel drift (Yamaguchi, arXiv 2511.23315, links IQL instability to policy-update-induced kernel drift), or scheduled / switching partners.

### F3 (major). The necessity and bias-removal theorems are population statements. With finite data, the bias moves from mixture bias to interpolation bias in c, and under monotone drift SCQ ties a recency buffer.
- **Prop 7 is overstated.** It says every context-free Q converges to Q̄. That holds only for a fixed large buffer. In Example 3b, IQL whose buffer holds only the last era picks y. Corollary 3a itself shows the bias shrinks with buffer age A. So the honest claim is weaker: context is necessary *to keep a large buffer without bias*. A reviewer will ask "why keep the old data?" The answers are representation sharing and coverage of rarely visited (h, a). Those are real, but empirical, and not what Prop 7 states.
- **The "now" slice is unsupported.**
  - In MPP there are 625 eras in the buffer, each with 8 episodes, so each era slice of Q(·, c, ·) has ≈800 transitions behind it.
  - When acting, c_now = c_K labels era K, whose data has not been trained on at all. The nearest trained contexts are c_{K−1}, c_{K−2}, …
  - So Q at c_now is *extrapolated one step along the drift curve*: the same edge-of-data problem the proposal attributes to fingerprints (§2.3).
  - Thm 6(b)'s "regardless of buffer size" holds only because a tabular slice per c is assumed. With one era per c and finite n, the estimate at c_now is a kernel regression in c, and its error is exactly Prop 8's C_γ ρ + σ/√n_P(ρ).
- **Prop 8 under monotone drift.** The kernel ball around "now" is the time ball, so n_P(ρ) = n_time(A) and SCQ's bound equals the recency bound. The "never worse" statement compares *upper bounds*. It also assumes d(c_k, c_{k'}) ≍ d_P, a property of the learned encoder that nothing in §3.3 enforces (see F5). With γ = 0.99, C_γ ≈ 2(R_max + γV_max)/(1 − γ) ≈ 4×10⁴ · R_max, so Thm 6(c) and Prop 8 are numerically vacuous. They are fine as qualitative statements, but do not present them as guarantees.
- **Upshot.** A recency-weighted (or small-buffer) IQL with age ≈ W reaches the same bias–variance point that SCQ reaches through generalisation in c. It must be a baseline, swept over buffer size.

### F4 (major). The context is lagged by construction, so it is wrong at exactly the abrupt switches that motivate the method.
- c_k summarises eras k−W..k−1, yet the transition it labels comes from P_k. (A1) for P_k therefore needs P_k ≈ P_{k−1}, i.e. slow drift (A3).
- **Failure scenario: Example 3b itself.** The teammate switches convention x → y at update K₀.
  - For W updates afterwards, every new y-era transition is stored with a context computed mostly from x-era episodes.
  - Two things go wrong:
    1. the x-region of context space receives y-data with target 10 for y and −20 for x. This contaminates precisely the slice SCQ claims to keep clean;
    2. at act time c_now still sits in the x-region, so the agent keeps playing x for about W updates, exactly when the best response is y.
  - Compare IQL with a buffer of W updates: it lags the same W, with no contamination of old slices (they are gone). So in the motivating example SCQ is *no better* than a small buffer during the transition, and afterwards it carries a permanently corrupted band of context space.
- **Fix:** let the context of a transition use the *same* update's other episodes, i.e. other lanes of update k, not the transition's own episode. With 8 lanes per update in MPP, c_k can be built from the 7 sibling episodes of update k (leave-one-lane-out). This is still exogenous to the transition's own noise (lanes are conditionally independent given the era's policies), and the lag is removed. It also matches the proposal's own (A2). This is a strict improvement and should replace "W updates *before* k". The acting-time context then has to come from the previous update, so the lag moves to acting only.

### F5 (major). The context will encode the agent's own policy and training stage. The invariance argument does not carry over to the encoder.
- Bổ đề 2 shows that the *conditional* kernel P_k(o', r | h, a) does not depend on μ. The encoder, however, takes a *set* of own transitions, and the distribution of that set depends on μ through (h, a) visitation and through the own-ε fraction of random actions.
- Attention pooling over a μ-dependent support produces a μ-dependent c, even when the teammates are frozen. Mệnh đề 10 admits this ("bottleneck is not magic") but offers no mechanism.
- **Scenario.** Freeze the teammates and let only agent i's ε decay. c_k still moves, so property (iv) fails: c-distance tracks own exploration, not kernel distance.
- In a single co-learning run, own policy and teammate policy are both functions of k. They are perfectly collinear, so *no* data-driven method can tell which one c encodes. The claim "c encodes the teammate-induced kernel" cannot be falsified without an intervention that decorrelates them (see V2 and the diagnostics in §3).
- **Partial fixes:**
  - Compute u_e from per-(h, a)-normalised statistics, e.g. average of (r − r̂_φ(h, a)) residuals, so the visitation mix cancels to first order.
  - Add an adversarial head that predicts own ε or own update index from c, with gradient reversal (as ECO-Q proposes).
  - Report c's mutual information with own ε versus teammate ε in a controlled run where the two are set independently.

### F6 (major). The learning signal for c is weak, so the expected outcome is "Q ignores c", which reduces to IQL.
- **Prediction loss is dominated by environment dynamics.**
  - ℒ_pred = −log p(r, Δo | h, a, c) is mostly explained by the environment itself. The user's own CCQ-P run found an emission NLL of 0.03 nats, with modes that did not separate.
  - The CC-RAC audit found the CVAE ignored reward, with 18 obs dimensions swamping the one reward dimension, and context spread collapsed to 0.03–0.09.
  - Across eras, the teammate-induced shift of P(r, Δo | h, a) is a tiny fraction of that likelihood. The decoder will learn the environment and leave c nearly unused.
- **TD gradient through c.** It rewards c for encoding whatever predicts value-target differences across eras. The largest such signal is often the value-scale drift over training (target-network refreshes every 25 updates, rising returns), which is again "training time".
- **Context noise.** It comes from 8W episodes. Prop 9 asks for small W early, when the drift is fast, which is exactly when the noise is largest. Noise attenuates the network's dependence on c.
- **Diagnostics required before any claim:**
  1. **Context swap:** evaluate the final agent with c_final versus c from 500 updates earlier. Greedy actions *and* return must change (cf. the CC-RAC swap test, where 40% of actions changed but return did not).
  2. **Linear probe** from c to teammate ε and teammate greedy-action histogram, on ≥1,000 episodes with a label-shuffled null.
  3. **Q-sensitivity** ‖∂Q/∂c‖ over training.

### F7 (moderate). Era definition and engineering.
- **SMAX (and any env where episodes span rollout chunks).** With NUM_STEPS = 128 and 16 envs, an episode is collected under several consecutive parameter versions. Bổ đề 1 (a fixed π^k within the episode) fails, and "era = update" is ill-defined.
  - MPP, LBF, StagHunt and matrix presets collect exactly one episode per env per update. They are fine.
  - SMAX needs era := the update in which the episode *started*, plus an argument that within-episode drift is small. The alternative is a rollout change to whole-episode collection.
- **Recomputing contexts.**
  - Cache u_e per episode under the target encoder and refresh every M updates: about 5,000 + 8W episodes × 100 steps through an MLP. That is cheap.
  - **Backpropagating** TD and prediction gradients through Agg over 8W episodes per sampled transition is not cheap: 32 samples × 80 episodes × 100 steps ≈ 256k encoder forward/backward passes per minibatch, × 8 epochs per update. Use stop-grad on u_e, letting gradients reach only Agg, or subsample episodes.
- **Stability.**
  - Every encoder step moves the contexts of *all* 625 eras at once, so every slice of Q sees shifted inputs. This is the moving-context pathology that hurt RAC/HC-RAC and DAC.
  - A target encoder helps the bootstrap side, but the online side still chases a moving c.
  - Expect to need a slow encoder learning rate or periodic freezing. Either one makes c even closer to a fixed fingerprint.
- **Memory.** Raw episodes for W updates beyond the buffer horizon, plus per-era indices. JAX needs static window sizes, so pad windows at run start and handle LEARNING_STARTS.

### F8 (moderate). The optional optimistic extension (§3.5, max over the era bank) is aimed backwards for RO and still has a winner's curse.
- **Wrong direction.** RO needs optimism about *coordinated teammate behaviour that has not happened yet*. Past eras of a co-learning run contain *worse* teammates: more ε, less coordination. So max_k Q(h, c_k, a) ≈ Q(h, c_now, a) for most of training, and it adds no optimism where it is needed.
  - BQL works because it *manufactures* diverse deterministic exploration policies per epoch.
  - SCQ's eras are a 1-D monotone sequence with almost no behavioural diversity.
- **"c is exogenous, so the max does not chase luck" is false at finite n.**
  - Each era slice is fitted on ≈800 transitions, and 625 slices are maxed over.
  - The max picks the era whose *realised* environment noise was best. That is era-level luck, O(σ√(log N / n)) per BQL's own analysis, still positive.
  - Smoothness in c correlates the slices and helps, but does not remove the curse.
  - Double-twin selection (README §2.1 #7) is needed.
- **The extension assumes teammates can return to old behaviour.** In co-learning they mostly cannot, as the proposal notes.

### F9 (minor).
- **Execution-time context.** c_final summarises training episodes with ε = 0.05, but evaluation runs greedy teammates (ε = 0). So Q(·, c_final) is the best response to slightly exploring teammates. This is minor, but it is exactly where an ε → 0 extrapolation helps (V2).
- **Drift extrapolation (§3.4) is endogenous.** How the teammates drift depends on what agent i does. A drift model fitted on past (c_k) is off-policy once agent i acts on its extrapolation (the LILI "influence" effect). Treat η as a tuned hyperparameter and report sensitivity.
- **Example 3b is a transient.** After one buffer turnover IQL recovers y. The example does not show a *persistent* failure of IQL. A convincing example must show that IQL's large buffer causes a *stable* wrong fixed point, or a large loss of sample efficiency over a whole run. The z-trap ("playing z pushes the teammate toward z") is a coordination / RO dynamic. SCQ's exact best response falls into it too whenever z is the best response to the *current* exploring teammate.
- **Prop 9's W\* depends on unknown δ and d.** The adaptive rule based on ‖c_K − c_{K−Δ}‖ is circular early in training, when c itself is unreliable.
- **Bổ đề 1 / Hệ quả 1a.** "Teammates inducing the same local kernel are irrelevant to Q" is true for *this* agent's value. It ignores that the agent's own actions shape the teammates' *future* learning, which is the whole coordination problem. Fine as stated, but do not oversell it as "no need to model teammates".

---

## 3. Baselines and diagnostics SCQ must face

**Diagnostics first** (cheap; run as Kaggle jobs, not locally):
1. **IQL buffer-size sweep** (A ∈ {W, 4W, 16W, 625} updates) on MPP P ∈ {0, 0.3}, LBF and per-agent SMAX 3m/2s3z. If small buffers do not help, replay staleness is not the bottleneck and SCQ has nothing to fix.
2. **Kernel-recurrence matrix** from IQL checkpoints (F1). No recurrence means no case for a learned metric over the fingerprint.
3. **(e, ε)-fingerprint IQL.** If it does not beat IQL, neither will SCQ.

**Mandatory baselines** (same file, same double-Q, same architecture):
- IQL (+ prev reward / prev action inputs, the user's CAC finding);
- IQL with a recency-weighted or small buffer;
- IQL + (e, ε) fingerprint, evaluated at the current fingerprint *and* at ε → 0;
- IQL + learned era embedding: Emb(k) table or smooth MLP(k), the "SCQ without an encoder" ablation;
- IQL with a cross-episode GRU (RL²-style: hidden state not reset between episodes, or an input summary of the last W episodes' return and own-action–reward table);
- Dynamic-Belief-style teammate-action prediction (where teammates are visible);
- hysteretic / lenient (LDQN);
- I2Q, BQL (neural), MA2QL, RAC (original), DAC.

**Ablation ladder that makes or breaks the "learned context" claim:** fingerprint (k, ε) → Emb(k) → SCQ encoder without ℒ_pred → full SCQ → SCQ with the lane-sibling context (F4 fix) → oracle context (teammate parameter snapshot index / true teammate ε and greedy-action table). **If Emb(k) ≈ SCQ everywhere, the encoder is unnecessary.**

---

## 4. Suggested fixes and stronger variants

- **V1. Minimal repairs if SCQ is kept.**
  1. Build c_k from *sibling lanes of the same update* (leave-own-episode-out), not from the W previous updates. This removes the lag and the switch contamination (F4).
  2. Use per-(h, a) residual features and an adversarial own-ε / own-k head (F5).
  3. Replace ℒ_pred with a reward-focused or value-equivalent objective: predict r and the *target-network value* of o', not all of Δo (F6). Alternatively use ECO-Q's contrastive objective, whose positives are two disjoint episode sets from the same update.
  4. Stop-grad on u_e and refresh it periodically (F7).
- **V2 (recommended). An exogenous exploration context, decorrelated from training time.**
  - **Mechanism.** Each episode's team exploration level is drawn from a *public pseudo-random schedule* seeded by the episode counter. This is the shared-clock assumption already accepted for MA2QL/BQL, and it needs no communication. Every agent then knows its teammates' ε_e exactly. Learn Q(h, ε_team, a) over a *wide* range of ε at every training stage, then act and bootstrap the behaviour head at ε_team → 0, or at a small target value.
  - **Why it is sound.**
    - The context is exactly known and exogenous to the outcome noise. Environment noise does not vary with ε_team, while teammate-exploration effects do.
    - So the regression on ε separates the alter-exploration part of RO from environment noise. This is the "drift over training" route to identifiability named in the twin-games conclusion (`00_context.md`).
    - The context is necessary by construction: without it, the agent learns the ε-averaged best response, i.e. IQL.
  - **Limit.** It removes only the exploration-induced component of RO (Matignon et al.'s alter-exploration; that paper was verified in `lit_dtde.md`, not re-opened here), not shadowed equilibria. It still converges to a Nash equilibrium of the greedy game. For the full RO fix, put a BQL/ECO-Q optimistic operator over *manufactured* exploration types on top. That combination is a cleaner story than SCQ's learned eras.
- **V3. If the user insists on a non-stationarity paper.** Pick a regime where it is the bottleneck and where kernels recur:
  - **Partner switching:** a population or scheduled partner that switches conventions every N updates and *returns*, a continual coordination setting where Prop 8 really bites;
  - **Heterogeneous per-agent SMAX:** high kernel drift.

  Compare against LILAC-style single-agent methods and MOLe/RL-CD-style context reuse, not only against MARL baselines.
- **V4. Keep the theory.** Props 3–5 and 7, corrected to "necessary *given a large buffer*", are a clean formalisation of why within-episode contexts (CAC, CC-RAC, DAC windows) cannot change the TD fixed point and why hindsight contexts (RAC, HC-RAC) are biased. They belong in the README §4.5 analysis paper or in ECO-Q's motivation.

---

## 5. Verdict

- **Is the idea accept-worthy?** Not as proposed. The core mechanism is "learned fingerprint + era-relabelled replay". Foerster 2017 and Zhai et al. 2023 cover most of it, and in synchronous self-play the free (k, ε) fingerprint is already exact and sufficient.
- **What it cannot do.** It does not address the pathology (RO) that dominates every benchmark the user runs. Its theoretical advantage over a recency buffer exists only when kernels recur, which is unproven.
- **What would change the verdict:**
  1. evidence of kernel recurrence or replay-staleness damage on a real benchmark (diagnostics 1–2);
  2. SCQ beating the (k, ε)-fingerprint, Emb(k), recency-buffer and cross-episode-GRU baselines there;
  3. the F4 fix (sibling-lane context);
  4. pairing with an RO mechanism. The cleanest is V2 plus a BQL/ECO-Q operator, with SCQ's relabelling as a component.
- **If 1 fails:** stop the method line and fold the theory into the analysis paper.

---

## Sources (abstract pages opened in this session)

- Foerster et al. 2017: https://arxiv.org/abs/1702.08887 (full text via https://ar5iv.labs.arxiv.org/html/1702.08887)
- Zhai et al. 2023, Dynamic Belief: https://www.ijcai.org/proceedings/2023/39 (PDF text read for the method details)
- LILAC: https://arxiv.org/abs/2006.10701 ; https://proceedings.mlr.press/v139/xie21c.html
- LILI: https://arxiv.org/abs/2011.06619
- RAC: https://neurips.cc/virtual/2025/poster/119882 ; DAC: https://arxiv.org/abs/2509.15519
- Hyper-Q: https://proceedings.neurips.cc/paper/2003/hash/e71e5cd119bbc5797164fb0cd7fd94a4-Abstract.html
- LeMOL: https://arxiv.org/abs/2006.03923
- RL-CD: https://mlanthology.org/icml/2006/dasilva2006icml-dealing ; MOLe: https://arxiv.org/abs/1812.07671 ; Padakandla et al.: https://arxiv.org/abs/1905.03970
- TRIO: https://arxiv.org/abs/2105.08834 ; Prognosticator: https://arxiv.org/abs/2005.08158
- Papoudakis & Albrecht VAE: https://arxiv.org/abs/2001.10829 ; LIAM: https://arxiv.org/abs/2006.09447
- Grover et al.: https://arxiv.org/abs/1806.06464 ; DPIQN: https://arxiv.org/abs/1712.07893
- GSCU: https://proceedings.mlr.press/v162/fu22b.html ; MPR: https://arxiv.org/abs/2106.05802
- ToMnet: https://arxiv.org/abs/1802.07740
- Al-Shedivat et al.: https://arxiv.org/abs/1710.03641 ; Meta-MAPG: https://arxiv.org/abs/2011.00382 ; LOLA: https://arxiv.org/abs/1709.04326 ; MBOM: https://arxiv.org/abs/2108.01843
- RL²: https://arxiv.org/abs/1611.02779 ; PEARL: https://arxiv.org/abs/1903.08254 ; CaDM: https://arxiv.org/abs/2005.06800 ; 3RL: https://arxiv.org/abs/2205.14495
- BQL: https://arxiv.org/abs/2302.01188 ; MA2QL: https://arxiv.org/abs/2209.08244 ; I2Q: https://proceedings.neurips.cc/paper_files/paper/2022/hash/8078e8c3055303a884ffae2d3ea00338-Abstract.html
- LDQN: https://arxiv.org/abs/1707.04402 ; Yamaguchi 2025: https://arxiv.org/abs/2511.23315
