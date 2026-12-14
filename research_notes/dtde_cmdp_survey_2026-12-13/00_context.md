# Shared context for the 2026-12-13 survey (read this first)

Setting: fully decentralized (DTDE) cooperative MARL, value-based. Every agent learns only from its own
local history (obs, own action, team reward); no mixer, no centralized critic, no communication, no
parameter sharing in the "per-agent" setting the user cares about. Benchmarks used: matrix games
(climbing, penalty, partially/fully stochastic climbing), Modified Predator-Prey (MPP, miscapture
penalty P, no-respawn variant reproduces DAC's scale), Pursuit/StagHunt (penalty p), LBF, MPE, SMAX.
External baselines: IQL, I2Q, RAC (Li et al. NeurIPS 2025, "In-Context Fully Decentralized Cooperative
MARL"), DAC (arXiv 2509.15519), hysteretic/lenient Q.

## Standing guidance from the user (keep; applies to every proposal, review and write-up)

- **2026-12-14, on comparing against Friend-Q:** "thế care đến friend Q làm gì, nó là CTDE mà" and
  "CTDE thì hiển nhiên tốt hơn DTDE, bạn nên lưu cái đấy vào note".
  - What it means for the work (my reading): a method that uses more information than the DTDE
    setting allows (centralized training, shared parameters, a mixer, or seeing teammates' actions
    as Friend-Q / JAL do) is expected to do better. Losing to it is not a finding, and beating it is
    not required.
  - Such methods are at most a **reference row / upper mark** ("how much does the missing
    information cost"), clearly labelled as using extra information. They are never the opponent a
    proposal is judged against, and a review should not grade a DTDE method on that comparison.
  - The comparisons that count are **within DTDE**: IQL, hysteretic / lenient Q, Distributed Q,
    I2Q / QSS, RAC, DAC, and the user's own methods; plus the exact optimum where it can be computed.
- **2026-12-14, right after:** "và chúng ta ko care đến CTDE".
  - My reading: CTDE (and anything else outside local information) is **out of scope**. Do not add
    such baselines, do not spend runs on them, and do not build claims, limits or review scores
    around them. The Friend-Q numbers already measured stay on file as a diagnostic only and move
    out of the main tables.
  - Precision note (mine): Friend-Q is not CTDE in the strict sense (no centralized training), but it
    needs the teammate's action, so it is outside "local information only" all the same.
- Earlier standing constraints (2026-12-13/14): every method must be DTDE with each agent's context
  network using local information only; exploration is plain epsilon-greedy as in IQL; do not modify
  `rac_rnn.py` (it follows the original implementation).

## The user's methods

### CAC — Copula-Aware Contextual Q-learning
Code: `baselines/QLearning/cac_rnn.py`, `cac_model.py` (this worktree).
Each agent: GRU Q-network whose input includes previous action and previous reward, plus a belief b_t
over K latent contexts maintained by a forward HMM filter. Emission = a "local outcome" (binary:
[obs changed, reward > 0], or continuous obs deltas) whose dependence structure is a Gaussian copula
with a context-specific correlation rho_k (marginals shared). Loss = TD + CAC_CONTEXT_WEIGHT * context
NLL. Belief enters Q as a stop-gradient input. Options: leniency on negative TD errors
(hysteretic), outcome-gated leniency, Double-Q, param sharing, context-loss balancing.
Known findings:
- Ablation on MPP no-respawn P=0.3: K=1 & context weight 0 = 91.8, full CAC 91.3, IQL -0.3. So the
  context/copula contributes nothing; the win comes from previous-reward input / architecture.
- Theory: belief is a function of the same history the GRU sees and enters Q only as input, so
  E[y | h, b, a] = E[y | h, a]: it cannot change the TD target. Only optimism changes it.
- binary outcome lumps the -P miscapture reward with 0.
- leniency 0.5 fixes MPP P=1 (90.4 vs -0.87) — but that is plain hysteretic Q, no context needed.
- Pursuit: CAC commits to "never catch" early, 0 return, while IQL/RAC learn at p=-0.5.

### HC-RAC — hindsight-context RAC
Code: `baselines/QLearning/rac_rnn.py`, `CONTEXT_LABELER: corac` (class CoRACLabeler ~line 456).
RAC = behaviour Q(tau,a) + twin Q(tau,c,a) where c = hindsight context of the episode (RAC: one-hot
return bin). Behaviour Q is KL-pulled toward softmax(max_c Q_twin(tau,c,a)) (optimistic teacher).
HC-RAC replaces c by [cosine features of episode return ; trajectory embedding learned by
Trajectory Contrastive Learning], twin via zero-delta hypernetwork, teacher maximises over a FIFO bank
of recent contexts. Options: decoupled act head, policy teacher (return-conditioned BC), policy_ratio.
Known: per-agent Pursuit p=-1: HC-RAC 35.8 (5/5 seeds) vs RAC 22.9, IQL 0 — its one clear win.
MPP no-respawn P>=0.3 collapses like IQL; LBF below IQL; SMAX 2s3z shared 0.005.
Note in code docstring: twin is trained on its own hindsight context, so given c the value barely
depends on action and max over contexts mostly picks noise.

### CC-RAC (CCRAC-CORRO)
Code: `D:/JaxMARL/baselines/QLearning/ccrac_rnn.py` (main checkout, branch ccrac).
Causal context learned as in CORRO (Yuan & Lu 2022): transition encoder z_s from
[o, a, r, o'] trained with InfoNCE whose negatives are CVAE-generated (r*, o'*) for the same (o, a)
(so the context encodes the teammates' part, not own behaviour); attention-pooled prefix context c_t;
agent ACTS with Q(tau, c_t, a) (hypernet head). Optional optimism over a context bank (KAPPA in the
bootstrap, ACT_MAX / ACT_BETA at acting), private exploration ladder PRIVATE_EPS, context dropout.
Known: on LBF 10x10-3p-3f sight 2 context-off control 0.848 > every context variant (0.51-0.74).
Probe R^2 for teammates' level is negative while CORRO accuracy 0.93-0.999. Swapping an agent's
context for another's changes return by 0.002. MPP no-respawn P>=0.3 collapses; Pursuit p=-1 9.6.

### Other attempts (already failed / analysed)
- FOQ: upper CVaR of TD target at level = own action prob. Loses to constant CVaR 0.5 on matrix games;
  fails on fully stochastic climbing (lucky env noise in the tail).
- CCQ-P (2026-12-13 debate): sticky partner-attributed HMM + upper CVaR over transient modes. Failed on
  Pursuit: emission (reward class given own transition) is predictable (NLL 0.03 nats) so modes don't
  separate, belief goes uniform; drift-based tau triggers optimism spirals.
- Debate conclusions: (1) in one-shot games with hidden teammate actions, teammate exploration within a
  replay window is not identifiable from reward noise ("twin games" lemma: any operator on P(r|a) fails
  one of two games with the same P(r|a)); separation needs persistence, obs that reveal teammates, or
  drift over training. (2) Return-level distributional optimism (upper CVaR of return, used only at
  action selection, no context) and an eps-fingerprint extrapolation are mandatory baselines.

## The user's goal
A method where the learned context is NECESSARY (not an add-on that works equally well with it off),
with a clear motivation, publishable (ICML 2027 target), beating IQL/I2Q/RAC/DAC/hysteretic in per-agent
DTDE. They want to know: how CAC / HC-RAC / CC-RAC can be improved, what is wrong in them, or a new method.
