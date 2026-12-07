"""LPCQ: Local Predictive Context Q-learning.

Modes (``LPCQ_MODE``):

  latent    (default) a discrete latent interaction mode b in {1..K} enters the
            value, no environment labels. Per agent i:
              prior    c_t(b) = softmax(W g_t), g_0 = 0,
                       g_{t+1} = GRU_i(g_t, MLP_i([o_t, onehot a_t, r_t, o_{t+1}]))
                       (past transitions only; cleared at episode start / death)
              decoder  p_theta(y_t | o_t, a_t, b), y_t = (r_t, o_{t+1} - o_t),
                       batch-normalised, diagonal Gaussian with learned variance,
                       no history input (``LPCQ_DEC_HISTORY`` adds g_t: ablation)
              model    L = -log sum_b c_t(b) p_theta(y_t | o_t, a_t, b)
                           + lambda KL(mean_t c_t || Uniform(K))
              Q        Q_psi(h_t, a, b): K branches of CC-RAC's zero-delta
                       hypernetwork head fed one-hot(b); acting value
                       Q(tau_t, a) = sum_b c_t(b) Q_psi(h_t, a, b)  (``LPCQ_ACT``
                       = expect; ``max`` = max_b, DAC-like)
              TD       a* = argmax_a sum_b c_{t+1}(b) Q_psi(h_{t+1}, a, b),
                       y = r + gamma (1 - d) sum_b c-_{t+1}(b) Q_psi-(h_{t+1}, a*, b),
                       L_TD = sum_b w_t(b) (Q_psi(h_t, a_t, b) - y)^2 with the
                       posterior w_t(b) ∝ c_t(b) p_theta(y_t | ., b)^(1/tau)
                       (stop-grad; ``LPCQ_TD_WEIGHT`` = prior | mixture: ablations).
            TD trains psi only; the model loss trains the prior and the decoder.
            K = 1 is recurrent IQL with the same head.
  segment   encode one completed window of local transitions, freeze the
            embedding for the following window and train it by matching local
            interaction evidence.
  parallel  the original LILI/LIAM-head implementation below, retained for
            previous checkpoints.

A CC-RAC variant (``ccrac_rnn.py`` stays as the CORRO baseline) trained with
JaxMARL IQL's shared-Q convention: one Q network, one pooled TD update over the
samples of all agents, decentralised execution. Every agent i has its own
small context network and its own context memory, learned from its own local
data only, and acts greedily on it:

  * context: c_{i,0} = 0 and, after every environment step,
        c_{i,t+1} = GRU_i(c_{i,t}, MLP_i([o_{i,t}, onehot(a_{i,t}), r_{i,t}, o_{i,t+1}]))
    with raw local observations (no wrapper-added agent id). The memory is
    cleared at an episode start and while the focal unit is dead; the replay
    pass rebuilds the same sequence from the stored rollout with the current
    weights (every stored rollout starts at an env reset, so no sequence starts
    mid-episode at zero).
  * action: argmax over the legal actions of Q(h_{i,t}, c_{i,t}, a), CC-RAC's
    recurrent Q with the zero-delta hypernetwork context head.
  * TD: double Q (online argmax, target evaluation); the target recomputes the
    context prefix with the target context weights. Terminal transitions (episode
    end or focal death) use the observed reward and do not bootstrap. TD
    gradients stop at the context input of Q: TD trains Q only.
  * auxiliary heads, both reading (o_{i,t}, a_{i,t}, c_{i,t}) only (fixed before
    the environment advances, no path to h, c_{t+1} or the sampled o_{t+1}):
      - LILI-inspired (``LPCQ_LILI``): reward r_t (Huber), a specified subset of
        o_{t+1} (SMAX: own health change, Huber; enemy visibility, BCE);
      - LIAM-inspired (``LPCQ_LIAM``): each visible teammate's command at t, read
        from its public slot in o_{t+1} (SMAX: attack class, cross-entropy).
    They train the context network and their own decoders. Targets come from
    ``lpcq_targets.py``.
  * optional context-free twin decoders (``LPCQ_BASELINE_DECODERS``) on (o, a)
    only, same labels and masks, own parameters: the in-training reference for
    the predictive benefit of c (they never update the context network).

Arms (same file, same Q, exploration, schedules, reward scale, clipping):
    no context       LPCQ_USE_CONTEXT=False
    LILI only        LPCQ_LIAM=False
    LIAM only        LPCQ_LILI=False
    both (default)   LPCQ_LILI=True LPCQ_LIAM=True
Q and the context/decoder parameters have separate optimisers (and gradient
clipping), so the auxiliary gradients never change the clipping of the Q update.

    python baselines/QLearning/lpcq_rnn.py +alg=lpcq_rnn_smax
"""

import copy
import json
import os
from functools import partial
from typing import Any

import chex
import flashbax as fbx
import flax.linen as nn
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
from omegaconf import OmegaConf

import wandb

import checkpointing
import param_sharing
import schedules
import lpcq_targets
from ccrac_rnn import ContextQNetwork, CustomTrainState, ScannedRNN, env_from_config
from flat_buffer import FlatTrajectoryBuffer
from jaxmarl.wrappers.baselines import CTRolloutManager


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #
class ContextGRU(nn.Module):
    """One agent's context update c' = GRU(c, MLP(x))."""

    mlp_dim: int
    ctx_dim: int

    @nn.compact
    def __call__(self, c, x):
        e = nn.relu(nn.Dense(self.mlp_dim, name="mlp")(x))
        c_new, _ = nn.GRUCell(self.ctx_dim, name="gru")(c, e)
        return c_new


class MLPHead(nn.Module):
    """Two-layer MLP decoder."""

    hidden_dim: int
    out_dim: int

    @nn.compact
    def __call__(self, x):
        h = nn.relu(nn.Dense(self.hidden_dim)(x))
        return nn.Dense(self.out_dim)(h)


@chex.dataclass(frozen=True)
class Timestep:
    obs: dict
    actions: dict
    rewards: dict  # scaled reward the agent received for its action at t
    dones: dict  # dones[t]: as returned by the step that produced obs t
    avail_actions: dict


def masked_mean(loss, mask, n_agents):
    """Per-agent mean of ``loss`` over the valid elements: (N, ...) -> (N,), counts (N,).

    An empty mask gives 0 and a zero gradient."""
    m = jnp.broadcast_to(mask, loss.shape).astype(jnp.float32)
    loss = jnp.where(m > 0, loss, 0.0)
    cnt = m.reshape(n_agents, -1).sum(-1)
    tot = loss.reshape(n_agents, -1).sum(-1)
    return tot / jnp.maximum(cnt, 1.0), cnt


# --------------------------------------------------------------------------- #
# The agent: networks, context recursion, acting, losses
# --------------------------------------------------------------------------- #
class LPCQ:
    """Everything the learner, the verification and the evaluation scripts share.

    Arrays use the replay layout (N agents, T steps, B trajectories) unless
    noted; the acting functions use (N, E)."""

    def __init__(self, config, env, manager):
        self.config = config
        self.env = env
        self.agents = list(env.agents)
        self.n_agents = len(self.agents)
        self.n_actions = int(manager.max_action_space)
        self.core_dim = int(manager.max_obs_length)  # raw obs, no agent id
        self.obs_size = int(manager.obs_size)
        self.obs_last_action = bool(config.get("OBS_LAST_ACTION", True))
        self.hidden = int(config["HIDDEN_SIZE"])

        self.use_context = bool(config.get("LPCQ_USE_CONTEXT", True))
        self.mode = config.get("LPCQ_MODE", "latent")
        if self.mode not in ("latent", "segment", "parallel"):
            raise ValueError("LPCQ_MODE must be latent, segment or parallel")
        self.segment = self.use_context and self.mode == "segment"
        self.latent = self.use_context and self.mode == "latent"
        self.K = int(config.get("LPCQ_K", 8))
        self.act_mode = str(config.get("LPCQ_ACT", "expect"))
        self.td_weight = str(config.get("LPCQ_TD_WEIGHT", "posterior"))
        self.kl_weight = float(config.get("LPCQ_KL_WEIGHT", 1.0))
        self.post_temp = float(config.get("LPCQ_POST_TEMP", 1.0))
        self.dec_history = bool(config.get("LPCQ_DEC_HISTORY", False))
        self.uniform_prior = bool(config.get("LPCQ_UNIFORM_PRIOR", False))
        self.norm_eps = float(config.get("LPCQ_NORM_EPS", 0.01))
        self.logvar_range = (float(config.get("LPCQ_LOGVAR_MIN", -6.0)),
                             float(config.get("LPCQ_LOGVAR_MAX", 4.0)))
        if self.latent:
            if self.K < 1:
                raise ValueError("LPCQ_K must be positive")
            if self.act_mode not in ("expect", "max"):
                raise ValueError("LPCQ_ACT must be expect or max")
            if self.td_weight not in ("posterior", "prior", "mixture"):
                raise ValueError("LPCQ_TD_WEIGHT must be posterior, prior or mixture")
        self.window = int(config.get("LPCQ_WINDOW", 4))
        if self.segment and self.window < 1:
            raise ValueError("LPCQ_WINDOW must be positive")
        self.lili = self.use_context and self.mode == "parallel" and bool(config.get("LPCQ_LILI", True))
        self.liam = self.use_context and self.mode == "parallel" and bool(config.get("LPCQ_LIAM", True))
        self.base_dec = bool(config.get("LPCQ_BASELINE_DECODERS", True))
        self.ctx_dim = int(config.get("LPCQ_CTX_DIM", 16))
        self.mlp_dim = int(config.get("LPCQ_MLP_DIM", 64))
        self.head_dim = int(config.get("LPCQ_HEAD_DIM", 64))
        self.w_rew = float(config.get("LPCQ_W_REWARD", 1.0))
        self.w_dyn = float(config.get("LPCQ_W_DYNAMICS", 1.0))
        self.w_mate = float(config.get("LPCQ_W_TEAMMATE", 1.0))
        self.huber_delta = float(config.get("LPCQ_HUBER_DELTA", 1.0))

        self.targets = lpcq_targets.make_adapter(env) if self.mode == "parallel" else None
        if (self.lili or self.liam) and self.targets is None:
            raise ValueError(
                f"LPCQ has no target adapter for {env.name}; run with "
                "LPCQ_LILI=False LPCQ_LIAM=False or add one to lpcq_targets.py."
            )
        if self.targets is not None and self.targets.obs_dim != self.core_dim:
            raise ValueError(
                f"Adapter obs dim {self.targets.obs_dim} != local obs dim {self.core_dim}."
            )
        if self.use_context and not (self.latent or self.segment or self.lili or self.liam):
            print("[lpcq] context on, no auxiliary head: the context GRU stays random.")

        self.qnet = ContextQNetwork(
            action_dim=self.n_actions,
            hidden_dim=self.hidden,
            hyper_hidden=int(config.get("TWIN_HYPER_HIDDEN", 64)),
        )
        self.encoder = ContextGRU(mlp_dim=self.mlp_dim, ctx_dim=self.ctx_dim)
        if self.segment:
            self.evidence = MLPHead(self.head_dim, self.ctx_dim)
        self.x_dim = 2 * self.core_dim + self.n_actions + 1
        self.sa_dim = self.core_dim + self.n_actions
        # what Q reads: the mode distribution c_t (K) in latent mode, else c_t (C)
        self.q_ctx_dim = self.K if self.latent else self.ctx_dim
        if self.latent:
            self.y_dim = 1 + self.core_dim  # (r, o' - o)
            self.prior_head = nn.Dense(self.K)
            self.decoder = MLPHead(self.head_dim, self.K * 2 * self.y_dim)
        tg = self.targets
        if tg is not None:
            self.lili_out = 1 + tg.n_cont + tg.n_bin
            self.liam_out = tg.n_mates * tg.n_classes
        self.lili_head = MLPHead(self.head_dim, self.lili_out) if self.lili else None
        self.liam_head = MLPHead(self.head_dim, self.liam_out) if self.liam else None
        # shared Q (default) or one Q network per agent (PARAM_SHARING=False)
        self.apply_q = param_sharing.agents_vmap(self.qnet.apply, config, 0, 0, 0, 0)

    @property
    def arm(self):
        if not self.use_context:
            return "noctx"
        if self.latent:
            parts = [f"latent{self.K}"]
            if self.uniform_prior:
                parts.append("unif")
            if self.act_mode != "expect":
                parts.append(self.act_mode)
            if self.td_weight != "posterior":
                parts.append(f"td{self.td_weight}")
            if self.dec_history:
                parts.append("hist")
            return "_".join(parts)
        if self.segment:
            return "segment"
        if self.lili and self.liam:
            return "both"
        if self.lili:
            return "lili"
        if self.liam:
            return "liam"
        return "ctx_noaux"

    # ---------------------------------------------------------------- params
    def init_params(self, rng):
        r_q, r_c, r_l, r_m, r_lb, r_mb = jax.random.split(rng, 6)
        N, C = self.n_agents, self.ctx_dim
        q_obs = jnp.zeros((1, 1, self.obs_size + (self.n_actions if self.obs_last_action else 0)))
        params = {
            "q": param_sharing.init_agents(
                lambda k: self.qnet.init(
                    k, ScannedRNN.initialize_carry(self.hidden, 1), q_obs,
                    jnp.zeros((1, 1)), jnp.zeros((1, 1, 1, self.q_ctx_dim)),
                ),
                r_q, N, self.config,
            )
        }

        def per_agent(module, r, *xs):
            return jax.vmap(lambda k: module.init(k, *xs))(jax.random.split(r, N))

        if self.latent:
            r_g, r_h = jax.random.split(r_c)
            params["ctx"] = {
                "gru": per_agent(self.encoder, r_g, jnp.zeros((1, C)), jnp.zeros((1, self.x_dim))),
                "head": per_agent(self.prior_head, r_h, jnp.zeros((1, C))),
            }
            params["decoder"] = per_agent(
                self.decoder, r_l, jnp.zeros((1, self.sa_dim + (C if self.dec_history else 0)))
            )
        elif self.use_context:
            params["ctx"] = per_agent(
                self.encoder, r_c, jnp.zeros((1, C)), jnp.zeros((1, self.x_dim))
            )
        if self.segment:
            params["evidence"] = per_agent(
                self.evidence, r_l, jnp.zeros((1, self.n_actions + self.core_dim + 1))
            )
        with_c = jnp.zeros((1, self.sa_dim + C))
        no_c = jnp.zeros((1, self.sa_dim))
        if self.lili:
            params["lili"] = per_agent(self.lili_head, r_l, with_c)
            if self.base_dec:
                params["lili_base"] = per_agent(self.lili_head, r_lb, no_c)
        if self.liam:
            params["liam"] = per_agent(self.liam_head, r_m, with_c)
            if self.base_dec:
                params["liam_base"] = per_agent(self.liam_head, r_mb, no_c)
        return params

    def make_tx(self):
        clip = self.config["MAX_GRAD_NORM"]

        def opt(lr):
            name = str(self.config.get("OPTIMIZER", "radam")).lower()
            base = {"radam": optax.radam, "adam": optax.adam}.get(name)
            if base is None:
                if name != "rmsprop":
                    raise ValueError(f"OPTIMIZER must be radam, adam or rmsprop, got {name!r}.")
                return optax.chain(
                    optax.clip_by_global_norm(clip), optax.rmsprop(lr, decay=0.99, eps=1e-5)
                )
            return optax.chain(optax.clip_by_global_norm(clip), base(learning_rate=lr))

        lr_q = self.config["LR"]
        if self.config.get("LR_LINEAR_DECAY", False):
            lr_q = optax.linear_schedule(
                self.config["LR"], 1e-10,
                self.config["NUM_EPOCHS"] * self.config["NUM_UPDATES"],
            )
        labels = lambda p: {k: jax.tree.map(lambda _: "q" if k == "q" else "aux", v) for k, v in p.items()}
        return optax.multi_transform(
            {"q": opt(lr_q), "aux": opt(float(self.config.get("LPCQ_AUX_LR", 5e-4)))}, labels
        )

    # --------------------------------------------------------------- context
    def transition(self, core, actions, rewards, next_core):
        """x = [o, onehot(a), r, o'] for matching leading shapes."""
        return jnp.concatenate(
            [core, jax.nn.one_hot(actions, self.n_actions), rewards[..., None], next_core],
            axis=-1,
        )

    def ctx_step(self, ctx_params, c, x):
        """c (N, ..., C), x (N, ..., F) -> c' (N, ..., C), each agent its own GRU."""
        if self.latent:
            ctx_params = ctx_params["gru"]
        return jax.vmap(self.encoder.apply)(ctx_params, c, x)

    def log_prior(self, ctx_params, g):
        """Latent mode: log c_t(b) (N, ..., K) from the memory g (N, ..., C)."""
        if self.uniform_prior:
            return jnp.full(g.shape[:-1] + (self.K,), -jnp.log(float(self.K)))
        logits = jax.vmap(self.prior_head.apply)(ctx_params["head"], g)
        return jax.nn.log_softmax(logits, axis=-1)

    def acting_context(self, params, carry):
        """What Q reads at acting time (N, E, Cq): c_t(b) in latent mode, else c_t."""
        if self.latent:
            return jnp.exp(self.log_prior(params["ctx"], carry["c"]))
        return carry["c"]

    def null_context(self, shape):
        """The uninformative context of a given leading shape: uniform c in latent
        mode, zero otherwise."""
        if self.latent:
            return jnp.full(tuple(shape) + (self.K,), 1.0 / self.K)
        return jnp.zeros(tuple(shape) + (self.ctx_dim,))

    def empty_window(self, batch_size):
        shape = (self.n_agents, batch_size)
        return (jnp.zeros((*shape, self.ctx_dim)), jnp.zeros((*shape, self.ctx_dim)),
                jnp.zeros(shape, dtype=jnp.int32))

    def advance_window(self, params, state, transition):
        context, partial, count = state
        partial = self.ctx_step(params, partial, transition)
        count = count + 1
        publish = count == self.window
        return (jnp.where(publish[..., None], partial, context),
                jnp.where(publish[..., None], 0.0, partial),
                jnp.where(publish, 0, count))

    def replay_contexts(self, ctx_params, core, actions, rewards, resets):
        """Contexts c_t (N, T, B, Cq) of a stored rollout, the recursion the agents
        ran while acting: memory = 0 where ``resets`` (episode start or focal unit
        dead), else the GRU update with the previous transition. The last step's
        transition is never used (its o' is not stored). Latent mode returns the
        mode distribution c_t(b) of that memory."""
        if self.latent:
            g = self.replay_memory(ctx_params, core, actions, rewards, resets)
            return jnp.exp(self.log_prior(ctx_params, g))
        return self.replay_memory(ctx_params, core, actions, rewards, resets)

    def replay_memory(self, ctx_params, core, actions, rewards, resets):
        """The context memory (N, T, B, C) of a stored rollout (see replay_contexts)."""
        N, T, B = actions.shape
        if not self.use_context:
            return jnp.zeros((N, T, B, self.ctx_dim))
        nxt = jnp.concatenate([core[:, 1:], core[:, -1:]], axis=1)
        x = self.transition(core, actions, rewards, nxt)

        if self.segment:
            def window_step(state, inputs):
                transition, reset = inputs
                context, partial, count = state
                state = (jnp.where(reset[..., None], 0.0, context),
                         jnp.where(reset[..., None], 0.0, partial),
                         jnp.where(reset, 0, count))
                return self.advance_window(ctx_params, state, transition), state[0]

            _, contexts = jax.lax.scan(
                window_step, self.empty_window(B), (x.swapaxes(0, 1), resets.swapaxes(0, 1))
            )
            return contexts.swapaxes(0, 1)

        def step(c, inp):
            x_t, reset_t = inp
            c = jnp.where(reset_t[..., None], 0.0, c)
            return self.ctx_step(ctx_params, c, x_t), c

        _, cs = jax.lax.scan(
            step,
            jnp.zeros((N, B, self.ctx_dim)),
            (jnp.swapaxes(x, 0, 1), jnp.swapaxes(resets, 0, 1)),
        )
        return jnp.swapaxes(cs, 0, 1)

    # ----------------------------------------------------------------- Q
    def q_input(self, obs, last_act_oh, resets):
        if not self.obs_last_action:
            return obs
        return jnp.concatenate(
            [obs, last_act_oh * (1.0 - resets[..., None].astype(obs.dtype))], axis=-1
        )

    def replay_q(self, q_params, obs, actions, resets, contexts):
        """Q (N, T, B, A) on a stored rollout, own context per step (N, T, B, Cq).
        Latent mode: the acting value of the K branches under c_t."""
        if self.latent:
            return self.combine(contexts, self.q_branches(q_params, obs, actions, resets))
        N, T, B = actions.shape
        prev = jax.nn.one_hot(actions, self.n_actions)
        prev = jnp.concatenate([jnp.zeros_like(prev[:, :1]), prev[:, :-1]], axis=1)
        hs = ScannedRNN.initialize_carry(self.hidden, N, B)
        _, q = self.apply_q(q_params, hs, self.q_input(obs, prev, resets), resets, contexts[..., None, :])
        return q[..., 0, :]

    def branch_contexts(self, lead):
        """one-hot(b) for every branch, broadcastable to (N, *lead, K, K)."""
        return jnp.broadcast_to(jnp.eye(self.K), (self.n_agents,) + (1,) * lead + (self.K, self.K))

    def q_branches(self, q_params, obs, actions, resets):
        """Latent mode: Q_psi(h_t, a, b) (N, T, B, K, A) on a stored rollout."""
        N, T, B = actions.shape
        prev = jax.nn.one_hot(actions, self.n_actions)
        prev = jnp.concatenate([jnp.zeros_like(prev[:, :1]), prev[:, :-1]], axis=1)
        hs = ScannedRNN.initialize_carry(self.hidden, N, B)
        _, q = self.apply_q(q_params, hs, self.q_input(obs, prev, resets), resets, self.branch_contexts(2))
        return q

    def combine(self, c, q_b):
        """Acting value from the branches: sum_b c(b) Q(., b) or max_b Q(., b)."""
        if self.act_mode == "max":
            return q_b.max(axis=-2)
        return jnp.einsum("...k,...ka->...a", c, q_b)

    # ------------------------------------------------------ batch structure
    def batch_masks(self, dones_i, ep_start):
        """dones_i (N, T, B) per-agent dones, ep_start (T, B) -> dict of masks.

        resets[t]     episode start or focal unit dead at obs t (memory cleared)
        alive[t]      focal unit alive at obs t (its transition t is live)
        term_next[t]  transition t ends the agent's episode (episode end or death)
        has_next[t]   o_{t+1} is stored and belongs to t's episode
        alive_next[t] has_next and the focal unit is alive at t + 1
        """
        ep = jnp.broadcast_to(ep_start[None], dones_i.shape)
        resets = dones_i | ep
        alive = ~(dones_i & ~ep)
        if self.segment:
            resets = resets | jnp.concatenate([jnp.zeros_like(alive[:, :1]), ~alive[:, :-1]], axis=1)
        nxt_ep = jnp.concatenate([ep[:, 1:], jnp.ones_like(ep[:, :1])], axis=1)
        nxt_dead = jnp.concatenate([dones_i[:, 1:], jnp.zeros_like(dones_i[:, :1])], axis=1)
        has_next = ~nxt_ep
        return {
            "resets": resets,
            "alive": alive,
            "term_next": resets[:, 1:],  # (N, T-1)
            "has_next": has_next,
            "alive_next": has_next & ~nxt_dead,
        }

    # ------------------------------------------------------------ aux heads
    def segment_loss(self, params, batch, contexts, masks):
        """Pair completed contexts with the next window's local transition evidence.

        Use a different replay column of the same agent at the same time index
        as the negative. Both columns must contain eligible transitions.
        """
        length = contexts.shape[1]
        time = jnp.broadcast_to(jnp.arange(length)[None, :, None], masks["resets"].shape)
        start = jax.lax.cummax(jnp.where(masks["resets"], time, 0), axis=1)
        valid = ((time - start >= self.window) & masks["alive"] & masks["alive_next"])[:, :-1]
        valid = valid & jnp.roll(valid, 1, axis=2) & (contexts.shape[2] > 1)
        evidence = jnp.concatenate([
            jax.nn.one_hot(batch["actions"][:, :-1], self.n_actions),
            batch["core"][:, 1:] - batch["core"][:, :-1],
            batch["rewards"][:, :-1, :, None],
        ], axis=-1)
        features = self._head(self.evidence, params["evidence"], evidence)
        own = contexts[:, :-1]
        donor = jnp.roll(own, 1, axis=2)
        margin = ((own - donor) * features).sum(axis=-1) / self.ctx_dim ** 0.5
        n = valid.sum()
        loss = jnp.where(valid, jax.nn.softplus(-margin), 0.0).sum() / jnp.maximum(n, 1)
        wins = (margin > 0).astype(jnp.float32) + 0.5 * (margin == 0)
        acc = jnp.where(valid, wins, 0.0).sum() / jnp.maximum(n, 1)
        return loss, {"lpcq_segment_loss": loss, "lpcq_segment_accuracy": acc,
                      "lpcq_segment_pairs": n}

    def latent_outcomes(self, batch, masks):
        """y_t = (r_t, o_{t+1} - o_t) (N, T, B, D) and its validity (N, T, B, D):
        reward on every live step (incl. the last one), the observation change
        only when o_{t+1} is stored, in t's episode, and the focal unit is alive
        at t + 1 (the auto-reset obs and a dead unit's zeroed obs are never
        targets)."""
        core = batch["core"]
        nxt = jnp.concatenate([core[:, 1:], core[:, -1:]], axis=1)
        y = jnp.concatenate([batch["rewards"][..., None], nxt - core], axis=-1)
        m_obs = masks["alive"] & masks["alive_next"]
        mask = jnp.concatenate(
            [masks["alive"][..., None], jnp.broadcast_to(m_obs[..., None], core.shape)], axis=-1
        )
        return y, mask

    def latent_loglik(self, params, batch, g, masks):
        """log p_theta(y_t | o_t, a_t, b) summed over the valid outcome dims
        (N, T, B, K). y is normalised with stop-gradient statistics of the focal
        agent's own valid entries in the batch (never another agent's data)."""
        y, mask = self.latent_outcomes(batch, masks)
        m = mask.astype(jnp.float32)
        cnt = jnp.maximum(m.sum((1, 2), keepdims=True), 1.0)
        mu = (y * m).sum((1, 2), keepdims=True) / cnt
        sd = jnp.sqrt((((y - mu) ** 2) * m).sum((1, 2), keepdims=True) / cnt)
        yn = jax.lax.stop_gradient((y - mu) / jnp.maximum(sd, self.norm_eps))
        yn = jnp.where(mask, yn, 0.0)
        inp = [batch["core"], jax.nn.one_hot(batch["actions"], self.n_actions)]
        if self.dec_history:
            inp.append(g)
        out = self._head(self.decoder, params["decoder"], jnp.concatenate(inp, axis=-1))
        out = out.reshape(out.shape[:-1] + (self.K, 2, self.y_dim))
        mean, raw = out[..., 0, :], out[..., 1, :]
        lo, hi = self.logvar_range
        logvar = lo + (hi - lo) * jax.nn.sigmoid(raw)
        ll = -0.5 * ((yn[..., None, :] - mean) ** 2 * jnp.exp(-logvar) + logvar + jnp.log(2 * jnp.pi))
        return (ll * m[..., None, :]).sum(-1)

    def latent_model_loss(self, params, batch, g, logc, masks):
        """L_model = -log sum_b c_t(b) p(y_t | o_t, a_t, b) + lambda KL(cbar || U),
        the stop-gradient posterior w_t(b) (N, T, B, K) and diagnostics.
        Gradients reach the prior (through ``logc``) and the decoder."""
        N, K = self.n_agents, self.K
        step = masks["alive"]  # transitions with at least one valid outcome
        ll = self.latent_loglik(params, batch, g, masks)
        nll = -jax.nn.logsumexp(logc + ll, axis=-1)
        nll_i, n_i = masked_mean(nll, step, N)
        c = jnp.exp(logc)
        cbar = jnp.where(step[..., None], c, 0.0).reshape(N, -1, K).sum(1) / jnp.maximum(n_i, 1.0)[:, None]
        kl_i = jnp.where(n_i > 0, (cbar * jnp.log(cbar + 1e-8)).sum(-1) + jnp.log(float(K)), 0.0)
        loss = nll_i.mean() + self.kl_weight * kl_i.mean()

        w = jax.nn.softmax(logc + ll / self.post_temp, axis=-1)
        w = jax.lax.stop_gradient(jnp.where(step[..., None], w, c))

        sg = jax.lax.stop_gradient
        ll_, logc_, cbar_ = sg(ll), sg(logc), sg(cbar)
        nll_u, _ = masked_mean(-jax.nn.logsumexp(ll_ - jnp.log(float(K)), axis=-1), step, N)
        log_cbar = jnp.log(cbar_ + 1e-8).reshape((N,) + (1,) * (ll.ndim - 2) + (K,))
        nll_m, _ = masked_mean(-jax.nn.logsumexp(log_cbar + ll_, axis=-1), step, N)
        ent = lambda p: -(p * jnp.log(p + 1e-8)).sum(-1)
        h_c, _ = masked_mean(ent(sg(c)), step, N)
        h_w, _ = masked_mean(ent(w), step, N)
        agree, _ = masked_mean((jnp.argmax(w, -1) == jnp.argmax(logc_, -1)).astype(jnp.float32), step, N)
        stats = {
            "lpcq_latent_nll": sg(nll_i).mean(),
            "lpcq_latent_nll_uniform": nll_u.mean(),  # c replaced by Uniform(K)
            "lpcq_latent_nll_marginal": nll_m.mean(),  # c replaced by the agent's batch mean
            "lpcq_latent_gain": (nll_m - sg(nll_i)).mean(),  # predictive gain of c_t over cbar
            "lpcq_latent_kl_uniform": sg(kl_i).mean(),
            "lpcq_latent_usage_max": cbar_.max(-1).mean(),
            "lpcq_latent_prior_entropy": h_c.mean(),
            "lpcq_latent_post_entropy": h_w.mean(),
            "lpcq_latent_post_agree": agree.mean(),
            "lpcq_latent_n": n_i.sum(),
        }
        return loss, w, stats

    def labels(self, core, rewards, masks):
        """Targets and validity masks of every stored transition (N, T, B, ...)."""
        tg = self.targets
        nxt = jnp.concatenate([core[:, 1:], jnp.zeros_like(core[:, -1:])], axis=1)
        lab = tg.labels(core, nxt)
        alive, has_next, alive_next = masks["alive"], masks["has_next"], masks["alive_next"]
        obs_ok = alive & has_next
        lab["reward"] = rewards
        lab["m_reward"] = alive  # a reward on the final live action is a label
        lab["m_health"] = obs_ok  # own health falls to 0 on death: a valid label
        lab["m_vis"] = (obs_ok & alive_next)[..., None]  # a dead unit sees nothing
        lab["m_mate"] = (obs_ok & alive_next)[..., None] & lab["mate_vis"]
        return lab

    def _head(self, module, params, inp):
        return jax.vmap(module.apply)(params, inp)

    def aux_losses(self, params, core, actions, contexts, lab, stats=False):
        """Auxiliary losses (scalar) and metrics. ``contexts`` keeps its gradient
        (the heads train the context network)."""
        N = self.n_agents
        tg = self.targets
        sa = jnp.concatenate([core, jax.nn.one_hot(actions, self.n_actions)], axis=-1)
        sac = jnp.concatenate([sa, contexts], axis=-1)
        total = jnp.zeros(())
        m = {}

        def lili_terms(out):
            r_hat, h_hat, v_hat = out[..., 0], out[..., 1], out[..., 2 : 2 + tg.n_bin]
            l_r, n_r = masked_mean(
                optax.huber_loss(r_hat, lab["reward"], delta=self.huber_delta), lab["m_reward"], N
            )
            l_h, n_h = masked_mean(
                optax.huber_loss(h_hat, lab["health_delta"], delta=self.huber_delta), lab["m_health"], N
            )
            bce = optax.sigmoid_binary_cross_entropy(v_hat, lab["enemy_vis"])
            l_v, n_v = masked_mean(bce, lab["m_vis"], N)
            acc_v, _ = masked_mean(((v_hat > 0) == (lab["enemy_vis"] > 0.5)).astype(jnp.float32), lab["m_vis"], N)
            loss = self.w_rew * l_r + self.w_dyn * 0.5 * (l_h + l_v)
            return loss.mean(), {
                "reward": l_r.mean(), "health": l_h.mean(), "vis": l_v.mean(),
                "vis_acc": acc_v.mean(), "n_reward": n_r.sum(), "n_health": n_h.sum(),
                "n_vis": n_v.sum(),
            }

        def liam_terms(out):
            logits = out.reshape(out.shape[:-1] + (tg.n_mates, tg.n_classes))
            y = lab["mate_cls"]
            ce = optax.softmax_cross_entropy_with_integer_labels(logits, y)
            mask = lab["m_mate"]
            l_m, n_m = masked_mean(ce, mask, N)
            pred = jnp.argmax(logits, -1)
            hit = (pred == y).astype(jnp.float32)
            acc, _ = masked_mean(hit, mask, N)
            acc_att, n_att = masked_mean(hit, mask & (y > 0), N)
            # macro accuracy: mean recall over the classes present in the batch
            cls = jnp.arange(tg.n_classes)
            in_c = mask[..., None] & (y[..., None] == cls)
            rec_n = (in_c & (pred[..., None] == cls)).sum(tuple(range(in_c.ndim - 1)))
            rec_d = in_c.sum(tuple(range(in_c.ndim - 1)))
            present = rec_d > 0
            macro = jnp.where(present, rec_n / jnp.maximum(rec_d, 1), 0.0).sum() / jnp.maximum(present.sum(), 1)
            return l_m.mean(), {
                "mate": l_m.mean(), "mate_acc": acc.mean(), "mate_acc_attack": acc_att.mean(),
                "mate_acc_macro": macro, "n_mate": n_m.sum(), "n_mate_attack": n_att.sum(),
            }

        if self.lili:
            loss, d = lili_terms(self._head(self.lili_head, params["lili"], sac))
            total = total + loss
            m.update({f"lpcq_lili_{k}": v for k, v in d.items()})
            if self.base_dec:
                loss_b, d = lili_terms(self._head(self.lili_head, params["lili_base"], sa))
                total = total + loss_b
                m.update({f"lpcq_lili_base_{k}": v for k, v in d.items() if not k.startswith("n_")})
        if self.liam:
            loss, d = liam_terms(self._head(self.liam_head, params["liam"], sac))
            total = total + self.w_mate * loss
            m.update({f"lpcq_liam_{k}": v for k, v in d.items()})
            if self.base_dec:
                loss_b, d = liam_terms(self._head(self.liam_head, params["liam_base"], sa))
                total = total + self.w_mate * loss_b
                m.update({f"lpcq_liam_base_{k}": v for k, v in d.items() if not k.startswith("n_")})
            # persistence baseline: the command visible in o_t
            hit = (lab["mate_prev"] == lab["mate_cls"]).astype(jnp.float32)
            acc_p, _ = masked_mean(hit, lab["m_mate"], N)
            acc_pa, _ = masked_mean(hit, lab["m_mate"] & (lab["mate_cls"] > 0), N)
            m["lpcq_liam_persist_acc"] = acc_p.mean()
            m["lpcq_liam_persist_acc_attack"] = acc_pa.mean()
        return total, m

    # ------------------------------------------------------------- acting
    def init_carry(self, E):
        carry = {
            "hs": ScannedRNN.initialize_carry(self.hidden, self.n_agents, E),
            "c": jnp.zeros((self.n_agents, E, self.ctx_dim)),
            "last_act": jnp.zeros((self.n_agents, E, self.n_actions)),
            "age": jnp.zeros((E,), jnp.int32),
        }
        if self.segment:
            _, carry["partial"], carry["count"] = self.empty_window(E)
            carry["dead"] = jnp.zeros((self.n_agents, E), dtype=bool)
        return carry

    def stack(self, d):
        return jnp.stack([d[a] for a in self.agents], axis=0)

    def act_q(self, carry, dones):
        """Start of an acting step: ``dones`` (dict of (E,)) as returned by the
        previous env step. Clears the memory where the episode starts or the
        focal unit is dead; returns (carry with c_t and the episode age, resets
        (N, E))."""
        ep_start = dones["__all__"]
        resets = self.stack(dones) | ep_start[None]
        if self.segment:
            resets = resets | carry["dead"]
            carry = {**carry, "partial": jnp.where(resets[..., None], 0.0, carry["partial"]),
                     "count": jnp.where(resets, 0, carry["count"]),
                     "dead": self.stack(dones) & ~ep_start[None]}
        c = jnp.where(resets[..., None], 0.0, carry["c"])
        age = jnp.where(ep_start, 0, carry["age"])
        return {**carry, "c": c, "age": age}, resets

    def q_values(self, params, carry, obs, resets, c_used):
        """(new hidden, acting Q (N, E, A)); ``c_used`` (N, E, Cq)."""
        _obs = self.q_input(self.stack(obs), carry["last_act"], resets)[:, None]
        if self.latent:
            hs, q_b = self.apply_q(params["q"], carry["hs"], _obs, resets[:, None], self.branch_contexts(2))
            return hs, self.combine(c_used, q_b[:, 0])
        hs, q = self.apply_q(params["q"], carry["hs"], _obs, resets[:, None], c_used[:, None, :, None, :])
        return hs, q[:, 0, :, 0, :]

    def after_step(self, params, carry, obs, actions, rewards, new_obs, hs):
        """Context update with the transition just played (actions (N, E),
        rewards (N, E) scaled), new hidden state, last action, age + 1."""
        c = carry["c"]
        if self.use_context:
            x = self.transition(
                self.stack(obs)[..., : self.core_dim], actions, rewards,
                self.stack(new_obs)[..., : self.core_dim],
            )
            if self.segment:
                c, partial, count = self.advance_window(
                    params["ctx"], (c, carry["partial"], carry["count"]), x
                )
                carry = {**carry, "partial": partial, "count": count}
            else:
                c = self.ctx_step(params["ctx"], c, x)
        return {
            **carry,
            "hs": hs,
            "c": c,
            "last_act": jax.nn.one_hot(actions, self.n_actions),
            "age": carry["age"] + 1,
        }


def greedy(q_vals, avail):
    return jnp.argmax(q_vals - (1 - avail) * 1e10, axis=-1)


def eps_greedy(rng, q_vals, eps, avail):
    """q_vals (E, A), eps (E,), avail (E, A)."""
    rng_a, rng_e = jax.random.split(rng)
    g = greedy(q_vals, avail)
    rand = jax.vmap(
        lambda k, v: jax.random.choice(k, jnp.arange(v.shape[-1]), p=v / v.sum())
    )(jax.random.split(rng_a, avail.shape[0]), avail)
    return jnp.where(jax.random.uniform(rng_e, g.shape) < eps, rand, g)


def make_rollout(agent: LPCQ, manager, rew_scale, shaping_config=None):
    """Batched rollout from an env reset. ``ctx_fn(c, age, t, data) -> c_used``
    replaces the context Q reads (c_t(b) in latent mode; the own memory keeps
    evolving); used by the
    intervention tests. Returns (Timestep (T, ...), infos (T, ...), extras)."""

    def rollout(params, rng, num_steps, eps, ctx_fn=None, ctx_data=None, timesteps_done=0):
        E = manager.batch_size
        N = agent.n_agents
        rng, rng_r = jax.random.split(rng)
        obs, env_state = manager.batch_reset(rng_r)
        dones = {a: jnp.zeros((E,), dtype=bool) for a in agent.agents + ["__all__"]}

        def step(state, t):
            carry, obs, dones, env_state, rng = state
            rng, rng_a, rng_s = jax.random.split(rng, 3)
            carry, resets = agent.act_q(carry, dones)
            c_act = agent.acting_context(params, carry)
            c_used = c_act if ctx_fn is None else ctx_fn(c_act, carry["age"], t, ctx_data)
            hs, q = agent.q_values(params, carry, obs, resets, c_used)
            avail = manager.get_valid_actions(env_state.env_state)
            avail_b = agent.stack(avail)
            eps_b = jnp.broadcast_to(eps, (N, E))
            actions = jax.vmap(eps_greedy)(jax.random.split(rng_a, N), q, eps_b, avail_b)
            act_d = {a: actions[i] for i, a in enumerate(agent.agents)}
            new_obs, new_env_state, rewards, new_dones, infos = manager.batch_step(rng_s, env_state, act_d)
            if shaping_config is not None:
                rewards, infos = schedules.add_shaped_reward(rewards, infos, timesteps_done, shaping_config)
            else:
                infos = schedules.drop_shaped_reward(infos)
            rewards = jax.tree.map(lambda x: rew_scale * x, rewards)
            r_b = agent.stack(rewards)
            ts = Timestep(
                obs={a: obs[a] for a in agent.agents},
                actions=act_d,
                rewards={a: rewards[a] for a in agent.agents},
                dones=dones,
                avail_actions=avail,
            )
            extras = {
                "c": c_act, "c_used": c_used, "q": q, "resets": resets,
                "age": carry["age"], "greedy": greedy(q, avail_b),
            }
            carry = agent.after_step(params, carry, obs, actions, r_b, new_obs, hs)
            return (carry, new_obs, new_dones, new_env_state, rng), (ts, infos, extras)

        _, (ts, infos, extras) = jax.lax.scan(
            step, (agent.init_carry(E), obs, dones, env_state, rng), jnp.arange(num_steps)
        )
        return ts, infos, extras

    return rollout


def batch_from_timesteps(agent: LPCQ, ts):
    """Timestep with (T, B) leading axes -> replay arrays (N, T, B, ...)."""
    st = agent.stack
    return {
        "obs": st(ts.obs),
        "core": st(ts.obs)[..., : agent.core_dim],
        "actions": st(ts.actions),
        "rewards": st(ts.rewards),
        "dones_i": st(ts.dones),
        "ep_start": ts.dones["__all__"],
        "avail": st(ts.avail_actions),
    }


def replay_forward(agent: LPCQ, params, batch):
    """Contexts and Q of a stored batch (the replay pass of the learner)."""
    masks = agent.batch_masks(batch["dones_i"], batch["ep_start"])
    ctx_p = params.get("ctx")
    c = agent.replay_contexts(ctx_p, batch["core"], batch["actions"], batch["rewards"], masks["resets"])
    q = agent.replay_q(params["q"], batch["obs"], batch["actions"], masks["resets"], c)
    return c, q, masks


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def make_train(config, env):
    config["NUM_UPDATES"] = config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    eps_scheduler = optax.linear_schedule(
        init_value=config["EPS_START"],
        end_value=config["EPS_FINISH"],
        transition_steps=schedules.eps_decay_updates(config),
    )
    rew_scale = config.get("REW_SCALE", 1)
    gamma = config["GAMMA"]

    def train(rng, runner_state=None, num_updates=None):
        original_seed = rng[0]
        wrapped_env = CTRolloutManager(env, batch_size=config["NUM_ENVS"])
        test_env = CTRolloutManager(env, batch_size=config["TEST_NUM_ENVS"])
        agent = LPCQ(config, env, wrapped_env)
        rollout = make_rollout(agent, wrapped_env, rew_scale, shaping_config=config)
        test_rollout = make_rollout(agent, test_env, rew_scale)

        rng, _rng = jax.random.split(rng)
        params = agent.init_params(_rng)
        train_state = CustomTrainState.create(
            apply_fn=agent.qnet.apply, params=params, target_network_params=params,
            tx=agent.make_tx(),
        )

        # buffer: one item = one rollout of one env (starts at an env reset)
        rng, _rng = jax.random.split(rng)
        sample_ts, _, _ = make_rollout(agent, wrapped_env, rew_scale)(
            params, _rng, config["NUM_STEPS"], 1.0
        )
        sample_traj_unbatched = jax.tree.map(lambda x: x[:, 0], sample_ts)
        buffer = fbx.make_trajectory_buffer(
            max_length_time_axis=config["BUFFER_SIZE"] // config["NUM_ENVS"],
            min_length_time_axis=config["BUFFER_BATCH_SIZE"],
            sample_batch_size=config["BUFFER_BATCH_SIZE"],
            add_batch_size=config["NUM_ENVS"],
            sample_sequence_length=1,
            period=1,
        )
        buffer = FlatTrajectoryBuffer(buffer, sample_traj_unbatched)
        buffer_state = buffer.init(sample_traj_unbatched)

        def _update_step(runner_state, unused):
            train_state, buffer_state, test_state, rng = runner_state
            rng, _rng = jax.random.split(rng)
            eps = eps_scheduler(train_state.n_updates)
            ts, infos, extras = rollout(
                train_state.params, _rng, config["NUM_STEPS"], eps,
                timesteps_done=train_state.timesteps,
            )
            train_state = train_state.replace(
                timesteps=train_state.timesteps + config["NUM_STEPS"] * config["NUM_ENVS"]
            )
            buffer_state = buffer.add(
                buffer_state, jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1)[:, np.newaxis], ts)
            )

            def _learn_phase(carry, _):
                train_state, rng = carry
                rng, rng_s = jax.random.split(rng)
                mb = buffer.sample(buffer_state, rng_s).experience
                mb = jax.tree.map(lambda x: jnp.swapaxes(x[:, 0], 0, 1), mb)  # (T, B, ...)
                batch = batch_from_timesteps(agent, mb)
                masks = agent.batch_masks(batch["dones_i"], batch["ep_start"])
                tp = train_state.target_network_params

                # target: contexts rebuilt with the target context weights
                c_tgt = agent.replay_contexts(
                    tp.get("ctx"), batch["core"], batch["actions"], batch["rewards"], masks["resets"]
                )
                q_tgt = agent.replay_q(tp["q"], batch["obs"], batch["actions"], masks["resets"], c_tgt)
                q_tgt = jax.lax.stop_gradient(q_tgt)
                lab = agent.labels(batch["core"], batch["rewards"], masks) if (agent.lili or agent.liam) else None

                def _loss_fn(params):
                    sg = jax.lax.stop_gradient
                    model = None
                    if agent.latent:
                        g = agent.replay_memory(
                            params["ctx"], batch["core"], batch["actions"], batch["rewards"], masks["resets"]
                        )
                        logc = agent.log_prior(params["ctx"], g)
                        model = agent.latent_model_loss(params, batch, g, logc, masks)
                        c = jnp.exp(logc)
                        q_b = agent.q_branches(params["q"], batch["obs"], batch["actions"], masks["resets"])
                        q = agent.combine(sg(c), q_b)
                        chosen_b = jnp.take_along_axis(
                            q_b, batch["actions"][..., None, None], axis=-1
                        )[..., 0]  # (N, T, B, K)
                        chosen = agent.combine(sg(c), chosen_b[..., None])[..., 0]
                    else:
                        c = agent.replay_contexts(
                            params.get("ctx"), batch["core"], batch["actions"], batch["rewards"], masks["resets"]
                        )
                        # TD trains Q only: stop the gradient at Q's context input
                        q = agent.replay_q(
                            params["q"], batch["obs"], batch["actions"], masks["resets"], sg(c),
                        )
                        chosen = jnp.take_along_axis(q, batch["actions"][..., None], axis=-1)[..., 0]
                    a_star = greedy(sg(q), batch["avail"])
                    v_next = jnp.take_along_axis(q_tgt, a_star[..., None], axis=-1)[..., 0]
                    target = batch["rewards"][:, :-1] + (1.0 - masks["term_next"].astype(jnp.float32)) * gamma * v_next[:, 1:]
                    target = sg(target)
                    td_mask = masks["alive"][:, :-1]
                    if agent.latent and agent.td_weight != "mixture":
                        # branch TD, weighted by the posterior (or the prior) over b
                        wt = model[1] if agent.td_weight == "posterior" else sg(c)
                        sq = (wt[:, :-1] * (chosen_b[:, :-1] - target[..., None]) ** 2).sum(-1)
                    else:
                        sq = (chosen[:, :-1] - target) ** 2
                    err = jnp.where(td_mask, sq, 0.0)
                    td_loss = err.sum() / jnp.maximum(td_mask.sum(), 1)
                    aux = {
                        "td_loss": td_loss,
                        "qvals": jnp.where(td_mask, chosen[:, :-1], 0.0).sum() / jnp.maximum(td_mask.sum(), 1),
                        "lpcq_td_valid": td_mask.mean(),
                    }
                    loss = td_loss
                    if model is not None:
                        loss = loss + model[0]
                        aux["lpcq_latent_loss"] = model[0]
                        aux.update(model[2])
                        # spread of the branch values at the taken action
                        spread = sg(chosen_b.max(-1) - chosen_b.min(-1))
                        aux["lpcq_latent_branch_spread"] = (
                            jnp.where(masks["alive"], spread, 0.0).sum() / jnp.maximum(masks["alive"].sum(), 1)
                        )
                    if agent.segment:
                        aux_loss, stats = agent.segment_loss(params, batch, c, masks)
                        loss = loss + aux_loss
                        aux.update(stats)
                    if lab is not None:
                        aux_loss, aux_m = agent.aux_losses(params, batch["core"], batch["actions"], c, lab)
                        loss = loss + aux_loss
                        aux["lpcq_aux_loss"] = aux_loss
                        aux.update(aux_m)
                    if agent.use_context and not agent.latent:
                        live = masks["alive"][..., None]
                        aux["lpcq_ctx_norm"] = (
                            jnp.where(live[..., 0], jnp.linalg.norm(c, axis=-1), 0.0).sum()
                            / jnp.maximum(live.sum(), 1)
                        )
                        aux["lpcq_ctx_batch_std"] = jax.lax.stop_gradient(c).std(axis=2).mean()
                    return loss, aux

                (loss, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(train_state.params)
                train_state = train_state.apply_gradients(grads=grads)
                train_state = train_state.replace(grad_steps=train_state.grad_steps + 1)
                aux["loss"] = loss
                return (train_state, rng), aux

            def _no_learn(train_state, rng):
                shape = jax.eval_shape(
                    lambda ts, r: jax.lax.scan(_learn_phase, (ts, r), None, config["NUM_EPOCHS"])[1],
                    train_state, rng,
                )
                return (train_state, rng), jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), shape)

            rng, _rng = jax.random.split(rng)
            is_learn_time = buffer.can_sample(buffer_state) & (
                train_state.timesteps > config["LEARNING_STARTS"]
            )
            (train_state, rng), learn_metrics = jax.lax.cond(
                is_learn_time,
                lambda ts, r: jax.lax.scan(_learn_phase, (ts, r), None, config["NUM_EPOCHS"]),
                _no_learn,
                train_state,
                _rng,
            )
            train_state = jax.lax.cond(
                train_state.n_updates % config["TARGET_UPDATE_INTERVAL"] == 0,
                lambda ts: ts.replace(
                    target_network_params=optax.incremental_update(
                        ts.params, ts.target_network_params, config["TAU"]
                    )
                ),
                lambda ts: ts,
                operand=train_state,
            )
            train_state = train_state.replace(n_updates=train_state.n_updates + 1)
            metrics = {
                "env_step": train_state.timesteps,
                "update_steps": train_state.n_updates,
                "grad_steps": train_state.grad_steps,
                "lpcq_eps": eps,
            }
            metrics.update(jax.tree.map(lambda x: x.mean(), learn_metrics))
            metrics.update(
                jax.tree.map(
                    lambda x: jnp.nanmean(jnp.where(infos["returned_episode"], x, jnp.nan)),
                    {k: v for k, v in infos.items() if k.startswith("returned_")},
                )
            )

            if config.get("TEST_DURING_TRAINING", True):
                rng, _rng = jax.random.split(rng)
                test_state = jax.lax.cond(
                    train_state.n_updates % max(1, int(config["NUM_UPDATES"] * config["TEST_INTERVAL"])) == 0,
                    lambda _: get_greedy_metrics(_rng, train_state),
                    lambda _: test_state,
                    operand=None,
                )
                metrics.update({"test_" + k: v for k, v in test_state.items()})

            if config["WANDB_MODE"] != "disabled":

                def callback(metrics, original_seed):
                    if config.get("WANDB_LOG_ALL_SEEDS", False):
                        metrics.update({f"rng{int(original_seed)}/{k}": v for k, v in metrics.items()})
                    if checkpointing.should_log(metrics):
                        wandb.log(metrics)

                jax.debug.callback(callback, metrics, original_seed)

            return (train_state, buffer_state, test_state, rng), metrics

        def get_greedy_metrics(rng, train_state):
            """Greedy evaluation: every agent acts on its own context."""
            if not config.get("TEST_DURING_TRAINING", True):
                return None
            _, infos, _ = test_rollout(train_state.params, rng, config["TEST_NUM_STEPS"], 0.0)
            return jax.tree.map(
                lambda x: jnp.nanmean(jnp.where(infos["returned_episode"], x, jnp.nan)),
                {k: v for k, v in infos.items() if k.startswith("returned_")},
            )

        rng, _rng = jax.random.split(rng)
        test_state = get_greedy_metrics(_rng, train_state)
        rng, _rng = jax.random.split(rng)
        if runner_state is None:
            runner_state = (train_state, buffer_state, test_state, _rng)
        if num_updates is None:
            num_updates = config["NUM_UPDATES"]
        runner_state, metrics = jax.lax.scan(_update_step, runner_state, None, num_updates)
        return {"runner_state": runner_state, "metrics": metrics}

    return train


# --------------------------------------------------------------------------- #
# Save / load inference weights
# --------------------------------------------------------------------------- #
def inference_meta(agent: LPCQ, config):
    return {
        "alg": "lpcq",
        "arm": agent.arm,
        "agents": agent.agents,
        "n_actions": agent.n_actions,
        "core_dim": agent.core_dim,
        "obs_size": agent.obs_size,
        "ctx_dim": agent.ctx_dim,
        "mode": agent.mode,
        "latent_k": agent.K if agent.latent else None,
        "q_ctx_dim": agent.q_ctx_dim,
        "hidden": agent.hidden,
        "obs_last_action": agent.obs_last_action,
        "action_layout": None if agent.targets is None else agent.targets.action_layout(),
        "rew_scale": config.get("REW_SCALE", 1),
    }


def save_inference(save_dir, stem, params, config, agent):
    from jaxmarl.wrappers.baselines import save_params

    os.makedirs(save_dir, exist_ok=True)
    save_params(params, os.path.join(save_dir, f"{stem}.safetensors"))
    OmegaConf.save(OmegaConf.create({**config, "LPCQ_MODE": agent.mode}), os.path.join(save_dir, f"{stem}_config.yaml"))
    with open(os.path.join(save_dir, f"{stem}_meta.json"), "w") as f:
        json.dump(inference_meta(agent, config), f, indent=2)


def load_inference(path_stem):
    """(params, config) from ``<stem>.safetensors`` and ``<stem>_config.yaml``."""
    from jaxmarl.wrappers.baselines import load_params

    params = jax.tree.map(jnp.asarray, load_params(f"{path_stem}.safetensors"))
    config = OmegaConf.to_container(OmegaConf.load(f"{path_stem}_config.yaml"))
    config.setdefault("LPCQ_MODE", "parallel")  # pre-window inference checkpoints
    return params, config


def build_agent(config, batch_size):
    """(agent, manager, env) for a saved or merged config."""
    env, _ = env_from_config(copy.deepcopy(config))
    manager = CTRolloutManager(env, batch_size=batch_size)
    return LPCQ(config, env, manager), manager, env


def single_run(config):
    config = {**config, **config["alg"]}
    alg_name = config.get("ALG_NAME", "lpcq_rnn")
    env, env_name = env_from_config(copy.deepcopy(config))
    probe = LPCQ(config, env, CTRolloutManager(env, batch_size=1))
    if alg_name == "lpcq_rnn":
        alg_name = f"lpcq_rnn_{probe.arm}"
    alg_name = alg_name + param_sharing.tag(config)  # '_ind' with per-agent networks
    config["ALG_NAME"] = alg_name
    print("Config:\n", OmegaConf.to_yaml(config))

    ckpt_dir = checkpointing.checkpoint_dir(config, alg_name, env_name)
    checkpointing.init_wandb(
        ckpt_dir,
        entity=config["ENTITY"],
        project=config["PROJECT"],
        tags=[alg_name.upper(), env_name.upper(), f"jax_{jax.__version__}"],
        name=f"{alg_name}_{env_name}_s{config['SEED']}",
        job_type=alg_name,
        config=config,
        mode=config["WANDB_MODE"],
    )
    rng = jax.random.PRNGKey(config["SEED"])
    rngs = jax.random.split(rng, config["NUM_SEEDS"])
    runner_state = checkpointing.train(config, make_train(config, env), rngs, ckpt_dir)

    if config.get("SAVE_PATH", None) is not None:
        model_state = runner_state[0]
        save_dir = os.path.join(config["SAVE_PATH"], env_name)
        for i, _ in enumerate(rngs):
            params = jax.tree.map(lambda x: x[i], model_state.params)
            stem = f"{alg_name}_{env_name}_seed{config['SEED']}_vmap{i}"
            save_inference(save_dir, stem, params, config, probe)
            print(f"[lpcq] saved {os.path.join(save_dir, stem)}")


@hydra.main(version_base=None, config_path="./config", config_name="config")
def main(config):
    config = OmegaConf.to_container(config)
    single_run(config)


if __name__ == "__main__":
    main()
