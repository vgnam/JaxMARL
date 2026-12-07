"""CC-RAC: a causal context learned as in CORRO, that the agent acts on.

Developed from HC-RAC (``rac_rnn.py``, ``CONTEXT_LABELER: corac``); kept in its own
file so it can be debugged apart from RAC. Every agent i learns its context on its
own local data only; by default (``CCRAC_PER_AGENT``) every agent has its own
context network (transition encoder and aggregator):

  * the "task" of an episode is what the teammates do in it; the agent's own
    behaviour (its private exploration level) plays the role of CORRO's behaviour
    policy, which the context must not encode.
  * transition encoder, as CORRO (Yuan & Lu, 2022): an MLP maps every transition
    x_s = [o_s, onehot(a_s), r_s, o_{s+1}] (raw observations without the agent-id
    one-hot) to a unit vector z_s. By default it is trained by CORRO's InfoNCE:
      - anchor x_t, positive x_t' (t' != t, same episode of the same agent);
      - negatives x*_k = [o_t, onehot(a_t), r*_k, o*_k], k = 1..CCRAC_CORRO_NEGATIVES,
        with (r*_k, o*_k) generated for (o_t, a_t) by CORRO's CVAE
        p(r, o' | o, a, u), u ~ N(0, I), fitted on the agent's transitions of
        the batch, i.e. over all teammate configurations (CCRAC_CORRO_NEG=cvae).
        CCRAC_CORRO_NEG=reward instead keeps o_{t+1} and draws r* from the
        other reward values of the batch (reward randomisation);
      - score cos(z, z') / CCRAC_TEMPERATURE.
    The negatives share (o_t, a_t) with the anchor, so neither the map, the
    agent's position nor its own action helps telling them apart: only how
    (r, o') departs from what (o_t, a_t) alone implies, i.e. the teammates' part
    (their moves seen in o', their help in r).
  * CVAE (q(u | x), p(r, o' | o, a, u), CCRAC_CVAE_LATENT), per agent, trained
    online on its own -ELBO (CCRAC_CVAE_WEIGHT; free bits CCRAC_CVAE_FREE_BITS
    against posterior collapse); the negatives it generates are constants for
    the InfoNCE. They must look like real transitions, or the encoder only
    learns real vs generated: CCRAC_CVAE_ROUND_OBS rounds o'* (integer-valued
    observations), CCRAC_CVAE_SNAP_REWARD snaps r* to a reward value of the
    batch, CCRAC_CVAE_DROP_DUP drops negatives equal to the anchor's (r, o').
  * causal aggregator, CORRO's attention pooling over the prefix of the episode:
        c_t = sum_{s<t} w_s z_s / sum_{s<t} w_s,  w_s = exp(A tanh(g(z_s))),
    c_0 = 0, kept as two running sums while acting. It is trained by the TD loss
    through c (z is stop-gradient there, as CORRO trains the transition encoder by
    contrastive learning only by default). CCRAC_TD_TRAIN_ENCODER also lets the
    online TD loss update the transition encoder when CCRAC_TRAIN_ENCODER is on.
  * Q(tau, c, a), HC-RAC's twin (zero-delta hypernetwork head, so every context
    starts at the same IQL head), trained by double-Q TD. The agent ACTS with it,
    on its own c_t. The TD target reads the contexts of the target network's copy
    of the context network.
        L = L_TD + CCRAC_CORRO_WEIGHT * L_CORRO + CCRAC_CVAE_WEIGHT * L_CVAE.
  * optional optimism over contexts (``CCRAC_KAPPA``): the bootstrap mixes the
    own-context value with the best value over a FIFO bank of recent contexts,
        y = r + gamma [(1 - kappa) Q'(tau', c_{t+1}, a*) + kappa max_{c in bank, a} Q'(tau', c, a)].
  * optional acting optimism (``CCRAC_ACT_MAX``): every agent acts (in training
    and at test) on the per-action max over its own context and the bank,
        a_t = argmax_a max_{c in bank u {c_t}} Q(tau_t, c, a).
  * optional acting mix (``CCRAC_ACT_BETA`` = beta in (0, 1], instead of ACT_MAX):
        Q_act(a) = (1 - beta) Q(tau_t, c_t, a) + beta max_{c in bank} Q(tau_t, c, a).
    While the bank is empty the bank term falls back to the own-context Q.
  * optional private exploration ladder (``PRIVATE_EPS``): at every episode start
    each agent draws its own level k in {0..K-1} and explores with
    eps_i = k / (K - 1) * max(eps_schedule, cap_t) for the whole episode;
    teammates never see it. Level 0 plays greedily, as every agent does at test.
    cap_t = PRIVATE_EPS_MAX, or, with ``PRIVATE_EPS_ANNEAL`` = f > 0, decays
    linearly from PRIVATE_EPS_MAX to EPS_FINISH over the first f of the updates.
  * optional context dropout (``CCRAC_CTX_DROPOUT`` = p): in the TD loss each
    agent's context on a sampled trajectory is zeroed with probability p (online
    and target alike), so the base head Q(tau, 0) is trained as an IQL head and
    the context can only add to it. Acting and testing always use c_t.

Diagnostics (``ccrac_probe_*``): in-batch ridge R^2 of c_t for the agent's own
level (should stay low) and the teammates' mean level (should rise). The levels
are only logged, never used by a loss.

With ``CCRAC_USE_CONTEXT: False``, ``CCRAC_KAPPA: 0`` and ``PRIVATE_EPS: False``
the learner is IQL (the twin with a constant zero context). With
``CCRAC_TRAIN_ENCODER: False`` the transition encoder stays at its random
initialisation (no CORRO loss); the aggregator is still trained by TD.

The rollout, buffer and testing code follows ``rac_rnn.py`` / ``iql_rnn.py``.
The previous versions are ``ccrac_rnn_tcl.py`` (TCL context) and
``ccrac_rnn_gru.py`` (GRU encoder).
"""

import copy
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
from flax.linen.initializers import constant, orthogonal, zeros
from flax.training.train_state import TrainState
from omegaconf import OmegaConf

import wandb

import checkpointing
import param_sharing
import schedules
from flat_buffer import FlatTrajectoryBuffer
from jaxmarl import make
from jaxmarl.environments.overcooked import overcooked_layouts
from jaxmarl.environments.smax import map_name_to_scenario
from jaxmarl.wrappers.baselines import (
    CTRolloutManager,
    LogWrapper,
    MPELogWrapper,
    SMAXLogWrapper,
)


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #
class ScannedRNN(nn.Module):
    @partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        rnn_state = carry
        ins, resets = x
        hidden_size = ins.shape[-1]
        rnn_state = jnp.where(
            resets[:, np.newaxis],
            self.initialize_carry(hidden_size, *ins.shape[:-1]),
            rnn_state,
        )
        new_rnn_state, y = nn.GRUCell(hidden_size)(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(hidden_size, *batch_size):
        return nn.GRUCell(hidden_size, parent=None).initialize_carry(
            jax.random.PRNGKey(0), (*batch_size, hidden_size)
        )


class ContextQNetwork(nn.Module):
    """Q(tau, c, a): HC-RAC's twin with the zero-delta hypernetwork head.

    The recurrent core never sees the context. ``contexts`` has shape (..., M, C)
    broadcastable to (T, B, M, C); the output is (T, B, M, A). The context-
    dependent part W(c), b(c) starts at zero, so at initialisation every context
    shares one base head (IQL's).
    """

    action_dim: int
    hidden_dim: int
    hyper_hidden: int = 64
    init_scale: float = 1.0

    @nn.compact
    def __call__(self, hidden, obs, dones, contexts):
        embedding = nn.Dense(
            self.hidden_dim,
            kernel_init=orthogonal(self.init_scale),
            bias_init=constant(0.0),
        )(obs)
        embedding = nn.relu(embedding)
        hidden, h = ScannedRNN()(hidden, (embedding, dones))  # (T, B, H)

        H, A = self.hidden_dim, self.action_dim
        z = nn.relu(nn.Dense(self.hyper_hidden, name="hyper_in")(contexts))
        bound = 1.0 / np.sqrt(H)
        base_init = lambda key, shape, dtype=jnp.float32: jax.random.uniform(
            key, shape, dtype, -bound, bound
        )
        K = z.shape[-1]
        w_delta = self.param("w_delta", zeros, (K, H, A))
        w_base = self.param("w_base", base_init, (H, A))
        b_delta = self.param("b_delta", zeros, (K, A))
        b_base = self.param("b_base", zeros, (A,))

        hk = jnp.einsum("tbh,kha->tbka", h, w_delta)  # (T, B, K, A)
        q = jnp.matmul(z, hk)  # (T, B, M, A)
        q = q + (h @ w_base + b_base)[..., None, :] + z @ b_delta
        return hidden, q


class TransitionEncoder(nn.Module):
    """CORRO's transition encoder: x (..., F) -> unit vector z (..., d)."""

    hidden_dim: int
    embed_dim: int

    @nn.compact
    def __call__(self, x):
        h = nn.relu(nn.Dense(self.hidden_dim)(x))
        h = nn.relu(nn.Dense(self.hidden_dim)(h))
        z = nn.Dense(self.embed_dim)(h)
        return z / (jnp.linalg.norm(z, axis=-1, keepdims=True) + 1e-6)


class CVAEEncoder(nn.Module):
    """CORRO's CVAE recognition model q(u | s, a, r, s'): x -> (mu, logvar)."""

    hidden_dim: int
    latent_dim: int

    @nn.compact
    def __call__(self, x):
        h = nn.relu(nn.Dense(self.hidden_dim)(x))
        h = nn.relu(nn.Dense(self.hidden_dim)(h))
        mu = nn.Dense(self.latent_dim)(h)
        logvar = jnp.clip(nn.Dense(self.latent_dim)(h), -8.0, 4.0)
        return mu, logvar


class CVAEDecoder(nn.Module):
    """CORRO's CVAE generator p(r, s' | s, a, u): [s, onehot(a), u] -> [r, s']
    (Gaussian means; unit variance, so the NLL is a squared error)."""

    hidden_dim: int
    out_dim: int

    @nn.compact
    def __call__(self, sa_u):
        h = nn.relu(nn.Dense(self.hidden_dim)(sa_u))
        h = nn.relu(nn.Dense(self.hidden_dim)(h))
        return nn.Dense(self.out_dim)(h)


class AttentionScore(nn.Module):
    """CORRO's aggregator score: z (..., d) -> bounded logit (...,)."""

    hidden_dim: int
    scale: float = 5.0

    @nn.compact
    def __call__(self, z):
        h = nn.relu(nn.Dense(self.hidden_dim)(z))
        return self.scale * jnp.tanh(nn.Dense(1)(h)[..., 0])


# --------------------------------------------------------------------------- #
# Episode bookkeeping inside a stored rollout
# --------------------------------------------------------------------------- #
def episode_segments(ep_dones):
    """Segment id of every step, (T, B) -> (T, B) int32.

    ``ep_dones[t]`` is True when obs t is the first obs of a new episode.
    """
    return jnp.cumsum(ep_dones.astype(jnp.int32), axis=0)


def episode_positions(ep_dones):
    """Index of every step inside its own episode, (T, B) -> (T, B) int32."""
    t = jnp.arange(ep_dones.shape[0])[:, None]
    start = jax.lax.cummax(jnp.where(ep_dones, t, 0), axis=0)
    return t - start


def discounted_return_bounds(rewards, ep_dones, gamma):
    """(low, high) of the discounted return-to-go over the batch (both include 0)."""
    cont = 1.0 - ep_dones[1:].astype(jnp.float32)
    cont = jnp.concatenate([cont, jnp.zeros_like(cont[:1])], axis=0)

    def step(running, inp):
        r, c = inp
        running = r + gamma * c[None] * running
        return running, running

    _, to_go = jax.lax.scan(
        step,
        jnp.zeros_like(rewards[:, 0]),
        (jnp.swapaxes(rewards, 0, 1), cont),
        reverse=True,
    )
    return jnp.minimum(0.0, to_go.min()), jnp.maximum(0.0, to_go.max())


def gather_steps(a, t):
    """a (N, T, B, ...) at the steps t (B, S) of every trajectory -> (N, B, S, ...)."""
    a = jnp.swapaxes(a, 1, 2)  # (N, B, T, ...)
    extra = a.ndim - 3
    idx = t.reshape((1,) + t.shape + (1,) * extra)
    idx = jnp.broadcast_to(idx, (a.shape[0],) + t.shape + a.shape[3:])
    return jnp.take_along_axis(a, idx, axis=2)


def ridge_r2(X, y, fit, test, lam=1.0):
    """Held-out R^2 of a ridge regression y ~ [X, 1] fitted on the rows ``fit``
    and scored on the rows ``test``: X (M, d), y (M,), fit / test (M,) masks.
    May be negative; 0 when y has no variance on the test rows."""
    Xa = jnp.concatenate([X, jnp.ones_like(X[:, :1])], axis=-1)
    Xw = Xa * fit.astype(X.dtype)[:, None]
    beta = jnp.linalg.solve(Xa.T @ Xw + lam * jnp.eye(Xa.shape[1]), Xw.T @ y)
    w = test.astype(X.dtype)
    n = jnp.maximum(w.sum(), 1.0)
    resid = y - Xa @ beta
    ybar = (w * y).sum() / n
    ss_res = (w * resid**2).sum()
    ss_tot = (w * (y - ybar) ** 2).sum()
    return jnp.where(ss_tot > 1e-8, 1.0 - ss_res / jnp.maximum(ss_tot, 1e-8), 0.0)


# --------------------------------------------------------------------------- #
# Causal context (CORRO)
# --------------------------------------------------------------------------- #
class CORROContext:
    """Per-agent CORRO context network (transition encoder + attention
    aggregator), its contrastive loss and the context bank.

    The context parameters live in the Q train state (``params["ctx"]``, one
    optimiser, stacked over agents with ``CCRAC_PER_AGENT``); the bank lives in
    a dict (``init_state``) carried through the training scan. Stored-batch
    arrays use the replay layout (N agents, T steps, B trajectories).
    """

    def __init__(self, config, obs_dim, n_actions, n_agents):
        self.obs_dim = obs_dim  # raw observation, without the agent id
        self.n_actions = n_actions
        self.n_agents = n_agents
        self.hidden_dim = int(config.get("CCRAC_HIDDEN_DIM", 64))
        self.embed_dim = int(config.get("CCRAC_EMBED_DIM", 16))
        self.temperature = float(config.get("CCRAC_TEMPERATURE", 0.1))
        self.weight = float(config.get("CCRAC_CORRO_WEIGHT", 1.0))
        self.n_neg = int(config.get("CCRAC_CORRO_NEGATIVES", 16))
        self.n_anchor = int(config.get("CCRAC_CORRO_ANCHORS", 16))
        self.pool = int(config.get("CCRAC_CORRO_REWARD_POOL", 512))
        self.n_values = int(config.get("CCRAC_CORRO_REWARD_VALUES", 64))
        self.attn_scale = float(config.get("CCRAC_ATTN_SCALE", 5.0))
        self.bank_size = int(config.get("CCRAC_BANK_SIZE", 64))
        self.bank_push = int(config.get("CCRAC_BANK_PUSH", 2))
        self.min_prefix = int(config.get("CCRAC_BANK_MIN_PREFIX", 10))
        self.per_agent = bool(config.get("CCRAC_PER_AGENT", True))
        self.td_train_encoder = bool(
            config.get("CCRAC_TD_TRAIN_ENCODER", False) and config.get("CCRAC_TRAIN_ENCODER", True)
        )
        # negatives: "cvae" (CORRO's generative modelling of (r, s') given (s, a))
        # or "reward" (reward randomisation: another reward value of the batch)
        self.neg_mode = str(config.get("CCRAC_CORRO_NEG", "cvae")).lower()
        if self.neg_mode not in ("cvae", "reward"):
            raise ValueError(f"CCRAC_CORRO_NEG must be cvae or reward, got {self.neg_mode!r}.")
        self.cvae_latent = int(config.get("CCRAC_CVAE_LATENT", 8))
        self.cvae_hidden = int(config.get("CCRAC_CVAE_HIDDEN", 128))
        self.cvae_beta = float(config.get("CCRAC_CVAE_BETA", 1.0))
        self.cvae_weight = float(config.get("CCRAC_CVAE_WEIGHT", 1.0))
        # free bits (nats per latent dimension, batch mean): no KL pressure below
        # it, so u is not collapsed into the prior and the samples differ
        self.cvae_free_bits = float(config.get("CCRAC_CVAE_FREE_BITS", 0.0))
        # realistic negatives: integer-valued observations (grid positions,
        # levels) are rounded, rewards snapped to a reward value seen in the batch;
        # otherwise the encoder only learns to tell real from generated (r, o')
        self.cvae_round_obs = bool(config.get("CCRAC_CVAE_ROUND_OBS", False))
        self.cvae_snap_reward = bool(config.get("CCRAC_CVAE_SNAP_REWARD", False))
        # drop generated negatives equal to the anchor's own (r, o') (false negatives)
        self.cvae_drop_dup = bool(config.get("CCRAC_CVAE_DROP_DUP", False))
        # x = [s, onehot(a), r, s']
        self.sa_dim = obs_dim + n_actions
        self.feature_dim = 2 * obs_dim + n_actions + 1
        self.encoder = TransitionEncoder(hidden_dim=self.hidden_dim, embed_dim=self.embed_dim)
        self.scorer = AttentionScore(hidden_dim=self.hidden_dim, scale=self.attn_scale)
        self.cvae_q = CVAEEncoder(hidden_dim=self.cvae_hidden, latent_dim=self.cvae_latent)
        self.cvae_p = CVAEDecoder(hidden_dim=self.cvae_hidden, out_dim=obs_dim + 1)

    # ---------------------------------------------------------------- state
    def init_params(self, rng):
        x = jnp.zeros((1, self.feature_dim))
        z = jnp.zeros((1, self.embed_dim))
        sa_u = jnp.zeros((1, self.sa_dim + self.cvae_latent))

        def one(r):
            r_e, r_a, r_q, r_p = jax.random.split(r, 4)
            p = {"enc": self.encoder.init(r_e, x), "agg": self.scorer.init(r_a, z)}
            if self.neg_mode == "cvae":
                p["vae_q"] = self.cvae_q.init(r_q, x)
                p["vae_p"] = self.cvae_p.init(r_p, sa_u)
            return p

        if self.per_agent:
            return jax.vmap(one)(jax.random.split(rng, self.n_agents))
        return one(rng)

    def init_state(self):
        return {
            "bank": jnp.zeros((self.n_agents, self.bank_size, self.embed_dim)),
            "bank_count": jnp.zeros((), dtype=jnp.int32),
        }

    def bank_valid(self, state):
        filled = jnp.minimum(state["bank_count"], self.bank_size)
        valid = jnp.arange(self.bank_size) < filled
        return jnp.broadcast_to(valid, (self.n_agents, self.bank_size))

    # ------------------------------------------------------------- networks
    def _per_agent(self, fn, params, x):
        return jax.vmap(fn, in_axes=(0 if self.per_agent else None, 0))(params, x)

    def embed(self, params, x):
        """Transition embeddings: x (N, ..., F) -> z (N, ..., d)."""
        return self._per_agent(lambda p, a: self.encoder.apply(p["enc"], a), params, x)

    def weights(self, params, z):
        """Aggregator weights w = exp(logit): z (N, ..., d) -> (N, ...)."""
        return jnp.exp(self._per_agent(lambda p, a: self.scorer.apply(p["agg"], a), params, z))

    @staticmethod
    def pool_context(num, den):
        """Weighted mean from the running sums (0 for an empty prefix)."""
        return num / jnp.maximum(den, 1e-8)[..., None]

    def transition(self, obs, actions, rewards, next_obs):
        """x = [o, onehot(a), r, o'] for arrays of any matching leading shape."""
        return jnp.concatenate(
            [obs, jax.nn.one_hot(actions, self.n_actions), rewards[..., None], next_obs],
            axis=-1,
        )

    def batch_transitions(self, obs, actions, rewards, ep_dones):
        """Transitions of a stored batch, obs (N, T, B, D) -> x (N, T, B, F) and
        valid (T, B): o'_t = o_{t+1} when t + 1 is in the same episode. The last
        transition of an episode (and of the window) has no stored o', so it is
        never an anchor/positive and never enters a context (a context only
        reads the steps s < t of its own episode, which all have their o')."""
        nxt = jnp.concatenate([obs[:, 1:], obs[:, -1:]], axis=1)
        valid = jnp.concatenate(
            [~ep_dones[1:], jnp.zeros_like(ep_dones[:1])], axis=0
        )  # (T, B)
        nxt = jnp.where(valid[None, ..., None], nxt, obs)
        return self.transition(obs, actions, rewards, nxt), valid

    def prefix_contexts(self, params, x, ep_dones):
        """Context c_t (N, T, B, d) of every step of a stored batch: the weighted
        mean of the embeddings of the transitions s < t of t's own episode, the
        same recursion the agent runs while acting. By default the transition
        embeddings are detached from TD."""
        z = self.embed(params, x)
        if not self.td_train_encoder:
            z = jax.lax.stop_gradient(z)
        w = self.weights(params, z)  # (N, T, B)
        num = w[..., None] * z

        def step(carry, inp):
            n_sum, d_sum = carry
            n_t, d_t, start_t = inp  # (N, B, d), (N, B), (B,)
            n_sum = jnp.where(start_t[None, :, None], 0.0, n_sum)
            d_sum = jnp.where(start_t[None, :], 0.0, d_sum)
            return (n_sum + n_t, d_sum + d_t), (n_sum, d_sum)

        N, _, B, d = z.shape
        init = (jnp.zeros((N, B, d), z.dtype), jnp.zeros((N, B), z.dtype))
        _, (n_sum, d_sum) = jax.lax.scan(
            step, init, (jnp.swapaxes(num, 0, 1), jnp.swapaxes(w, 0, 1), ep_dones)
        )
        return self.pool_context(jnp.swapaxes(n_sum, 0, 1), jnp.swapaxes(d_sum, 0, 1))

    # ------------------------------------------------------ CORRO objective
    def reward_values(self, rng, rewards):
        """Up to CCRAC_CORRO_REWARD_VALUES random distinct reward values per agent,
        taken from CCRAC_CORRO_REWARD_POOL random steps of the batch:
        rewards (N, T, B) -> values (N, U), ok (N, U)."""
        N = rewards.shape[0]
        flat = rewards.reshape(N, -1)
        P = min(self.pool, flat.shape[1])
        rng_p, rng_g = jax.random.split(rng)
        idx = jax.random.choice(rng_p, flat.shape[1], (P,), replace=False)
        pool = flat[:, idx]  # (N, P)
        eq = jnp.abs(pool[:, :, None] - pool[:, None, :]) < 1e-6
        earlier = jnp.tril(jnp.ones((P, P), dtype=bool), k=-1)  # [i, j]: j < i
        first = ~(eq & earlier[None]).any(-1)  # first occurrence of its value
        U = min(self.n_values, P)
        g = jax.random.gumbel(rng_g, pool.shape)
        score, pos = jax.lax.top_k(jnp.where(first, g, -jnp.inf), U)
        return jnp.take_along_axis(pool, pos, axis=1), jnp.isfinite(score)

    def cvae_loss(self, params, rng, x, valid):
        """CORRO's CVAE over the agent's transitions of the batch (all teammate
        configurations mixed): -ELBO of p(r, s' | s, a) per valid step."""
        sa, target = x[..., : self.sa_dim], x[..., self.sa_dim :]
        mu, logvar = self._per_agent(lambda p, a: self.cvae_q.apply(p["vae_q"], a), params, x)
        u = mu + jnp.exp(0.5 * logvar) * jax.random.normal(rng, mu.shape)
        pred = self._per_agent(
            lambda p, a: self.cvae_p.apply(p["vae_p"], a), params,
            jnp.concatenate([sa, u], axis=-1),
        )
        recon = ((pred - target) ** 2).sum(-1)  # (N, T, B)
        kl_d = -0.5 * (1.0 + logvar - mu**2 - jnp.exp(logvar))  # (N, T, B, L)
        kl = kl_d.sum(-1)
        w = jnp.broadcast_to(valid[None], recon.shape).astype(recon.dtype)
        n = jnp.maximum(w.sum(), 1.0)
        recon_m, kl_m = (recon * w).sum() / n, (kl * w).sum() / n
        # free bits: per agent and latent dimension, KL below the floor is free
        n_a = jnp.maximum(w.sum((1, 2)), 1.0)[:, None]  # (N, 1)
        kl_dim = (kl_d * w[..., None]).sum((1, 2)) / n_a  # (N, L)
        kl_obj = jnp.maximum(kl_dim, self.cvae_free_bits).sum(-1).mean()
        r_err = (((pred[..., 0] - target[..., 0]) ** 2) * w).sum() / n
        return recon_m + self.cvae_beta * kl_obj, {
            "ccrac_cvae_recon": recon_m,
            "ccrac_cvae_kl": kl_m,
            "ccrac_cvae_r_mse": r_err,
            "ccrac_cvae_active_dims": (kl_dim > 0.1).sum(-1).mean(),
        }

    def cvae_sample(self, params, rng, sa, K, values=None, ok=None):
        """K generated (r*, s'*) per (s, a): sa (N, ..., D) -> (N, ..., K, 1 + obs).
        With CCRAC_CVAE_ROUND_OBS o'* is rounded; with CCRAC_CVAE_SNAP_REWARD r* is
        replaced by the nearest of the reward values (N, U) (ok (N, U) marks the
        real ones)."""
        u = jax.random.normal(rng, sa.shape[:-1] + (K, self.cvae_latent))
        sa_k = jnp.broadcast_to(sa[..., None, :], sa.shape[:-1] + (K, sa.shape[-1]))
        gen = self._per_agent(
            lambda p, a: self.cvae_p.apply(p["vae_p"], a), params,
            jnp.concatenate([sa_k, u], axis=-1),
        )
        r, nxt = gen[..., :1], gen[..., 1:]
        if self.cvae_round_obs:
            nxt = jnp.round(nxt)
        if self.cvae_snap_reward and values is not None:
            lead = (slice(None),) + (None,) * (r.ndim - 2)
            v, m = values[lead], ok[lead]  # (N, 1.., U)
            dist = jnp.where(m, jnp.abs(r - v), jnp.inf)
            r = jnp.take_along_axis(
                jnp.broadcast_to(v, dist.shape), jnp.argmin(dist, -1)[..., None], -1
            )
        return jnp.concatenate([r, nxt], axis=-1)

    def corro_loss(self, params, rng, x, valid, rewards, ep_dones):
        """CORRO's InfoNCE per agent over CCRAC_CORRO_ANCHORS anchor transitions
        per trajectory. Positive: another transition of the same episode (same
        teammates). Negatives: the anchor's (s, a) with (r*, s'*) generated by
        the CVAE (or, with CCRAC_CORRO_NEG=reward, the anchor's s' and another
        reward value of the batch). Only the transition encoder gets gradients;
        the generated negatives are constants."""
        N, T, B, F = x.shape
        S, K = self.n_anchor, self.n_neg
        rng_a, rng_p, rng_v, rng_n = jax.random.split(rng, 4)

        seg = episode_segments(ep_dones).T  # (B, T)
        ok_t = valid.T  # (B, T)
        g = jax.random.gumbel(rng_a, (B, S, T))
        t = jnp.argmax(jnp.where(ok_t[:, None, :], g, -jnp.inf), axis=-1)  # (B, S)
        has_anchor = jnp.take_along_axis(ok_t, t, axis=1)
        seg_t = jnp.take_along_axis(seg, t, axis=1)  # (B, S)
        same = (
            (seg[:, None, :] == seg_t[..., None])
            & (jnp.arange(T)[None, None, :] != t[..., None])
            & ok_t[:, None, :]
        )  # (B, S, T)
        has_pos = same.any(-1) & has_anchor
        g = jax.random.gumbel(rng_p, same.shape)
        tp = jnp.argmax(jnp.where(same, g, -jnp.inf), axis=-1)  # (B, S)

        xa = gather_steps(x, t)  # (N, B, S, F)
        xp = gather_steps(x, tp)
        sa = xa[..., : self.sa_dim]
        sa_k = jnp.broadcast_to(sa[..., None, :], (N, B, S, K, self.sa_dim))

        neg_ok = None  # (N, B, S, K): negatives that enter the softmax
        if self.neg_mode == "cvae":
            values, ok = (
                self.reward_values(rng_v, rewards) if self.cvae_snap_reward else (None, None)
            )
            gen = jax.lax.stop_gradient(self.cvae_sample(params, rng_n, sa, K, values, ok))
            xn = jnp.concatenate([sa_k, gen], axis=-1)  # (N, B, S, K, F)
            dup = (jnp.abs(gen - xa[..., None, self.sa_dim :]) < 1e-4).all(-1)
            if self.cvae_drop_dup:
                neg_ok = ~dup
            has_neg = jnp.ones((N, B, S), dtype=bool) if neg_ok is None else neg_ok.any(-1)
            extra = {
                "ccrac_corro_neg_r_std": gen[..., 0].std(-1).mean(),
                "ccrac_corro_neg_obs_std": gen[..., 1:].std(-2).mean(),
                "ccrac_corro_neg_dup": dup.mean(),
            }
        else:
            r_a = xa[..., self.sa_dim]
            values, ok = self.reward_values(rng_v, rewards)  # (N, U)
            allowed = ok[:, None, None, :] & (
                jnp.abs(values[:, None, None, :] - r_a[..., None]) > 1e-6
            )  # (N, B, S, U)
            has_neg = allowed.any(-1)
            pick = jax.random.categorical(
                rng_n, jnp.where(allowed, 0.0, -jnp.inf), axis=-1,
                shape=(K,) + allowed.shape[:-1],
            )
            pick = jnp.moveaxis(pick, 0, -1)  # (N, B, S, K)
            r_neg = jnp.take_along_axis(
                jnp.broadcast_to(values[:, None, None, :], allowed.shape), pick, -1
            )
            nxt = jnp.broadcast_to(xa[..., None, self.sa_dim + 1 :], (N, B, S, K, F - self.sa_dim - 1))
            xn = jnp.concatenate([sa_k, r_neg[..., None], nxt], axis=-1)
            extra = {"ccrac_corro_values": ok.sum(-1).mean()}

        za, zp, zn = self.embed(params, xa), self.embed(params, xp), self.embed(params, xn)
        pos = (za * zp).sum(-1) / self.temperature  # (N, B, S)
        neg = (za[..., None, :] * zn).sum(-1) / self.temperature  # (N, B, S, K)
        if neg_ok is not None:
            neg = jnp.where(neg_ok, neg, -jnp.inf)
        nll = jax.nn.logsumexp(jnp.concatenate([pos[..., None], neg], -1), -1) - pos
        row = has_pos[None] & has_neg
        n_ok = jnp.maximum(row.sum(), 1)
        loss = (nll * row).sum() / n_ok
        return loss, {
            "ccrac_corro_loss": loss,
            "ccrac_corro_acc": ((pos > neg.max(-1)) * row).sum() / n_ok,
            "ccrac_corro_rows": row.mean(),
            **extra,
        }

    # ------------------------------------------------------------- the bank
    def push_bank(self, rng, state, contexts, mask):
        """One context per trajectory (a random step with a long enough prefix)
        to the FIFO bank. contexts (N, T, B, d), mask (N, T, B, 1)."""
        rng_t, rng_p = jax.random.split(rng)
        full = mask[0].all(-1)  # (T, B)
        cand = full.at[-1].set(full[-1] | ~full.any(0))
        g = jax.random.gumbel(rng_t, cand.shape)
        t_pick = jnp.argmax(jnp.where(cand, g, -jnp.inf), axis=0)  # (B,)
        B = contexts.shape[2]
        new = contexts[:, t_pick, jnp.arange(B)]  # (N, B, d)

        M = self.bank_size
        Bw = min(B, M)
        new = new[:, jax.random.permutation(rng_p, B)[:Bw]]
        full_bank = state["bank_count"] >= M
        n_write = jnp.where(full_bank, min(self.bank_push, Bw), Bw) if self.bank_push > 0 else Bw
        idx = (state["bank_count"] + jnp.arange(Bw)) % M
        write = (jnp.arange(Bw) < n_write)[None, :, None]
        values = jnp.where(write, new, state["bank"][:, idx])
        bank = state["bank"].at[:, idx].set(values)
        return {**state, "bank": bank, "bank_count": state["bank_count"] + n_write}


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
@chex.dataclass(frozen=True)
class Timestep:
    obs: dict
    actions: dict
    rewards: dict
    dones: dict
    avail_actions: dict
    level: dict  # private exploration level of every agent (its own, local)


class CustomTrainState(TrainState):
    target_network_params: Any
    timesteps: int = 0
    n_updates: int = 0
    grad_steps: int = 0


def make_optimizer(config, lr):
    name = str(config.get("OPTIMIZER", "radam")).lower()
    if name == "radam":
        opt = optax.radam(learning_rate=lr)
    elif name == "adam":
        opt = optax.adam(learning_rate=lr)
    elif name == "rmsprop":
        opt = optax.rmsprop(learning_rate=lr, decay=0.99, eps=1e-5)
    else:
        raise ValueError(f"OPTIMIZER must be radam, adam or rmsprop, got {name!r}.")
    return optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), opt)


def make_train(config, env):

    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    use_context = bool(config.get("CCRAC_USE_CONTEXT", True))
    train_encoder = bool(config.get("CCRAC_TRAIN_ENCODER", True))
    kappa = float(config.get("CCRAC_KAPPA", 0.0))
    if not 0.0 <= kappa <= 1.0:
        raise ValueError(f"CCRAC_KAPPA must be in [0, 1], got {kappa}.")
    if kappa > 0 and not use_context:
        raise ValueError("CCRAC_KAPPA > 0 needs CCRAC_USE_CONTEXT=True.")
    act_max = bool(config.get("CCRAC_ACT_MAX", False))
    if act_max and not use_context:
        raise ValueError("CCRAC_ACT_MAX needs CCRAC_USE_CONTEXT=True.")
    act_beta = float(config.get("CCRAC_ACT_BETA", 0.0))
    if not 0.0 <= act_beta <= 1.0:
        raise ValueError(f"CCRAC_ACT_BETA must be in [0, 1], got {act_beta}.")
    if act_beta > 0 and act_max:
        raise ValueError("Use either CCRAC_ACT_MAX or CCRAC_ACT_BETA, not both.")
    if act_beta > 0 and not use_context:
        raise ValueError("CCRAC_ACT_BETA needs CCRAC_USE_CONTEXT=True.")
    act_bank = act_max or act_beta > 0
    use_bank = kappa > 0 or act_bank
    twin_clamp = bool(config.get("TWIN_TARGET_CLAMP", True))
    private_eps = bool(config.get("PRIVATE_EPS", True))
    eps_levels = int(config.get("PRIVATE_EPS_LEVELS", 8))
    eps_max = float(config.get("PRIVATE_EPS_MAX", 0.3))
    if private_eps and eps_levels < 2:
        raise ValueError("PRIVATE_EPS_LEVELS must be >= 2.")
    # fraction of the updates over which the ladder's cap decays from
    # PRIVATE_EPS_MAX to EPS_FINISH (0 = the cap never decays)
    eps_anneal = float(config.get("PRIVATE_EPS_ANNEAL", 0.0))
    if not 0.0 <= eps_anneal <= 1.0:
        raise ValueError(f"PRIVATE_EPS_ANNEAL must be in [0, 1], got {eps_anneal}.")
    # probability of zeroing an agent's context on a sampled trajectory in the
    # TD loss, so that the base head Q(tau, 0) stays a full IQL head
    ctx_dropout = float(config.get("CCRAC_CTX_DROPOUT", 0.0))
    if not 0.0 <= ctx_dropout < 1.0:
        raise ValueError(f"CCRAC_CTX_DROPOUT must be in [0, 1), got {ctx_dropout}.")

    def ladder_cap(n_updates):
        if eps_anneal == 0.0:
            return jnp.asarray(eps_max)
        frac = jnp.minimum(1.0, n_updates / (eps_anneal * config["NUM_UPDATES"]))
        return eps_max + frac * (config["EPS_FINISH"] - eps_max)

    eps_scheduler = optax.linear_schedule(
        init_value=config["EPS_START"],
        end_value=config["EPS_FINISH"],
        transition_steps=schedules.eps_decay_updates(config),
    )

    def get_greedy_actions(q_vals, valid_actions):
        return jnp.argmax(q_vals - (1 - valid_actions) * 1e10, axis=-1)

    def eps_greedy(rng, q_vals, eps, valid_actions):
        """q_vals (E, A), eps (E,), valid_actions (E, A)."""
        rng_a, rng_e = jax.random.split(rng)
        greedy = get_greedy_actions(q_vals, valid_actions)

        def random_action(rng, val):
            return jax.random.choice(
                rng, jnp.arange(val.shape[-1]), p=val * 1.0 / jnp.sum(val, axis=-1)
            )

        rand = jax.vmap(random_action)(
            jax.random.split(rng_a, valid_actions.shape[0]), valid_actions
        )
        return jnp.where(jax.random.uniform(rng_e, greedy.shape) < eps, rand, greedy)

    def batchify(x: dict):
        return jnp.stack([x[agent] for agent in env.agents], axis=0)

    def unbatchify(x: jnp.ndarray):
        return {agent: x[i] for i, agent in enumerate(env.agents)}

    obs_last_action = bool(config.get("OBS_LAST_ACTION", True))

    def with_last_action(obs, last_onehot, resets):
        if not obs_last_action:
            return obs
        return jnp.concatenate(
            [obs, last_onehot * (1.0 - resets[..., None].astype(obs.dtype))], axis=-1
        )

    def train(rng, runner_state=None, num_updates=None):

        original_seed = rng[0]
        rng, _rng = jax.random.split(rng)
        wrapped_env = CTRolloutManager(env, batch_size=config["NUM_ENVS"])
        test_env = CTRolloutManager(env, batch_size=config["TEST_NUM_ENVS"])
        n_agents = len(env.agents)
        n_actions = wrapped_env.max_action_space
        core_dim = wrapped_env.max_obs_length  # obs without the agent-id one-hot

        ctx = CORROContext(config, obs_dim=core_dim, n_actions=n_actions, n_agents=n_agents)
        C = ctx.embed_dim
        qnet = ContextQNetwork(
            action_dim=n_actions,
            hidden_dim=config["HIDDEN_SIZE"],
            hyper_hidden=int(config.get("TWIN_HYPER_HIDDEN", 64)),
        )

        def create_agent(rng):
            rng, rng_c = jax.random.split(rng)
            init_obs = jnp.zeros(
                (1, 1, wrapped_env.obs_size + (n_actions if obs_last_action else 0))
            )
            init_dones = jnp.zeros((1, 1))
            init_hs = ScannedRNN.initialize_carry(config["HIDDEN_SIZE"], 1)
            params = {
                "q": param_sharing.init_agents(  # shared, or one Q per agent
                    lambda k: qnet.init(k, init_hs, init_obs, init_dones, jnp.zeros((1, 1, 1, C))),
                    rng, len(env.agents), config,
                ),
                "ctx": ctx.init_params(rng_c),  # trained with the Q network
            }
            lr_scheduler = optax.linear_schedule(
                init_value=config["LR"],
                end_value=1e-10,
                transition_steps=(config["NUM_EPOCHS"]) * config["NUM_UPDATES"],
            )
            lr = lr_scheduler if config.get("LR_LINEAR_DECAY", False) else config["LR"]
            return CustomTrainState.create(
                apply_fn=qnet.apply,
                params=params,
                target_network_params=params,
                tx=make_optimizer(config, lr),
            )

        rng, _rng = jax.random.split(rng)
        train_state = create_agent(_rng)
        ctx_state = ctx.init_state()

        # INIT BUFFER
        def _env_sample_step(env_state, unused):
            rng, key_a, key_s = jax.random.split(jax.random.PRNGKey(0), 3)
            key_a = jax.random.split(key_a, env.num_agents)
            actions = {
                agent: wrapped_env.batch_sample(key_a[i], agent)
                for i, agent in enumerate(env.agents)
            }
            avail_actions = wrapped_env.get_valid_actions(env_state.env_state)
            obs, env_state, rewards, dones, infos = wrapped_env.batch_step(
                key_s, env_state, actions
            )
            E0 = config["NUM_ENVS"]
            timestep = Timestep(
                obs=obs, actions=actions, rewards=rewards, dones=dones,
                avail_actions=avail_actions,
                level={agent: jnp.zeros((E0,), jnp.int32) for agent in env.agents},
            )
            return env_state, timestep

        _, _env_state = wrapped_env.batch_reset(rng)
        _, sample_traj = jax.lax.scan(_env_sample_step, _env_state, None, config["NUM_STEPS"])
        sample_traj_unbatched = jax.tree.map(lambda x: x[:, 0], sample_traj)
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

        apply_q = param_sharing.agents_vmap(qnet.apply, config, 0, 0, 0, 0)  # shared or per-agent Q

        # ---- acting-time context memory per agent/env: the running sums of the
        # weighted embeddings and of the weights since the episode start
        def init_ctx_carry(E):
            return (
                (jnp.zeros((n_agents, E, C)), jnp.zeros((n_agents, E))),
                jnp.zeros((n_agents, E, core_dim)),  # previous obs
                jnp.zeros((n_agents, E)),  # previous reward
                jnp.zeros((E,), dtype=bool),  # a previous step exists
            )

        def ctx_carry_step(cc, last_act_oh, ep_start, cur_core, ctx_params):
            """Add the transition that ended at the current obs (if it lies inside
            the current episode) to the running sums, reset them at an episode
            start, and return (sums, context c (N, E, C))."""
            mem, prev_core, prev_rew, has_prev = cc
            E = ep_start.shape[0]
            if not use_context:
                return mem, jnp.zeros((n_agents, E, C))
            xt = ctx.transition(
                prev_core, jnp.argmax(last_act_oh, -1), prev_rew, cur_core
            )  # (N, E, F): the transition that ended at the current obs
            z = ctx.embed(ctx_params, xt)  # (N, E, C)
            w = ctx.weights(ctx_params, z)  # (N, E)
            push = (has_prev & ~ep_start)[None]  # (1, E)
            clear = ep_start[None, :]
            n_sum, d_sum = mem
            n_sum = jnp.where(push[..., None], n_sum + w[..., None] * z, n_sum)
            d_sum = jnp.where(push, d_sum + w, d_sum)
            n_sum = jnp.where(clear[..., None], 0.0, n_sum)
            d_sum = jnp.where(clear, 0.0, d_sum)
            return (n_sum, d_sum), ctx.pool_context(n_sum, d_sum)

        def acting_q(params, hs, _obs, _dones, c, cstate):
            """(new hs, Q (N, E, A), opt gap (N, E)) for the agent's own causal
            context c (N, E, C); with CCRAC_ACT_MAX the per-action max over c and
            the agent's context bank, with CCRAC_ACT_BETA the beta-mix of the own
            Q and the bank max. The gap is max_a Q_acting - max_a Q_own."""
            own = c[:, None, :, None, :]  # (N, 1, E, 1, C)
            if not act_bank:
                new_hs, q = apply_q(params["q"], hs, _obs, _dones, own)
                q = q[:, 0, :, 0, :]
                return new_hs, q, jnp.zeros(q.shape[:2])
            E = c.shape[1]
            bank = jnp.broadcast_to(
                cstate["bank"][:, None, None], (n_agents, 1, E, ctx.bank_size, C)
            )
            cands = jnp.concatenate([own, bank], axis=3)  # (N, 1, E, 1 + M, C)
            new_hs, q = apply_q(params["q"], hs, _obs, _dones, cands)
            q = q[:, 0]  # (N, E, 1 + M, A)
            ok = jnp.concatenate(
                [jnp.ones((n_agents, 1), dtype=bool), ctx.bank_valid(cstate)], axis=1
            )[:, None, :, None]
            q_own = q[:, :, 0]  # (N, E, A)
            if act_max:
                q_act = jnp.where(ok, q, -1e10).max(axis=2)
            else:
                bank_ok = ok[:, :, 1:]
                q_bank = jnp.where(bank_ok, q[:, :, 1:], -1e10).max(axis=2)
                q_bank = jnp.where(bank_ok.any(axis=2), q_bank, q_own)
                q_act = (1.0 - act_beta) * q_own + act_beta * q_bank
            return new_hs, q_act, q_act.max(-1) - q_own.max(-1)

        # TRAINING LOOP
        def _update_step(runner_state, unused):

            train_state, ctx_state, buffer_state, test_state, rng = runner_state
            E = config["NUM_ENVS"]

            def _step_env(carry, _):
                hs, last_obs, last_dones, last_act, env_state, cc, eps_level, rng = carry
                rng, rng_a, rng_s, rng_l = jax.random.split(rng, 4)
                ep_start = last_dones["__all__"]  # (E,)
                core = batchify(last_obs)[..., :core_dim]
                mem, c = ctx_carry_step(cc, last_act, ep_start, core, train_state.params["ctx"])

                # private exploration level, redrawn at every episode start
                eps_level = jnp.where(
                    ep_start[None],
                    jax.random.randint(rng_l, eps_level.shape, 0, eps_levels),
                    eps_level,
                )
                _obs = with_last_action(batchify(last_obs), last_act, batchify(last_dones))[
                    :, np.newaxis
                ]
                _dones = batchify(last_dones)[:, np.newaxis]
                avail_actions = wrapped_env.get_valid_actions(env_state.env_state)
                new_hs, q_vals, act_gap = acting_q(
                    train_state.params, hs, _obs, _dones, c, ctx_state
                )
                eps_s = eps_scheduler(train_state.n_updates)
                if private_eps:
                    cap = jnp.maximum(eps_s, ladder_cap(train_state.n_updates))
                    eps = eps_level / (eps_levels - 1) * cap
                else:
                    eps = jnp.full((n_agents, E), eps_s)
                actions = jax.vmap(eps_greedy)(
                    jax.random.split(rng_a, n_agents), q_vals, eps, batchify(avail_actions)
                )
                new_last_act = jax.nn.one_hot(actions, n_actions)
                actions = unbatchify(actions)
                new_obs, new_env_state, rewards, dones, infos = wrapped_env.batch_step(
                    rng_s, env_state, actions
                )
                rewards, infos = schedules.add_shaped_reward(
                    rewards, infos, train_state.timesteps, config
                )
                rewards = jax.tree.map(lambda x: config.get("REW_SCALE", 1) * x, rewards)
                timestep = Timestep(
                    obs=last_obs,
                    actions=actions,
                    rewards=rewards,
                    dones=last_dones,
                    avail_actions=avail_actions,
                    level=unbatchify(eps_level.astype(jnp.int32)),
                )
                cc = (mem, core, batchify(rewards), jnp.ones((E,), dtype=bool))
                infos = {**infos, "ccrac_eps": jnp.broadcast_to(eps.mean(), ())}
                if act_bank:
                    infos["ccrac_act_gap"] = jnp.broadcast_to(act_gap.mean(), ())
                return (
                    new_hs, new_obs, dones, new_last_act, new_env_state, cc, eps_level, rng,
                ), (timestep, infos)

            rng, _rng = jax.random.split(rng)
            init_obs, env_state = wrapped_env.batch_reset(_rng)
            init_dones = {
                agent: jnp.zeros((E), dtype=bool) for agent in env.agents + ["__all__"]
            }
            init_hs = ScannedRNN.initialize_carry(config["HIDDEN_SIZE"], n_agents, E)
            init_last_act = jnp.zeros((n_agents, E, n_actions))
            rng, _rng, rng_l = jax.random.split(rng, 3)
            init_level = jax.random.randint(rng_l, (n_agents, E), 0, eps_levels)
            _, (timesteps, infos) = jax.lax.scan(
                _step_env,
                (init_hs, init_obs, init_dones, init_last_act, env_state,
                 init_ctx_carry(E), init_level, _rng),
                None,
                config["NUM_STEPS"],
            )
            train_state = train_state.replace(
                timesteps=train_state.timesteps + config["NUM_STEPS"] * E
            )

            buffer_traj_batch = jax.tree.map(
                lambda x: jnp.swapaxes(x, 0, 1)[:, np.newaxis], timesteps
            )
            buffer_state = buffer.add(buffer_state, buffer_traj_batch)

            # NETWORKS UPDATE
            def _learn_phase(carry, _):
                train_state, ctx_state, rng = carry
                rng, rng_s, rng_c, rng_b, rng_d = jax.random.split(rng, 5)
                minibatch = buffer.sample(buffer_state, rng_s).experience
                minibatch = jax.tree.map(lambda x: jnp.swapaxes(x[:, 0], 0, 1), minibatch)
                B = config["BUFFER_BATCH_SIZE"]
                init_hs = ScannedRNN.initialize_carry(config["HIDDEN_SIZE"], n_agents, B)
                _obs_raw = batchify(minibatch.obs)  # (N, T, B, obs_size)
                _dones = batchify(minibatch.dones)
                _actions = batchify(minibatch.actions)
                _rewards = batchify(minibatch.rewards)
                _avail = batchify(minibatch.avail_actions)
                ep_dones = minibatch.dones["__all__"]  # (T, B)
                prev = jax.nn.one_hot(_actions, n_actions)
                prev = jnp.concatenate([jnp.zeros_like(prev[:, :1]), prev[:, :-1]], axis=1)
                _obs = with_last_action(_obs_raw, prev, _dones)

                x, x_valid = ctx.batch_transitions(
                    _obs_raw[..., :core_dim], _actions, _rewards, ep_dones
                )  # (N, T, B, F), (T, B)
                zero_ctx = jnp.zeros(x.shape[:3] + (1, C))
                tp = train_state.target_network_params
                if use_context:  # contexts of the target network's context network
                    target_contexts = jax.lax.stop_gradient(
                        ctx.prefix_contexts(tp["ctx"], x, ep_dones)
                    )[..., None, :]
                else:
                    target_contexts = zero_ctx
                # context dropout: one keep/drop draw per (agent, trajectory),
                # shared by the online and the target contexts
                if use_context and ctx_dropout > 0:
                    ctx_keep = jax.random.bernoulli(
                        rng_d, 1.0 - ctx_dropout, (n_agents, 1, B, 1)
                    ).astype(jnp.float32)
                    target_contexts = target_contexts * ctx_keep[..., None]
                else:
                    ctx_keep = None

                ret_low, ret_high = discounted_return_bounds(
                    _rewards, ep_dones, config["GAMMA"]
                )

                # ---- targets
                _, q_next_target = apply_q(tp["q"], init_hs, _obs, _dones, target_contexts)
                q_next_target = q_next_target[..., 0, :]  # (N, T, B, A)
                if kappa > 0:
                    bank = ctx_state["bank"][:, None, None]  # (N, 1, 1, M, C)
                    bank_valid = ctx.bank_valid(ctx_state)[:, None, None, :, None]
                    _, bank_q = apply_q(tp["q"], init_hs, _obs, _dones, bank)  # (N,T,B,M,A)
                    bank_q = jnp.where(bank_valid, bank_q, -1e10).max(axis=-2)
                    v_opt = jnp.where(_avail > 0, bank_q, -1e10).max(-1)  # (N, T, B)
                    # empty bank (first updates): fall back to the own-context value
                    v_own = jnp.where(_avail > 0, q_next_target, -1e10).max(-1)
                    v_opt = jnp.where(ctx.bank_valid(ctx_state).any(), v_opt, v_own)

                def _loss_fn(params):
                    if use_context:
                        c = ctx.prefix_contexts(params["ctx"], x, ep_dones)  # (N, T, B, C)
                    else:
                        c = jnp.zeros(x.shape[:3] + (C,))
                    # the dropped contexts feed Q only; probes and bank see c
                    c_q = c if ctx_keep is None else c * ctx_keep
                    _, q = apply_q(params["q"], init_hs, _obs, _dones, c_q[..., None, :])
                    q = q[..., 0, :]
                    chosen = jnp.take_along_axis(q, _actions[..., None], axis=-1)[..., 0]
                    a_star = jnp.argmax(q - (1 - _avail) * 1e10, axis=-1)
                    v_next = jnp.take_along_axis(q_next_target, a_star[..., None], axis=-1)[
                        ..., 0
                    ]
                    if kappa > 0:
                        v_next = (1.0 - kappa) * v_next + kappa * v_opt
                    # dones[t] marks obs t as the first obs of a new episode, so
                    # transition t is terminal iff dones[t + 1].
                    target = (
                        _rewards[:, :-1]
                        + (1 - _dones[:, 1:]) * config["GAMMA"] * v_next[:, 1:]
                    )
                    if twin_clamp:
                        target = jnp.clip(target, ret_low, ret_high)
                    target = jax.lax.stop_gradient(target)
                    td_loss = jnp.mean((chosen[:, :-1] - target) ** 2)
                    aux = {"td_loss": td_loss, "qvals": chosen.mean()}
                    if kappa > 0:
                        own = jnp.where(_avail > 0, q_next_target, -1e10).max(-1)
                        aux["ccrac_opt_gap"] = (v_opt - own).mean()
                    loss = td_loss
                    if use_context and train_encoder:
                        rng_cl, rng_cv = jax.random.split(rng_c)
                        corro, corro_stats = ctx.corro_loss(
                            params["ctx"], rng_cl, x, x_valid, _rewards, ep_dones
                        )
                        loss = loss + ctx.weight * corro
                        aux.update(corro_stats)
                        if ctx.neg_mode == "cvae":  # own parameters, own loss
                            vae, vae_stats = ctx.cvae_loss(params["ctx"], rng_cv, x, x_valid)
                            loss = loss + ctx.cvae_weight * vae
                            aux.update(vae_stats)
                    return loss, (aux, jax.lax.stop_gradient(c))

                (loss, (aux, c)), grads = jax.value_and_grad(_loss_fn, has_aux=True)(
                    train_state.params
                )
                train_state = train_state.apply_gradients(grads=grads)
                train_state = train_state.replace(grad_steps=train_state.grad_steps + 1)

                if use_context:
                    pos_t = episode_positions(ep_dones)  # (T, B)
                    aux["ccrac_ctx_batch_std"] = c.std(axis=2).mean()
                    aux["ccrac_ctx_norm"] = jnp.linalg.norm(c, axis=-1).mean()
                    if private_eps:  # diagnostics only: levels never enter a loss
                        lvl = batchify(minibatch.level).astype(jnp.float32)  # (N, T, B)
                        mates = (lvl.sum(0, keepdims=True) - lvl) / max(n_agents - 1, 1)
                        # fit on the first half of the trajectories, score on the
                        # second (a level is constant within an episode, so an
                        # in-sample fit would overfit the few episodes)
                        half = jnp.arange(B)[None, :] < B // 2  # (1, B)
                        has_ctx = pos_t >= 1
                        fit = (has_ctx & half).reshape(-1)
                        test = (has_ctx & ~half).reshape(-1)
                        flat = lambda a: a.reshape(n_agents, -1, *a.shape[3:])
                        probe = jax.vmap(ridge_r2, in_axes=(0, 0, None, None))
                        aux["ccrac_probe_own_r2"] = probe(flat(c), flat(lvl), fit, test).mean()
                        if n_agents > 1:
                            aux["ccrac_probe_mates_r2"] = probe(
                                flat(c), flat(mates), fit, test
                            ).mean()
                    if use_bank:
                        bank_mask = jnp.broadcast_to(
                            (pos_t >= ctx.min_prefix)[None, ..., None], x.shape[:3] + (1,)
                        )
                        ctx_state = ctx.push_bank(rng_b, ctx_state, c, bank_mask)
                aux["loss"] = loss
                return (train_state, ctx_state, rng), aux

            def _no_learn(train_state, ctx_state, rng):
                aux_shape = jax.eval_shape(
                    lambda ts, cs, r: jax.lax.scan(
                        _learn_phase, (ts, cs, r), None, config["NUM_EPOCHS"]
                    )[1],
                    train_state,
                    ctx_state,
                    rng,
                )
                aux = jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), aux_shape)
                return (train_state, ctx_state, rng), aux

            rng, _rng = jax.random.split(rng)
            is_learn_time = buffer.can_sample(buffer_state) & (
                train_state.timesteps > config["LEARNING_STARTS"]
            )
            (train_state, ctx_state, rng), learn_metrics = jax.lax.cond(
                is_learn_time,
                lambda ts, cs, r: jax.lax.scan(
                    _learn_phase, (ts, cs, r), None, config["NUM_EPOCHS"]
                ),
                _no_learn,
                train_state,
                ctx_state,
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
            }
            metrics.update(jax.tree.map(lambda x: x.mean(), learn_metrics))
            metrics.update(jax.tree.map(lambda x: x.mean(), infos))

            if config.get("TEST_DURING_TRAINING", True):
                rng, _rng = jax.random.split(rng)
                test_state = jax.lax.cond(
                    train_state.n_updates
                    % int(config["NUM_UPDATES"] * config["TEST_INTERVAL"])
                    == 0,
                    lambda _: get_greedy_metrics(_rng, train_state, ctx_state),
                    lambda _: test_state,
                    operand=None,
                )
                metrics.update({"test_" + k: v for k, v in test_state.items()})

            if config["WANDB_MODE"] != "disabled":

                def callback(metrics, original_seed):
                    if config.get("WANDB_LOG_ALL_SEEDS", False):
                        metrics.update(
                            {f"rng{int(original_seed)}/{k}": v for k, v in metrics.items()}
                        )
                    if checkpointing.should_log(metrics):
                        wandb.log(metrics)

                jax.debug.callback(callback, metrics, original_seed)

            runner_state = (train_state, ctx_state, buffer_state, test_state, rng)
            return runner_state, metrics

        def get_greedy_metrics(rng, train_state, ctx_state):
            """Greedy evaluation: every agent acts on its own causal context."""
            if not config.get("TEST_DURING_TRAINING", True):
                return None
            params = train_state.params
            E = config["TEST_NUM_ENVS"]

            def _greedy_env_step(step_state, unused):
                env_state, last_obs, last_dones, last_act, hstate, cc, rng = step_state
                rng, key_s = jax.random.split(rng)
                ep_start = last_dones["__all__"]
                core = batchify(last_obs)[..., :core_dim]
                mem, c = ctx_carry_step(cc, last_act, ep_start, core, params["ctx"])
                _obs = with_last_action(batchify(last_obs), last_act, batchify(last_dones))[
                    :, np.newaxis
                ]
                _dones = batchify(last_dones)[:, np.newaxis]
                valid_actions = test_env.get_valid_actions(env_state.env_state)
                hstate, q_vals, _ = acting_q(params, hstate, _obs, _dones, c, ctx_state)
                actions = get_greedy_actions(q_vals, batchify(valid_actions))
                last_act = jax.nn.one_hot(actions, n_actions)
                actions = unbatchify(actions)
                obs, env_state, rewards, dones, infos = test_env.batch_step(
                    key_s, env_state, actions
                )
                infos = schedules.drop_shaped_reward(infos)
                rew = batchify(jax.tree.map(lambda x: config.get("REW_SCALE", 1) * x, rewards))
                cc = (mem, core, rew, jnp.ones((E,), dtype=bool))
                return (env_state, obs, dones, last_act, hstate, cc, rng), (rewards, dones, infos)

            rng, _rng = jax.random.split(rng)
            init_obs, env_state = test_env.batch_reset(_rng)
            init_dones = {
                agent: jnp.zeros((E), dtype=bool) for agent in env.agents + ["__all__"]
            }
            rng, _rng = jax.random.split(rng)
            hstate = ScannedRNN.initialize_carry(config["HIDDEN_SIZE"], n_agents, E)
            step_state = (
                env_state, init_obs, init_dones,
                jnp.zeros((n_agents, E, n_actions)), hstate, init_ctx_carry(E), _rng,
            )
            step_state, (rewards, dones, infos) = jax.lax.scan(
                _greedy_env_step, step_state, None, config["TEST_NUM_STEPS"]
            )
            return jax.tree.map(
                lambda x: jnp.nanmean(jnp.where(infos["returned_episode"], x, jnp.nan)),
                infos,
            )

        rng, _rng = jax.random.split(rng)
        test_state = get_greedy_metrics(_rng, train_state, ctx_state)

        rng, _rng = jax.random.split(rng)
        init_state = (train_state, ctx_state, buffer_state, test_state, _rng)
        if runner_state is None:
            runner_state = init_state
        if num_updates is None:
            num_updates = config["NUM_UPDATES"]
        runner_state, metrics = jax.lax.scan(_update_step, runner_state, None, num_updates)
        return {"runner_state": runner_state, "metrics": metrics}

    return train


def env_from_config(config):
    env_name = config["ENV_NAME"]
    if "smax" in env_name.lower():
        config["ENV_KWARGS"]["scenario"] = map_name_to_scenario(config["MAP_NAME"])
        env_name = f"{config['ENV_NAME']}_{config['MAP_NAME']}"
        env = make(config["ENV_NAME"], **config["ENV_KWARGS"])
        env = SMAXLogWrapper(env)
    elif "overcooked" in env_name.lower():
        env_name = f"{config['ENV_NAME']}_{config['ENV_KWARGS']['layout']}"
        config["ENV_KWARGS"]["layout"] = overcooked_layouts[config["ENV_KWARGS"]["layout"]]
        env = make(config["ENV_NAME"], **config["ENV_KWARGS"])
        env = LogWrapper(env)
    elif "mpe" in env_name.lower():
        env = make(config["ENV_NAME"], **config["ENV_KWARGS"])
        env = MPELogWrapper(env)
    else:
        env = make(config["ENV_NAME"], **config["ENV_KWARGS"])
        env = LogWrapper(env)
    return env, env_name


def single_run(config):

    config = {**config, **config["alg"]}
    print("Config:\n", OmegaConf.to_yaml(config))

    alg_name = config.get("ALG_NAME", "ccrac_rnn") + param_sharing.tag(config)
    env, env_name = env_from_config(copy.deepcopy(config))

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
        from jaxmarl.wrappers.baselines import save_params

        model_state = runner_state[0]
        save_dir = os.path.join(config["SAVE_PATH"], env_name)
        os.makedirs(save_dir, exist_ok=True)
        OmegaConf.save(
            config,
            os.path.join(save_dir, f"{alg_name}_{env_name}_seed{config['SEED']}_config.yaml"),
        )
        for i, _ in enumerate(rngs):
            # acting needs the Q network and the (online) context network
            params = {
                "q": jax.tree.map(lambda x: x[i], model_state.params["q"]),
                "ctx": jax.tree.map(lambda x: x[i], model_state.params["ctx"]),
            }
            save_params(
                params,
                os.path.join(
                    save_dir, f"{alg_name}_{env_name}_seed{config['SEED']}_vmap{i}.safetensors"
                ),
            )


@hydra.main(version_base=None, config_path="./config", config_name="config")
def main(config):
    config = OmegaConf.to_container(config)
    print("Config:\n", OmegaConf.to_yaml(config))
    single_run(config)


if __name__ == "__main__":
    main()
