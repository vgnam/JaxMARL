"""Local recurrent Q function and Gaussian-copula HMM for CAC."""

from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import logsumexp, ndtri


class Memory(NamedTuple):
    hidden: jax.Array
    belief: jax.Array
    previous_action: jax.Array
    previous_reward: jax.Array


def initial_memory(batch, hidden, contexts, actions):
    return Memory(
        jnp.zeros((batch, hidden)),
        jnp.full((batch, contexts), 1.0 / contexts),
        jnp.zeros((batch, actions)),
        jnp.zeros((batch, 1)),
    )


def local_outcome(obs, next_obs, reward, mode, indices):
    if mode == "binary":
        # Both indicators are available to the individual agent.
        changed = jnp.any(next_obs != obs, axis=-1)
        return jnp.stack((changed, reward > 0), axis=-1).astype(jnp.float32)
    return (next_obs - obs)[..., jnp.asarray(indices)]


def continuous_log_terms(outcome, marginal, dependence):
    """Return the shared log marginal density and the context-specific log copula."""
    loc, raw_scale = jnp.split(marginal, 2, axis=-1)
    scale = nn.softplus(raw_scale) + 1e-3
    residual = (outcome - loc) / scale
    log_pdf = -nn.softplus(residual) - nn.softplus(-residual) - jnp.log(scale)
    q = ndtri(jnp.clip(nn.sigmoid(residual), 1e-6, 1 - 1e-6))
    if dependence.ndim == 1:
        rho = dependence
        x, y = q[..., 0:1], q[..., 1:2]
        det = 1 - rho**2
        log_c = -0.5 * (
            jnp.log(det) + (rho**2 * (x * x + y * y) - 2 * rho * x * y) / det
        )
    else:

        def density(chol):
            whitened = solve_triangular(chol, q.T, lower=True).T
            log_det = jnp.log(jnp.diag(chol)).sum()
            return -log_det - 0.5 * (whitened**2 - q**2).sum(-1)

        log_c = jax.vmap(density, out_axes=-1)(dependence)
    return log_pdf.sum(axis=-1), log_c


# Plackett's bivariate normal CDF integral, using r=sin(theta).
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(24)


def binary_log_mass(outcome, logits, rho):
    """Gaussian rectangle probabilities for binary observations (no jitter)."""
    # Reflect each axis so the observed cell is always a lower-left rectangle.
    sign = 1 - 2 * outcome
    prob = jnp.clip(nn.sigmoid(-sign * logits), 1e-5, 1 - 1e-5)
    x, y = jnp.moveaxis(ndtri(prob), -1, 0)
    angle = jnp.arcsin(rho * jnp.prod(sign, axis=-1, keepdims=True))
    theta = 0.5 * angle[..., None] * (jnp.asarray(_NODES) + 1)
    x, y = x[..., None, None], y[..., None, None]
    exponent = -0.5 * (x * x + y * y - 2 * x * y * jnp.sin(theta)) / jnp.cos(theta) ** 2
    correction = angle * jnp.sum(jnp.asarray(_WEIGHTS) * jnp.exp(exponent), axis=-1)
    mass = prob.prod(axis=-1, keepdims=True) + correction / (4 * jnp.pi)
    return jnp.log(jnp.maximum(mass, 1e-12))


class CACNetwork(nn.Module):
    actions: int
    hidden: int
    contexts: int
    mode: str
    dimensions: int = 2
    # True: the context loss trains only the emission/copula/transition
    # parameters, not the recurrent trunk that the Q head reads.
    detach: bool = False

    def setup(self):
        self.gru = nn.GRUCell(self.hidden)
        self.encoder = nn.Dense(self.hidden)
        self.value_hidden = nn.Dense(self.hidden)
        self.value = nn.Dense(self.actions)
        self.emission_hidden = nn.Dense(self.hidden)
        self.margins = nn.Dense(2 if self.mode == "binary" else 2 * self.dimensions)
        shape = (
            (self.contexts,)
            if self.dimensions == 2
            else (self.contexts, self.dimensions * (self.dimensions - 1) // 2)
        )
        self.raw_rho = self.param(
            "dependence", nn.initializers.normal(stddev=0.35), shape
        )
        self.transition = self.param(
            "transition_logits",
            lambda key, shape: 2.0 * jnp.eye(shape[0]),
            (self.contexts, self.contexts),
        )

    def decide(self, memory, obs):
        inputs = jnp.concatenate(
            (obs, memory.previous_action, memory.previous_reward), -1
        )
        hidden, _ = self.gru(memory.hidden, nn.relu(self.encoder(inputs)))
        joint = jnp.concatenate((hidden, jax.lax.stop_gradient(memory.belief)), -1)
        return hidden, self.value(nn.relu(self.value_hidden(joint)))

    def observe(self, hidden, belief, action, reward, outcome, done):
        action_vec = jax.nn.one_hot(action, self.actions)
        trunk = jax.lax.stop_gradient(hidden) if self.detach else hidden
        v = jnp.concatenate((trunk, action_vec), axis=-1)
        marginal = self.margins(nn.relu(self.emission_hidden(v)))
        if self.dimensions == 2:
            dependence = 0.98 * jnp.tanh(self.raw_rho)
        else:
            # Unit row norms give a correlation matrix; a positive diagonal
            # in its Cholesky factor guarantees positive definiteness.
            rows, cols = np.tril_indices(self.dimensions, -1)
            base = jnp.broadcast_to(
                jnp.eye(self.dimensions),
                (self.contexts, self.dimensions, self.dimensions),
            )
            lower = base.at[:, rows, cols].set(self.raw_rho)
            dependence = lower / jnp.linalg.norm(lower, axis=-1, keepdims=True)
        if self.mode == "binary":
            log_margin = 0.0
            evidence = binary_log_mass(outcome, marginal, dependence)
            # P(reward > 0 | local history, action): the copula keeps the marginals
            attainable = nn.sigmoid(marginal[..., 1])
        else:
            log_margin, evidence = continuous_log_terms(outcome, marginal, dependence)
            attainable = jnp.zeros(marginal.shape[:-1])
        joint = jnp.log(jnp.maximum(belief, 1e-30)) + evidence
        log_pred = log_margin + logsumexp(joint, axis=-1)
        next_belief = nn.softmax(joint) @ nn.softmax(self.transition, axis=-1)
        # JaxMARL auto-resets. The returned obs after done belongs to the next episode.
        carry = Memory(
            jnp.where(done[..., None], 0, hidden),
            jnp.where(done[..., None], 1.0 / self.contexts, next_belief),
            jnp.where(done[..., None], 0, action_vec),
            jnp.where(done, 0, reward)[..., None],
        )
        return carry, (jnp.where(done, 0, -log_pred), attainable)

    def __call__(self, memory, obs, action, reward, outcome, done):
        hidden, q = self.decide(memory, obs)
        following, (nll, attainable) = self.observe(
            hidden, memory.belief, action, reward, outcome, done
        )
        return following, (q, nll, attainable, memory.belief)
