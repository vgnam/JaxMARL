"""Shared vs per-agent network parameters for the Q-learning baselines.

``PARAM_SHARING`` (config.yaml, default True):

  True   JaxMARL's convention: one parameter set applied to every agent (the
         agent id one-hot in the input lets it specialise).
  False  every agent has its own network: each parameter leaf gets a leading
         agent axis (N, ...), initialised from independent keys, and the agent
         dimension is vmapped over parameters and inputs together. The target
         network has the same structure. The agent-id input is kept (constant
         per agent, harmless). Centralised modules (QMIX mixer, context
         encoders shared by design) stay shared. Gradients of all agents still
         go through one optimiser; global-norm clipping therefore couples the
         agents' update sizes (as it does with sharing).

    python baselines/QLearning/iql_rnn.py +alg=ql_rnn_smax PARAM_SHARING=False
"""

import jax


def shared(config):
    return bool(config.get("PARAM_SHARING", True))


def param_axis(config):
    """in_axes entry of the parameters when vmapping over agents."""
    return None if shared(config) else 0


def init_agents(init_fn, rng, n_agents, config):
    """``init_fn(rng) -> params``: one set (shared) or N stacked sets."""
    if shared(config):
        return init_fn(rng)
    return jax.vmap(init_fn)(jax.random.split(rng, n_agents))


def agents_vmap(fn, config, *rest_axes):
    """vmap ``fn(params, *xs)`` over the agent axis; ``rest_axes`` are the
    in_axes of the remaining arguments (default 0 for all of them)."""
    return jax.vmap(fn, in_axes=(param_axis(config), *rest_axes))


def tag(config):
    """Suffix for run names: '' when shared, '_ind' with per-agent networks."""
    return "" if shared(config) else "_ind"
