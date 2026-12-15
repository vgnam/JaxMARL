"""Local recurrent minibatches and optimizer state for BQL and MA2QL."""

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from flax import struct
from flax.training.train_state import TrainState

import param_sharing


@struct.dataclass
class Agent:
    q: TrainState
    target: Any  # Q_e target in BQL, Q target in MA2QL
    expected: Any = None  # BQL only


@struct.dataclass
class State:
    agents: Agent  # every array, including optimizer counters, has a leading agent axis
    timesteps: int = 0
    n_updates: int = 0
    grad_steps: int = 0

    @property
    def params(self):
        """Only the acting Q network is needed for rollout and model export."""
        return self.agents.q.params


def init_network(apply, params, tx):
    def init_one(p):
        return TrainState.create(apply_fn=apply, params=p, tx=tx)

    return jax.vmap(init_one)(params)


class Batch(NamedTuple):
    """One agent after slicing the outer agent axis. Inputs are time-major."""

    hidden: Any
    obs: Any
    resets: Any
    actions: Any
    rewards: Any
    available: Any

    def values(self, network, params):
        return network.apply_fn(params, self.hidden, self.obs, self.resets)[1]

    def chosen(self, q):
        return jnp.take_along_axis(q, self.actions[..., None], axis=-1)[:-1, ..., 0]

    def greedy_next(self, online, evaluation):
        valid = jnp.where(self.available[1:] > 0, online[1:], -jnp.inf)
        best = jnp.argmax(valid, axis=-1, keepdims=True)
        return jnp.take_along_axis(evaluation[1:], best, axis=-1)[..., 0]

    def targets(self, next_values, config):
        terminal = self.resets[1:] if config.get("CORRECT_DONE_INDEX", True) else self.resets[:-1]
        boot = jnp.where(terminal, 0.0, config["GAMMA"] * next_values)
        return jax.lax.stop_gradient(self.rewards[:-1] + boot)

    def mean_loss(self, errors, config):
        if config.get("TIMELIMIT_MODE", "terminal") != "mask":
            return errors.mean()

        def count(t, reset):
            t = jnp.where(reset, 0, t + 1)
            return t, t

        _, age = jax.lax.scan(count, -jnp.ones_like(self.resets[0], dtype=jnp.int32), self.resets)
        cut = self.resets[1:].astype(bool) & (age[:-1] + 1 >= config["TIME_LIMIT"])
        return jnp.where(cut, 0.0, errors).sum() / jnp.maximum((~cut).sum(), 1)


def validate(config, name):
    if param_sharing.shared(config):
        raise ValueError(f"{name} requires PARAM_SHARING=False")
    if config.get("ALG_NAME", name) != name:
        raise ValueError(f"Use a {name} preset with {name}.py")
    if config["NUM_STEPS"] < 2 or config["NUM_EPOCHS"] < 1:
        raise ValueError("Need at least two observations and one gradient step")


def run(config, name, builder):
    from omegaconf import OmegaConf
    import iql_rnn

    cfg = OmegaConf.to_container(config, resolve=True)
    if cfg.get("HYP_TUNE"):
        raise ValueError("Use Hydra overrides for these baselines, not the IQL sweep")
    cfg["alg"].setdefault("ALG_NAME", name)
    validate({**cfg, **cfg["alg"]}, name)
    iql_rnn.single_run(cfg, train_builder=builder)
