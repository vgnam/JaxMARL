"""Deep OODQ with recurrent Double Q and local empirical replay weights."""

import hydra
import jax
import jax.numpy as jnp

import independent_rnn as local
import iql_rnn

env_from_config = iql_rnn.env_from_config


def replay_weights(target, obs, action, window, keep, windows, minimum, beta):
    """One agent. Inputs [time, batch, ...], newest window 0, oldest K-1.

    Match exact local (observation, action) keys in the sampled trajectories.
    The recurrent critic still reads the entire history. Never pool agents.
    """
    n = action.size
    features = obs.reshape(n, -1)
    acts = action.ravel()
    # Lexicographic grouping avoids a quadratic pairwise similarity matrix.
    order = jnp.lexsort((*features.T, acts))
    x, a = features[order], acts[order]
    changed = (a[1:] != a[:-1]) | jnp.any(x[1:] != x[:-1], axis=1)
    group = jnp.zeros(n, jnp.int32).at[order].set(
        jnp.cumsum(jnp.concatenate((jnp.array([False]), changed)), dtype=jnp.int32)
    )
    idx = group, jnp.broadcast_to(window, action.shape).ravel()
    counts = jnp.zeros((n, windows), jnp.int32).at[idx].add(keep.ravel().astype(jnp.int32))
    sums = jnp.zeros((n, windows), target.dtype).at[idx].add(jnp.where(keep, target, 0).ravel())
    eligible = counts >= minimum
    means = sums / jnp.maximum(counts, 1)
    best = jnp.argmax(jnp.where(eligible, means, -jnp.inf), axis=1)
    # Preserve total mass of every local pair. Missing support falls back
    # to pooled replay (unit weights) independently for each mixture term.
    ratio = counts.sum(axis=1)[group] / jnp.maximum(counts[idx], 1)
    current = jnp.where(eligible[group, 0], ratio * (idx[1] == 0), 1.0)
    optimistic = jnp.where(eligible.any(axis=1)[group], ratio * (idx[1] == best[group]), 1.0)
    weight = current + beta * (optimistic - current)
    return jnp.where(keep, weight.reshape(action.shape), 0.0)


def age_bins(dates, now, capacity, windows):
    """Partition the live replay span into chronological bins after wraparound."""
    span = jnp.minimum(now + 1, capacity)
    return (now - dates) * windows // span


def make_train(config, env):
    local.validate(config, "oodq_rnn")
    beta = float(config["OODQ_BETA"])
    windows = int(config["OODQ_WINDOWS"])
    minimum = int(config["OODQ_MIN_COUNT"])
    capacity = config["BUFFER_SIZE"] // config["NUM_ENVS"]
    if not 0 <= beta <= 1 or not 1 <= windows <= capacity or minimum < 1:
        raise ValueError("Invalid OODQ_BETA, OODQ_WINDOWS or OODQ_MIN_COUNT")

    def weights(delta, target, obs, action, dates, now, keep):
        bins = age_bins(dates, now, capacity, windows)
        return jax.vmap(
            lambda y, o, a: replay_weights(y, o, a, bins, keep, windows, minimum, beta)
        )(target, obs, action)

    return iql_rnn.make_train(config, env, td_weights=weights, date_replay=True)


@hydra.main(version_base=None, config_path="./config", config_name="config")
def main(config):
    local.run(config, "oodq_rnn", make_train)


if __name__ == "__main__":
    main()
