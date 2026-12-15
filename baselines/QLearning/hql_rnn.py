"""Recurrent hysteretic Q-learning with asymmetric squared TD loss."""

import hydra
import jax.numpy as jnp

import independent_rnn as local
import iql_rnn

env_from_config = iql_rnn.env_from_config


def make_train(config, env):
    local.validate(config, "hql_rnn")
    negative = float(config["HQL_NEGATIVE_WEIGHT"])
    if not 0 <= negative <= 1:
        raise ValueError("HQL_NEGATIVE_WEIGHT must be in [0, 1]")

    def weights(delta, *_):
        return jnp.where(delta < 0, negative, 1.0)

    return iql_rnn.make_train(config, env, td_weights=weights)


@hydra.main(version_base=None, config_path="./config", config_name="config")
def main(config):
    local.run(config, "hql_rnn", make_train)


if __name__ == "__main__":
    main()
