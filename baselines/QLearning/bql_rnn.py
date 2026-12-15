"""Recurrent Best Possible Q-Learning (Jiang & Lu, UAI 2025, Algorithm 2).

python baselines/QLearning/bql_rnn.py +alg=bql_rnn_mpp
"""

import hydra
import jax
import jax.numpy as jnp
import optax

import independent_rnn as local
import iql_rnn

env_from_config = iql_rnn.env_from_config


def weighted_error(q, expected_target, lam):
    """Equation 10, asymmetric regression to the lagged expected network."""
    gap = jax.lax.stop_gradient(expected_target) - q
    return jnp.where(gap > 0, 1.0, lam) * jnp.square(gap)


class BQL:
    def __init__(self, config):
        local.validate(config, "bql_rnn")
        self.config = config
        self.epochs = config["NUM_EPOCHS"]
        self.lam = float(config["BQL_LAMBDA"])
        self.tau = float(config["BQL_TAU"])
        if not 0 <= self.lam <= 1 or not 0 < self.tau <= 1:
            raise ValueError("BQL_LAMBDA must be in [0, 1] and BQL_TAU in (0, 1]")

    def create(self, apply, init_params, rng, tx):
        q_key, e_key = jax.random.split(rng)
        q = local.init_network(apply, init_params(q_key), tx)
        expected = local.init_network(apply, init_params(e_key), tx)
        return local.State(local.Agent(q, expected.params, expected))

    def _update(self, agent, batch):
        def losses(q_params, e_params):
            q = batch.values(agent.q, q_params)
            chosen = batch.chosen(q)
            # Eq. 9 bootstraps from the acting Q. Never optimize Q through this target.
            y = batch.targets(batch.greedy_next(q, q), self.config)
            e = batch.chosen(batch.values(agent.expected, e_params))
            e_loss = batch.mean_loss(jnp.square(e - y), self.config)
            # Eq. 10 uses the previous target Q_e, not the freshly fitted Q_e.
            lagged = batch.chosen(batch.values(agent.expected, agent.target))
            q_loss = batch.mean_loss(weighted_error(chosen, lagged, self.lam), self.config)
            return e_loss + q_loss, chosen.mean()

        # The two gradients are independent. Both use the same replay sample.
        stats, (dq, de) = jax.value_and_grad(losses, argnums=(0, 1), has_aux=True)(
            agent.q.params, agent.expected.params
        )
        expected = agent.expected.apply_gradients(grads=de)
        q = agent.q.apply_gradients(grads=dq)
        target = optax.incremental_update(expected.params, agent.target, self.tau)
        return local.Agent(q, target, expected), stats

    def step(self, state, *inputs):
        agents, (loss, qvals) = jax.vmap(self._update)(state.agents, local.Batch(*inputs))
        return state.replace(agents=agents, grad_steps=state.grad_steps + 1), (loss.mean(), qvals.mean())

    def metrics(self, state):
        return {"bql/expected_steps": state.agents.expected.step[0]}


def make_train(config, env):
    return iql_rnn.make_train(config, env, learner=BQL(config))


@hydra.main(version_base=None, config_path="./config", config_name="config")
def main(config):
    local.run(config, "bql_rnn", make_train)


if __name__ == "__main__":
    main()
