"""Recurrent Multi-Agent Alternate Q-Learning (Su et al., AAMAS 2024).

python baselines/QLearning/ma2ql_rnn.py +alg=ma2ql_rnn_lbf
"""

import hydra
import jax
import jax.numpy as jnp
import optax

import independent_rnn as local
import iql_rnn

env_from_config = iql_rnn.env_from_config


class MA2QL:
    def __init__(self, config, n_agents):
        local.validate(config, "ma2ql_rnn")
        self.config = config
        self.n_agents = n_agents
        self.turn_steps = int(config["MA2QL_TURN_STEPS"])
        # Match IQL's total number of individual optimizer steps. Only the
        # active learner incurs a forward/backward pass on each minibatch.
        self.epochs = n_agents * config["NUM_EPOCHS"]
        self.target_steps = config["TARGET_UPDATE_INTERVAL"] * config["NUM_EPOCHS"]
        if self.turn_steps < 1 or self.target_steps < 1:
            raise ValueError("MA2QL_TURN_STEPS and TARGET_UPDATE_INTERVAL must be positive")

    def create(self, apply, init_params, rng, tx):
        q = local.init_network(apply, init_params(rng), tx)
        return local.State(local.Agent(q, q.params))

    def active(self, grad_steps):
        return (grad_steps // self.turn_steps) % self.n_agents

    def step(self, state, *inputs):
        i = self.active(state.grad_steps)
        # Slice the entire optimizer state before updating. A gradient mask
        # alone would still let Adam's momentum move inactive policies.
        agent, batch = jax.tree.map(lambda x: x[i], (state.agents, local.Batch(*inputs)))
        target_values = batch.values(agent.q, agent.target)

        def loss_fn(params):
            q = batch.values(agent.q, params)
            chosen = batch.chosen(q)
            y = batch.targets(batch.greedy_next(q, target_values), self.config)
            return batch.mean_loss(jnp.square(chosen - y), self.config), chosen.mean()

        stats, grads = jax.value_and_grad(loss_fn, has_aux=True)(agent.q.params)
        q = agent.q.apply_gradients(grads=grads)
        target = jax.lax.cond(
            q.step % self.target_steps == 0,
            lambda: optax.incremental_update(q.params, agent.target, self.config["TAU"]),
            lambda: agent.target,
        )
        agents = jax.tree.map(
            lambda x, new: x.at[i].set(new), state.agents, local.Agent(q, target)
        )
        return state.replace(agents=agents, grad_steps=state.grad_steps + 1), stats

    def metrics(self, state):
        steps = state.agents.q.step
        return {
            "ma2ql/next_agent": self.active(state.grad_steps),
            "ma2ql/min_steps": steps.min(),
            "ma2ql/max_steps": steps.max(),
        }


def make_train(config, env):
    return iql_rnn.make_train(config, env, learner=MA2QL(config, len(env.agents)))


@hydra.main(version_base=None, config_path="./config", config_name="config")
def main(config):
    local.run(config, "ma2ql_rnn", make_train)


if __name__ == "__main__":
    main()
