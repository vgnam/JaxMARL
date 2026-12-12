"""Fully decentralized Copula-Aware Contextual Q-learning.

Example: python baselines/QLearning/cac_rnn.py +alg=cac_rnn_mpe
Each row of each agent's replay is a local trajectory starting at an env reset.

PARAM_SHARING (config.yaml, default True): one network and optimizer for all agents, trained
on the pooled local trajectories of every agent (the JaxMARL IQL convention; the
rollout manager appends a one-hot agent ID to each observation). Memories and
beliefs stay per agent. PARAM_SHARING=False gives every agent its own network,
filter and optimizer (run name suffix _ind). CAC_DOUBLE_Q selects the next action with the online
network, as iql_rnn does. CAC_DETACH_CONTEXT stops the context loss at the
recurrent trunk. CAC_CONTEXT_BALANCE rescales the context loss every step to
CAC_CONTEXT_WEIGHT times the TD loss, independent of the reward scale.

CAC_LENIENCY (default 0 = off) forgives that share of every negative TD error, as in
hysteretic Q-learning (weight 1 - CAC_LENIENCY on the squared error). With
CAC_LENIENCY_GATE=outcome the share is multiplied by 1 - exp(-CAC_LENIENCY_TRIES * p),
where p = P(reward > 0 | local history, action) from the agent's own outcome model:
only failures of actions that the model has seen pay off are blamed on the others.
"""

import math
from typing import NamedTuple

import hydra
import jax
import jax.numpy as jnp
import optax
import wandb
from flax.training.train_state import TrainState
from omegaconf import OmegaConf

import checkpointing
import schedules
from cac_model import CACNetwork, initial_memory, local_outcome
from iql_rnn import single_run
from jaxmarl.wrappers.baselines import CTRolloutManager, get_space_dim


class Trajectory(NamedTuple):
    obs: jax.Array  # T+1 observations
    available: jax.Array  # T+1 local action masks
    action: jax.Array  # T transitions
    reward: jax.Array
    done: jax.Array


class AgentState(TrainState):
    target: dict


def make_train(config, env):
    agents = env.agents
    count = len(agents)
    envs, steps = int(config["NUM_ENVS"]), int(config["NUM_STEPS"])
    batch = int(config["BUFFER_BATCH_SIZE"])
    capacity = int(config["BUFFER_SIZE"]) // envs * envs
    updates = int(config["TOTAL_TIMESTEPS"]) // (envs * steps)
    config["NUM_UPDATES"] = updates
    if capacity < max(envs, batch) or updates < 1:
        raise ValueError(
            "CAC needs at least one rollout and replay capacity >= batch size."
        )
    manager = CTRolloutManager(env, batch_size=envs)
    evaluator = CTRolloutManager(env, batch_size=int(config["TEST_NUM_ENVS"]))
    n_actions = manager.max_action_space
    hidden, contexts = int(config["HIDDEN_SIZE"]), int(config["CAC_CONTEXTS"])
    mode = config["CAC_OUTCOME"]
    indices = tuple(config["CAC_INDICES"])
    if mode not in ("continuous", "binary") or contexts < 1:
        raise ValueError(
            "Choose a continuous or binary CAC_OUTCOME and CAC_CONTEXTS >= 1."
        )
    if mode == "continuous":
        shortest = min(get_space_dim(env.observation_spaces[a]) for a in agents)
        if (
            len(set(indices)) != len(indices)
            or len(indices) < 2
            or min(indices) < 0
            or max(indices) >= shortest
        ):
            raise ValueError(
                "CAC_INDICES must select at least two distinct local observation coordinates."
            )
    dimensions = len(indices) if mode == "continuous" else 2
    sharing = bool(config.get("PARAM_SHARING", True))
    double_q = bool(config.get("CAC_DOUBLE_Q", False))
    balance = bool(config.get("CAC_CONTEXT_BALANCE", False))
    leniency = float(config.get("CAC_LENIENCY", 0.0))
    gate_mode = str(config.get("CAC_LENIENCY_GATE", "constant"))
    tries = float(config.get("CAC_LENIENCY_TRIES", 100))
    if not 0 <= leniency <= 1 or gate_mode not in ("constant", "outcome") or tries <= 0:
        raise ValueError(
            "CAC_LENIENCY must be in [0, 1], CAC_LENIENCY_GATE constant or outcome, "
            "CAC_LENIENCY_TRIES > 0."
        )
    if leniency > 0 and gate_mode == "outcome" and mode != "binary":
        raise ValueError("CAC_LENIENCY_GATE=outcome needs CAC_OUTCOME=binary.")
    net = CACNetwork(
        n_actions, hidden, contexts, mode, dimensions,
        bool(config.get("CAC_DETACH_CONTEXT", False)),
    )
    axis = None if sharing else 0  # vmap axis of the parameters over agents

    def memory(n):
        return initial_memory(n, hidden, contexts, n_actions)

    epochs = int(config["NUM_EPOCHS"])
    lr = config["LR"]
    if config.get("LR_LINEAR_DECAY", False):
        lr = optax.linear_schedule(lr, 1e-10, epochs * updates)
    opt_name = str(config.get("OPTIMIZER", "radam")).lower()
    if opt_name == "radam":
        opt = optax.radam(lr)
    elif opt_name == "adam":
        opt = optax.adam(lr)
    elif opt_name == "rmsprop":  # PyMARL: RMSprop(alpha=0.99, eps=1e-5)
        opt = optax.rmsprop(lr, decay=0.99, eps=1e-5)
    else:
        raise ValueError(f"OPTIMIZER must be radam, adam or rmsprop, got {opt_name!r}.")
    optimizer = optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), opt)
    eps = optax.linear_schedule(
        config["EPS_START"],
        config["EPS_FINISH"],
        max(1, int(schedules.eps_decay_updates(config))),
    )

    def stack(local):
        return jnp.stack([local[a] for a in agents])

    def rollout(params, key, wrapper, length, epsilon, env_step):
        n = wrapper.batch_size
        key, reset_key = jax.random.split(key)
        obs, state = wrapper.batch_reset(reset_key)
        carry = jax.vmap(lambda _: memory(n))(jnp.arange(count))

        def step(loop, _):
            obs, state, carry, key = loop
            key, action_key, step_key = jax.random.split(key, 3)
            available = stack(wrapper.get_valid_actions(state.env_state)).astype(bool)
            h, q = jax.vmap(
                lambda p, m, o: net.apply(p, m, o, method=net.decide),
                in_axes=(axis, 0, 0),
            )(params, carry, obs)

            def choose(k, values, mask):
                random_key, explore_key = jax.random.split(k)
                greedy = jnp.argmax(jnp.where(mask, values, -jnp.inf), -1)
                random = jnp.argmax(
                    jnp.where(mask, jax.random.uniform(random_key, values.shape), -1),
                    -1,
                )
                return jnp.where(
                    jax.random.uniform(explore_key, greedy.shape) < epsilon,
                    random,
                    greedy,
                )

            actions = jax.vmap(choose)(
                jax.random.split(action_key, count), q, available
            )
            next_obs, state, rewards, dones, info = wrapper.batch_step(
                step_key, state, dict(zip(agents, actions))
            )
            rewards, info = schedules.add_shaped_reward(rewards, info, env_step, config)
            next_obs = stack(next_obs).astype(jnp.float32)
            reward = stack(rewards).astype(jnp.float32)
            done = stack(dones).astype(bool) | dones["__all__"][None]
            outcome = local_outcome(obs, next_obs, reward, mode, indices)
            carry, _ = jax.vmap(
                lambda p, *x: net.apply(p, *x, method=net.observe),
                in_axes=(axis, 0, 0, 0, 0, 0, 0),
            )(params, h, carry.belief, actions, reward, outcome, done)
            return (next_obs, state, carry, key), (
                Trajectory(obs, available, actions, reward, done),
                info,
            )

        (last, state, _, _), (seq, infos) = jax.lax.scan(
            step, (stack(obs).astype(jnp.float32), state, carry, key), None, length
        )
        masks = stack(wrapper.get_valid_actions(state.env_state)).astype(bool)
        seq = seq._replace(
            obs=jnp.concatenate((seq.obs, last[None])),
            available=jnp.concatenate((seq.available, masks[None])),
        )
        # time,agent,env -> agent,env,time (a contiguous row per local trajectory)
        return jax.tree.map(lambda x: jnp.moveaxis(x, 0, 2), seq), infos

    def loss_fn(params, target, traj):
        # Replay the full filter with current parameters. No stored, stale beliefs.
        obs, available, action, reward, done = jax.tree.map(
            lambda x: jnp.swapaxes(x, 0, 1), traj
        )
        outcome = local_outcome(obs[:-1], obs[1:], reward, mode, indices)

        def unroll(p):
            def step(carry, data):
                return net.apply(p, carry, *data)

            last, (q, nll, attainable, belief) = jax.lax.scan(
                step, memory(obs.shape[1]), (obs[:-1], action, reward, outcome, done)
            )
            _, final_q = net.apply(p, last, obs[-1], method=net.decide)
            return jnp.concatenate((q, final_q[None])), nll, attainable, belief

        q, nll, attainable, belief = unroll(params)
        target_q = unroll(target)[0]
        if double_q:
            pick = jnp.argmax(jnp.where(available[1:], q[1:], -jnp.inf), axis=-1)
            best = jnp.take_along_axis(target_q[1:], pick[..., None], axis=-1)[..., 0]
        else:
            best = jnp.max(jnp.where(available[1:], target_q[1:], -jnp.inf), axis=-1)
        td_target = config.get("REW_SCALE", 1) * reward + jnp.where(
            done, 0, config["GAMMA"] * best
        )
        chosen = jnp.take_along_axis(q[:-1], action[..., None], axis=-1)[..., 0]
        error = jax.lax.stop_gradient(td_target) - chosen
        if leniency > 0:
            # Share of a negative TD error that is forgiven. "outcome": the chance that
            # this action would have been rewarded at least once in `tries` attempts,
            # under the agent's own outcome model (Poisson approximation).
            gate = 1.0 if gate_mode == "constant" else 1.0 - jnp.exp(-tries * attainable)
            forgiven = jax.lax.stop_gradient(
                jnp.where(error < 0, leniency * gate, 0.0)
            )
        else:
            forgiven = jnp.zeros_like(error)
        td = jnp.mean((1.0 - forgiven) * jnp.square(error))
        context = nll.sum() / jnp.maximum((~done).sum(), 1)
        entropy = -(belief * jnp.log(jnp.maximum(belief, 1e-30))).sum(-1).mean()
        entropy = entropy / math.log(max(contexts, 2))  # 1 = uniform belief
        weight = config["CAC_CONTEXT_WEIGHT"]
        if balance:
            # the context term always equals CAC_CONTEXT_WEIGHT times the TD loss
            weight = weight * jax.lax.stop_gradient(
                td / jnp.maximum(jnp.abs(context), 1e-8)
            )
        return td + weight * context, (
            td,
            context,
            forgiven.mean(),
            attainable.mean(),
            entropy,
        )

    def train_agent(state, traj):
        (_, metrics), grad = jax.value_and_grad(loss_fn, has_aux=True)(
            state.params, state.target, traj
        )
        return state.apply_gradients(grads=grad), jnp.stack(metrics)

    def initialize(key):
        b = memory(1)
        params = net.init(
            key,
            b,
            jnp.zeros((1, manager.obs_size)),
            jnp.zeros(1, int),
            jnp.zeros(1),
            jnp.zeros((1, dimensions)),
            jnp.zeros(1, bool),
        )
        return AgentState.create(
            apply_fn=net.apply, params=params, target=params, tx=optimizer
        )

    def train(key, runner_state=None, num_updates=None):
        if runner_state is None:
            key, init_key = jax.random.split(key)
            if sharing:
                learners = initialize(init_key)
            else:
                learners = jax.vmap(initialize)(jax.random.split(init_key, count))

            def zeros(length, features=(), dtype=jnp.float32):
                return jnp.zeros((count, capacity, length, *features), dtype)

            replay = Trajectory(
                zeros(steps + 1, (manager.obs_size,)),
                zeros(steps + 1, (n_actions,), bool),
                zeros(steps, dtype=jnp.int32),
                zeros(steps),
                zeros(steps, dtype=bool),
            )
            runner_state = (learners, replay, jnp.int32(0), key)

        def update(runner, _):
            learners, replay, index, key = runner
            key, collect_key, learn_key, test_key = jax.random.split(key, 4)
            seq, infos = rollout(
                learners.params,
                collect_key,
                manager,
                steps,
                eps(index),
                index * envs * steps,
            )
            offset = (index * envs) % capacity
            replay = jax.tree.map(
                lambda buf, x: jax.lax.dynamic_update_slice_in_dim(buf, x, offset, 1),
                replay,
                seq,
            )
            filled = jnp.minimum((index + 1) * envs, capacity)
            env_step = (index + 1) * envs * steps

            def epoch(state, k):
                if sharing:
                    # the same episodes for every agent, pooled into one batch
                    ids = jax.random.randint(k, (batch,), 0, filled)
                    minibatch = jax.tree.map(
                        lambda buf: buf[:, ids].reshape(-1, *buf.shape[2:]), replay
                    )
                    return train_agent(state, minibatch)
                ids = jax.vmap(lambda r: jax.random.randint(r, (batch,), 0, filled))(
                    jax.random.split(k, count)
                )
                minibatch = jax.tree.map(
                    lambda buf: buf[jnp.arange(count)[:, None], ids], replay
                )
                return jax.vmap(train_agent)(state, minibatch)

            learners, losses = jax.lax.cond(
                (filled >= batch) & (env_step >= config["LEARNING_STARTS"]),
                lambda s: jax.lax.scan(epoch, s, jax.random.split(learn_key, epochs)),
                lambda s: (s, jnp.zeros((epochs, 5) if sharing else (epochs, count, 5))),
                learners,
            )
            learners = jax.lax.cond(
                (index + 1) % config["TARGET_UPDATE_INTERVAL"] == 0,
                lambda s: s.replace(
                    target=optax.incremental_update(s.params, s.target, config["TAU"])
                ),
                lambda s: s,
                learners,
            )
            metrics = dict(
                env_step=env_step,
                update_steps=index + 1,
                grad_steps=learners.step if sharing else learners.step[0],
                td_loss=losses[..., 0].mean(),
                context_nll=losses[..., 1].mean(),
                forgiven=losses[..., 2].mean(),
                attainable=losses[..., 3].mean(),
                belief_entropy=losses[..., 4].mean(),
            )
            metrics.update(jax.tree.map(jnp.mean, infos))
            if config.get("TEST_DURING_TRAINING", True):

                def evaluate(_):
                    _, info = rollout(
                        learners.params,
                        test_key,
                        evaluator,
                        int(config["TEST_NUM_STEPS"]),
                        0.0,
                        env_step,
                    )
                    ended = info["returned_episode"]
                    return jnp.where(
                        ended, info["returned_episode_returns"], 0
                    ).sum() / jnp.where(ended.any(), ended.sum(), jnp.nan)

                interval = max(1, int(config["TEST_INTERVAL"] * updates))
                metrics["test_returned_episode_returns"] = jax.lax.cond(
                    (index + 1) % interval == 0,
                    evaluate,
                    lambda _: jnp.float32(jnp.nan),
                    None,
                )
            if config["WANDB_MODE"] != "disabled":

                def log(m):
                    if checkpointing.should_log(m):
                        wandb.log(m)

                jax.debug.callback(log, metrics)
            return (learners, replay, index + 1, key), metrics

        runner_state, metrics = jax.lax.scan(
            update, runner_state, None, updates if num_updates is None else num_updates
        )
        return {"runner_state": runner_state, "metrics": metrics}

    return train


@hydra.main(version_base=None, config_path="./config", config_name="config")
def main(config):
    single_run(OmegaConf.to_container(config), train_builder=make_train)


if __name__ == "__main__":
    main()
