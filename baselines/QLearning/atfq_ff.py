"""ATFQ (deep, feed-forward): afterstate team-optimistic Q-learning for fully decentralised
cooperative MARL, on QTRAN's modified predator-prey with the positional observation.

    python baselines/QLearning/atfq_ff.py +alg=atfq_ff_mpp PARAM_SHARING=False
    python baselines/QLearning/atfq_ff.py +alg=atfq_ff_mpp PARAM_SHARING=False alg.MPP_D=True

Setting. Every predator learns alone from its own stream (observation, own action, team
reward, next observation). It never sees the teammate's action and nothing is exchanged
between the agents. With PARAM_SHARING=False (the setting this method is meant for) each
agent has its own networks, initialised independently. The observation must show the
positions of both predators and the prey (ENV_KWARGS.obs_type: "state"): the method reads
the teammate's *displacement* from two consecutive observations, so it does not apply to
the "dac" observation, which hides the teammate.

Method (deep form of the tabular ATFQ in baselines/QLearning/tabular/tabular_mpp.py).
A step is split in two halves. First the predators move: s -> z, the afterstate
z = (both predators' next cells, the prey's current cell), which the agent reads from
(o, o'). Then the environment answers: z -> (r, s'), the prey's move, the capture and the
respawn. Agent i learns

    W_i(z)  <-  r + gamma * max_{a', x''}  W_i( z(o'; a', x'') )

where a' is its own next action and x'' the teammate's next displacement: optimistic
about what the teammate will do, an ordinary regression (expectation) over what the
environment does. The candidates z(o; a, x') come from the agent's own learned model
M_i(o, a) -> P(own displacement, teammate displacement), trained by cross-entropy on its
own transitions: a pair (a, x') is a candidate when P(x' | o, a) >= GATE_PROB (or x' is
the most likely effect for a), and the agent's own cell in it is its most likely
displacement. KINEMATICS: "oracle" replaces the learned model by the environment's
movement rule (upper control, not the proposed method).

Acting (standard epsilon-greedy on top of one of):
  ACT_RULE: "friend"   every agent plays its part of its best candidate.
  ACT_RULE: "ordered"  agent 0 as above. Any other agent predicts agent 0's displacement
            x_hat from its own best candidate, and mixes that prediction with its model's
            P(x' | o, a), weighting the prediction by `trust`, the running rate at which
            its past predictions matched what agent 0 then did. With trust 1 this is the
            friend rule; when the two agents' networks disagree, trust drops and the agent
            answers the behaviour it actually observes. Value targets keep the max.

Assumption. The second half of the step must depend on (s, a) only through z. True on
MPP-D (MPP_D: True, a predator's move into the prey's current cell is blocked); violated
on the standard game, where the prey is resolved in the same move chain (the tabular
study measured a clear loss there).

The transition that ends an episode is left out of the losses (its next observation is
already the reset one, so its afterstate cannot be read); the 100-step limit is therefore
not treated as a terminal state.
"""

import copy
import json
import os
from typing import Any

import chex
import flashbax as fbx
import flax.linen as nn
import hydra
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
from omegaconf import OmegaConf

import wandb

import checkpointing
import param_sharing
import schedules
from flat_buffer import FlatTrajectoryBuffer
from jaxmarl.environments.modified_predator_prey.modified_predator_prey import (
    _MOVES,
    STAY,
    ModifiedPredatorPrey,
)
from jaxmarl.wrappers.baselines import CTRolloutManager, LogWrapper


class ModifiedPredatorPreyD(ModifiedPredatorPrey):
    """MPP-D: a predator's move into the prey's current cell is blocked (= stay), so the
    predators' next cells never depend on the prey's random move."""

    def step_env(self, key, state, actions):
        pred, prey = state.pos[: self.n_predators], state.pos[self.n_predators :]
        blocked = {}
        for i, a in enumerate(self.agents):
            tgt = pred[i] + _MOVES[actions[a]]
            hit = jnp.any(jnp.all(tgt[None] == prey, axis=-1))
            blocked[a] = jnp.where(hit, STAY, actions[a])
        return super().step_env(key, state, blocked)


class MLP(nn.Module):
    out_dim: int
    hidden_dim: int
    n_layers: int = 2

    @nn.compact
    def __call__(self, x):
        for _ in range(self.n_layers):
            x = nn.Dense(self.hidden_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
            x = nn.relu(x)
        return nn.Dense(self.out_dim, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(x)


@chex.dataclass(frozen=True)
class Transition:
    pos: chex.Array  # (E, 2) cells read from the observation
    actions: chex.Array  # (N,)
    reward: chex.Array  # ()
    pos_next: chex.Array  # (E, 2)
    valid: chex.Array  # () False for the transition that ends an episode


class CustomTrainState(TrainState):
    target_network_params: Any
    trust: Any  # (N,) running hit rate of each agent's prediction of agent 0
    rbar: Any  # (N,) each agent's own estimate of the reward rate (reward centering)
    timesteps: int = 0
    n_updates: int = 0
    grad_steps: int = 0


def make_train(config, env):
    P_AXIS = param_sharing.param_axis(config)
    config["NUM_UPDATES"] = config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]

    base = env.unwrapped if hasattr(env, "unwrapped") else env
    while hasattr(base, "_env"):
        base = base._env
    assert isinstance(base, ModifiedPredatorPrey), "atfq_ff.py is written for ModifiedPredatorPrey."
    assert base.obs_type == "state", 'ATFQ needs the positional observation: ENV_KWARGS.obs_type="state".'
    assert base.n_predators == 2 and base.n_prey == 1, "two predators and one prey only."
    N, E, m, A = base.n_predators, base.n_entities, base.map_size, base.n_actions
    PREY = N
    mpp_d = isinstance(base, ModifiedPredatorPreyD)

    kin = str(config.get("KINEMATICS", "model"))
    rule = str(config.get("ACT_RULE", "ordered"))
    gate = float(config.get("GATE_PROB", 0.005))
    trust_lr = float(config.get("TRUST_LR", 0.001))
    fixed_trust = config.get("TRUST_FIXED", None)
    center_lr = float(config.get("CENTER_LR", 0.01))
    # control: plain independent Q-learning Q_i(o, a_i) with the same inputs, networks, budget
    # and centering (no afterstate, no optimism about the teammate)
    plain = bool(config.get("ABLATION_IQL", False))
    assert kin in ("model", "oracle") and rule in ("friend", "ordered")

    eps_scheduler = optax.linear_schedule(
        init_value=config["EPS_START"],
        end_value=config["EPS_FINISH"],
        transition_steps=schedules.eps_decay_updates(config),
    )

    w_net = MLP(out_dim=A if plain else 1, hidden_dim=config["HIDDEN_SIZE"], n_layers=int(config.get("N_LAYERS", 2)))
    m_net = MLP(out_dim=A * A * A, hidden_dim=config["HIDDEN_SIZE"], n_layers=int(config.get("N_LAYERS", 2)))
    rel = str(config.get("ENCODING", "abs+rel")) == "abs+rel"
    enc_dim = E * 2 * m + (N * 2 * (2 * m - 1) if rel else 0)

    def decode(obs):
        """Cells of every entity from one agent's own observation: (..., obs) -> (..., E, 2)."""
        p = jnp.round(obs[..., : 2 * E] * m + m / 2.0).astype(jnp.int32)
        return p.reshape(obs.shape[:-1] + (E, 2))

    def enc(pos):
        """(..., E, 2) cells -> one-hot rows and columns of every entity, plus (ENCODING
        "abs+rel") the one-hot row and column offsets of each predator from the prey."""
        pos = jnp.clip(pos, 0, m - 1)
        out = jax.nn.one_hot(pos, m).reshape(pos.shape[:-2] + (E * 2 * m,))
        if rel:
            off = pos[..., :N, :] - pos[..., PREY : PREY + 1, :] + (m - 1)
            off = jax.nn.one_hot(off, 2 * m - 1).reshape(pos.shape[:-2] + (N * 2 * (2 * m - 1),))
            out = jnp.concatenate([out, off], axis=-1)
        return out

    def displacement(delta):
        """(..., 2) cell difference -> index of the move (0 if it is none of the five)."""
        return jnp.argmax(jnp.all(delta[..., None, :] == _MOVES, axis=-1), axis=-1)

    def afterstate(pos, pos_next):
        return pos_next.at[..., PREY, :].set(pos[..., PREY, :])

    def candidates(m_params, pos, i):
        """Afterstates agent i considers at `pos`: (A, A, E, 2) cells indexed by (own action,
        teammate effect), their feasibility mask and P(effect | o, own action)."""
        j = 1 - i
        if kin == "oracle":

            def nxt(a, b):
                acts = jnp.zeros((E,), jnp.int32).at[i].set(a).at[j].set(b).at[PREY].set(STAY)
                tgt = pos[:N] + _MOVES[acts[:N]]
                hit = jnp.all(tgt == pos[PREY][None], axis=-1)
                acts = acts.at[:N].set(jnp.where(hit, STAY, acts[:N]))  # prey cell is never entered
                return base._move_all(pos, acts)

            zc = jax.vmap(lambda a: jax.vmap(lambda b: nxt(a, b))(jnp.arange(A)))(jnp.arange(A))
            return zc, jnp.ones((A, A), bool), jnp.full((A, A), 1.0 / A)
        logits = m_net.apply(m_params, enc(pos)).reshape(A, A * A)
        p = jax.nn.softmax(logits, axis=-1).reshape(A, A, A)  # (own action, own displacement, effect)
        px = p.sum(1)  # (own action, effect)
        dhat = jnp.argmax(p, axis=1)  # (own action, effect): usual own displacement
        ok = (px >= gate) | (px >= px.max(-1, keepdims=True))
        own = pos[i][None, None] + _MOVES[dhat]  # (A, A, 2)
        mate = jnp.broadcast_to((pos[j][None] + _MOVES)[None], (A, A, 2))
        zc = jnp.broadcast_to(pos, (A, A, E, 2))
        zc = jnp.where((jnp.arange(E) == i)[None, None, :, None], own[:, :, None, :], zc)
        zc = jnp.where((jnp.arange(E) == j)[None, None, :, None], mate[:, :, None, :], zc)
        return jnp.clip(zc, 0, m - 1), ok, px

    def cand_values(w_params, zc):
        return w_net.apply(w_params, enc(zc)).squeeze(-1)  # (A, A)

    def act_values(params, pos, i, trust):
        """Value of each own action under the action rule, the predicted effect of the
        teammate, and diagnostics."""
        if plain:
            return w_net.apply(params["w"], enc(pos)), jnp.zeros((), jnp.int32), jnp.zeros((), jnp.int32)
        zc, ok, px = candidates(params["m"], pos, i)
        U = cand_values(params["w"], zc)
        Um = jnp.where(ok, U, -jnp.inf)
        friend = Um.max(-1)
        xhat = jnp.argmax(Um.reshape(-1)) % A
        if rule == "friend":
            return friend, xhat, ok.sum()
        pw = jnp.where(ok, px, 0.0)
        pw = pw / jnp.maximum(pw.sum(-1, keepdims=True), 1e-9)
        bel = trust * (jnp.arange(A) == xhat)[None, :] * ok + (1.0 - trust) * pw
        tot = bel.sum(-1, keepdims=True)
        bel = jnp.where(tot > 0, bel / jnp.maximum(tot, 1e-9), pw)
        follow = (bel * jnp.where(ok, U, 0.0)).sum(-1)
        return jnp.where(i == 0, friend, follow), xhat, ok.sum()

    def policy(params, pos, trust):
        """pos (B, E, 2) -> per-agent action values (N, B, A), predictions (N, B), gate sizes."""
        per_agent = lambda p, i, t: jax.vmap(lambda x: act_values(p, x, i, t))(pos)  # noqa: E731
        return jax.vmap(per_agent, in_axes=(P_AXIS, 0, 0))(params, jnp.arange(N), trust)

    def eps_greedy(rng, q_vals, eps):
        rng_a, rng_e = jax.random.split(rng)
        greedy = jnp.argmax(q_vals, axis=-1)
        random = jax.random.randint(rng_a, greedy.shape, 0, A)
        return jnp.where(jax.random.uniform(rng_e, greedy.shape) < eps, random, greedy)

    def unbatchify(x):
        return {agent: x[i] for i, agent in enumerate(env.agents)}

    def train(rng, runner_state=None, num_updates=None):
        original_seed = rng[0]
        rng, _rng = jax.random.split(rng)
        wrapped_env = CTRolloutManager(env, batch_size=config["NUM_ENVS"])
        test_env = CTRolloutManager(env, batch_size=config["TEST_NUM_ENVS"])

        def create_agent(rng):
            def init(k):
                kw, km = jax.random.split(k)
                return {
                    "w": w_net.init(kw, jnp.zeros((1, enc_dim))),
                    "m": m_net.init(km, jnp.zeros((1, enc_dim))),
                }

            params = param_sharing.init_agents(init, rng, N, config)
            lr_scheduler = optax.linear_schedule(
                init_value=config["LR"],
                end_value=1e-10,
                transition_steps=config["NUM_EPOCHS"] * config["NUM_UPDATES"],
            )
            lr = lr_scheduler if config.get("LR_LINEAR_DECAY", False) else config["LR"]
            opt_name = str(config.get("OPTIMIZER", "radam")).lower()
            opt = {"radam": optax.radam, "adam": optax.adam}[opt_name](learning_rate=lr)
            tx = optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), opt)
            trust0 = 1.0 if fixed_trust is None else float(fixed_trust)
            return CustomTrainState.create(
                apply_fn=None,
                params=params,
                target_network_params=params,
                trust=jnp.full((N,), trust0),
                rbar=jnp.zeros((N,)),
                tx=tx,
            )

        rng, _rng = jax.random.split(rng)
        train_state = create_agent(_rng)

        T = config["NUM_STEPS"]
        sample = Transition(
            pos=jnp.zeros((T, E, 2), jnp.int32),
            actions=jnp.zeros((T, N), jnp.int32),
            reward=jnp.zeros((T,), jnp.float32),
            pos_next=jnp.zeros((T, E, 2), jnp.int32),
            valid=jnp.zeros((T,), bool),
        )
        buffer = fbx.make_trajectory_buffer(
            max_length_time_axis=config["BUFFER_SIZE"] // config["NUM_ENVS"],
            min_length_time_axis=config["BUFFER_BATCH_SIZE"],
            sample_batch_size=config["BUFFER_BATCH_SIZE"],
            add_batch_size=config["NUM_ENVS"],
            sample_sequence_length=1,
            period=1,
        )
        buffer = FlatTrajectoryBuffer(buffer, sample)
        buffer_state = buffer.init(sample)

        def agent_loss(params, target_params, rbar, i, batch):
            """Losses of agent i on a batch of its own transitions (leaves (T, B, ...))."""
            j = 1 - i
            pos, pos_next = batch.pos, batch.pos_next
            valid = batch.valid.astype(jnp.float32)
            n_valid = jnp.maximum(valid.sum(), 1.0)
            a_i = jnp.take(batch.actions, i, axis=-1)
            m_sg = jax.lax.stop_gradient(params["m"])
            w_sg = jax.lax.stop_gradient(params["w"])
            if plain:
                q = w_net.apply(params["w"], enc(pos))
                w = jnp.take_along_axis(q, a_i[..., None], axis=-1).squeeze(-1)
                best = jnp.argmax(w_net.apply(w_sg, enc(pos_next)), axis=-1)
                v_next = jnp.take_along_axis(
                    w_net.apply(target_params["w"], enc(pos_next)), best[..., None], axis=-1
                ).squeeze(-1)
            else:
                w = w_net.apply(params["w"], enc(afterstate(pos, pos_next))).squeeze(-1)

                def next_value(p):
                    zc, ok, _ = candidates(m_sg, p, i)
                    on = jnp.where(ok, cand_values(w_sg, zc), -jnp.inf).reshape(-1)
                    return cand_values(target_params["w"], zc).reshape(-1)[jnp.argmax(on)]

                v_next = jax.vmap(jax.vmap(next_value))(pos_next)
            # reward centering (Naik et al. 2024): the agent subtracts its own estimate of the
            # reward rate, which removes the common offset r / (1 - gamma) the values would
            # otherwise have to climb to through the target network
            target = jax.lax.stop_gradient(batch.reward - rbar + config["GAMMA"] * v_next)
            td = (valid * (target - w)).sum() / n_valid
            v_loss = (valid * (w - target) ** 2).sum() / n_valid

            # own model: which (own displacement, teammate displacement) follows (o, a_i)
            d_own = displacement(pos_next[..., i, :] - pos[..., i, :])
            d_mate = displacement(pos_next[..., j, :] - pos[..., j, :])
            logits = m_net.apply(params["m"], enc(pos)).reshape(pos.shape[:-2] + (A, A * A))
            logits = jnp.take_along_axis(logits, a_i[..., None, None], axis=-2).squeeze(-2)
            logp = jax.nn.log_softmax(logits, axis=-1)
            label = d_own * A + d_mate
            m_loss = -(valid * jnp.take_along_axis(logp, label[..., None], axis=-1).squeeze(-1)).sum() / n_valid
            # own displacement given the effect that happened (should go to 1), and the teammate's
            # effect alone (bounded by how predictable the teammate is)
            p3 = jax.nn.softmax(logits, axis=-1).reshape(logits.shape[:-1] + (A, A))
            own_given = jnp.take_along_axis(p3, d_mate[..., None, None], axis=-1).squeeze(-1)
            acc_own = (valid * (jnp.argmax(own_given, -1) == d_own)).sum() / n_valid
            acc_mate = (valid * (jnp.argmax(p3.sum(-2), -1) == d_mate)).sum() / n_valid
            over = (valid * (v_next - w)).sum() / n_valid  # bootstrap value minus current value
            aux = (v_loss, m_loss, acc_own, acc_mate, (valid * w).sum() / n_valid, over, jax.lax.stop_gradient(td))
            return v_loss + config.get("MODEL_LOSS_WEIGHT", 1.0) * m_loss, aux

        def _update_step(runner_state, unused):
            train_state, buffer_state, test_state, rng = runner_state

            def _step_env(carry, _):
                last_obs, env_state, trust, rng = carry
                rng, rng_a, rng_s = jax.random.split(rng, 3)
                pos = decode(last_obs[env.agents[0]])  # the state observation is the same for all
                q_vals, xhat, n_ok = policy(train_state.params, pos, trust)
                eps = eps_scheduler(train_state.n_updates)
                actions = jax.vmap(eps_greedy, in_axes=(0, 0, None))(jax.random.split(rng_a, N), q_vals, eps)
                new_obs, new_env_state, rewards, dones, infos = wrapped_env.batch_step(
                    rng_s, env_state, unbatchify(actions)
                )
                pos_next = decode(new_obs[env.agents[0]])
                valid = ~dones["__all__"]
                # did agent 0 do what each agent predicted?
                lead = displacement(pos_next[:, 0] - pos[:, 0])
                hit = (xhat == lead[None]).astype(jnp.float32)  # (N, B)
                if fixed_trust is None:
                    w = trust_lr * valid.astype(jnp.float32)[None]
                    trust = trust + (w * (hit - trust[:, None])).sum(-1)
                tr = Transition(
                    pos=pos,
                    actions=jnp.swapaxes(actions, 0, 1),
                    reward=config.get("REW_SCALE", 1) * rewards["__all__"],
                    pos_next=pos_next,
                    valid=valid,
                )
                return (new_obs, new_env_state, trust, rng), (tr, infos, hit.mean(-1), n_ok.mean(-1))

            rng, _rng = jax.random.split(rng)
            init_obs, env_state = wrapped_env.batch_reset(_rng)
            rng, _rng = jax.random.split(rng)
            (_, _, trust, _), (traj, infos, hits, n_ok) = jax.lax.scan(
                _step_env, (init_obs, env_state, train_state.trust, _rng), None, T
            )
            train_state = train_state.replace(
                timesteps=train_state.timesteps + T * config["NUM_ENVS"], trust=trust
            )
            buffer_state = buffer.add(
                buffer_state, jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1)[:, np.newaxis], traj)
            )

            def _learn_phase(carry, _):
                train_state, rng = carry
                rng, _rng = jax.random.split(rng)
                batch = buffer.sample(buffer_state, _rng).experience
                batch = jax.tree.map(lambda x: jnp.swapaxes(x[:, 0], 0, 1), batch)  # (T, B, ...)

                def _loss_fn(params):
                    loss, aux = jax.vmap(agent_loss, in_axes=(P_AXIS, P_AXIS, 0, 0, None))(
                        params, train_state.target_network_params, train_state.rbar, jnp.arange(N), batch
                    )
                    return loss.sum(), aux

                (_, aux), grads = jax.value_and_grad(_loss_fn, has_aux=True)(train_state.params)
                train_state = train_state.apply_gradients(grads=grads)
                train_state = train_state.replace(
                    grad_steps=train_state.grad_steps + 1,
                    rbar=train_state.rbar + center_lr * aux[-1],
                )
                return (train_state, rng), jax.tree.map(lambda x: x.mean(), aux[:-1])

            rng, _rng = jax.random.split(rng)
            is_learn_time = buffer.can_sample(buffer_state) & (train_state.timesteps > config["LEARNING_STARTS"])
            zeros = tuple(jnp.zeros(config["NUM_EPOCHS"]) for _ in range(6))
            (train_state, rng), aux = jax.lax.cond(
                is_learn_time,
                lambda ts, k: jax.lax.scan(_learn_phase, (ts, k), None, config["NUM_EPOCHS"]),
                lambda ts, k: ((ts, k), zeros),
                train_state,
                _rng,
            )
            v_loss, m_loss, acc_own, acc_mate, w_mean, over = aux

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
                "loss": v_loss.mean(),
                "model_loss": m_loss.mean(),
                "model_acc_own": acc_own.mean(),
                "model_acc_mate": acc_mate.mean(),
                "qvals": w_mean.mean(),
                "next_minus_current": over.mean(),
                "candidates": n_ok.mean(),
                "hit_rate_follower": hits[:, 1:].mean(),
                "trust_follower": train_state.trust[1:].mean(),
                "rbar": train_state.rbar.mean(),
                "eps": eps_scheduler(train_state.n_updates),
            }
            metrics.update(jax.tree.map(lambda x: x.mean(), infos))

            test_every = max(1, int(config["NUM_UPDATES"] * config["TEST_INTERVAL"]))
            if config.get("TEST_DURING_TRAINING", True):
                rng, _rng = jax.random.split(rng)
                test_state = jax.lax.cond(
                    train_state.n_updates % test_every == 0,
                    lambda _: get_greedy_metrics(_rng, train_state),
                    lambda _: test_state,
                    operand=None,
                )
                metrics.update({"test_" + k: v for k, v in test_state.items()})

            def callback(metrics, original_seed):
                metrics = {k: np.asarray(v) for k, v in metrics.items()}
                if config["WANDB_MODE"] != "disabled":
                    log = dict(metrics)
                    if config.get("WANDB_LOG_ALL_SEEDS", False):
                        log.update({f"rng{int(original_seed)}/{k}": v for k, v in metrics.items()})
                    if checkpointing.should_log(log):
                        wandb.log(log)
                if int(metrics["update_steps"]) % test_every == 0:
                    row = {"seed": int(original_seed), **{k: float(v) for k, v in metrics.items()}}
                    if config.get("PRINT_PROGRESS", True):
                        print(
                            "[atfq] seed {seed} step {env_step:.0f} test_return {r:.2f} captures {c:.1f} "
                            "sole {s:.1f} loss {loss:.4f} rbar {rbar:.3f} W {qvals:.2f} next-W {next_minus_current:.3f} "
                            "acc own {model_acc_own:.2f} mate {model_acc_mate:.2f} cand {candidates:.1f} "
                            "hit {hit_rate_follower:.2f} trust {trust_follower:.2f} eps {eps:.2f}".format(
                                r=row.get("test_returned_episode_returns", float("nan")),
                                c=row.get("test_captures", float("nan")),
                                s=row.get("test_sole_hunts", float("nan")),
                                **row,
                            ),
                            flush=True,
                        )
                    if config.get("LOG_JSONL"):
                        with open(config["LOG_JSONL"], "a") as f:
                            f.write(json.dumps(row) + "\n")

            jax.debug.callback(callback, metrics, original_seed)
            return (train_state, buffer_state, test_state, rng), None

        def get_greedy_metrics(rng, train_state):
            if not config.get("TEST_DURING_TRAINING", True):
                return None

            def _greedy_env_step(step_state, unused):
                env_state, last_obs, rng = step_state
                rng, key_s = jax.random.split(rng)
                pos = decode(last_obs[env.agents[0]])
                q_vals, _, _ = policy(train_state.params, pos, train_state.trust)
                actions = unbatchify(jnp.argmax(q_vals, axis=-1))
                obs, env_state, rewards, dones, infos = test_env.batch_step(key_s, env_state, actions)
                return (env_state, obs, rng), infos

            rng, _rng = jax.random.split(rng)
            init_obs, env_state = test_env.batch_reset(_rng)
            rng, _rng = jax.random.split(rng)
            _, infos = jax.lax.scan(
                _greedy_env_step, (env_state, init_obs, _rng), None, config["TEST_NUM_STEPS"]
            )
            return jax.tree.map(
                lambda x: jnp.nanmean(jnp.where(infos["returned_episode"], x, jnp.nan)), infos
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


def env_from_config(config):
    kwargs = dict(config["ENV_KWARGS"])
    cls = ModifiedPredatorPreyD if config.get("MPP_D", False) else ModifiedPredatorPrey
    assert config["ENV_NAME"] == "ModifiedPredatorPrey", "atfq_ff.py is written for ModifiedPredatorPrey."
    env_name = config["ENV_NAME"] + ("D" if config.get("MPP_D", False) else "")
    return LogWrapper(cls(**kwargs)), env_name


def single_run(config):
    config = {**config, **config["alg"]}
    print("Config:\n", OmegaConf.to_yaml(config))

    alg_name = config.get("ALG_NAME", "atfq_ff") + param_sharing.tag(config)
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

    rngs = jax.random.split(jax.random.PRNGKey(config["SEED"]), config["NUM_SEEDS"])
    runner_state = checkpointing.train(config, make_train(config, env), rngs, ckpt_dir)

    if config.get("SAVE_PATH", None) is not None:
        from jaxmarl.wrappers.baselines import save_params

        save_dir = os.path.join(config["SAVE_PATH"], env_name)
        os.makedirs(save_dir, exist_ok=True)
        OmegaConf.save(config, os.path.join(save_dir, f"{alg_name}_{env_name}_seed{config['SEED']}_config.yaml"))
        for i in range(len(rngs)):
            params = jax.tree.map(lambda x: x[i], runner_state[0].params)
            save_params(params, os.path.join(save_dir, f"{alg_name}_{env_name}_seed{config['SEED']}_vmap{i}.safetensors"))


@hydra.main(version_base=None, config_path="./config", config_name="config")
def main(config):
    config = OmegaConf.to_container(config)
    single_run(config)


if __name__ == "__main__":
    main()
