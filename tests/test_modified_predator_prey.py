"""Tests for the port of QTRAN's modified predator-prey (env "ModifiedPredatorPrey")."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmarl import make
from jaxmarl.environments.modified_predator_prey.modified_predator_prey import (
    DOWN,
    LEFT,
    RIGHT,
    STAY,
    UP,
    State,
    _MOVES,
)
from jaxmarl.wrappers.baselines import CTRolloutManager


def _state(pos, step=0):
    return State(
        done=jnp.array(False),
        step=jnp.array(step, jnp.int32),
        pos=jnp.array(pos, jnp.int32),
        ep_captures=jnp.array(0.0, jnp.float32),
        ep_sole_hunts=jnp.array(0.0, jnp.float32),
    )


def _step(env, state, acts, key=0):
    actions = {a: jnp.array(u) for a, u in zip(env.agents, acts)}
    return env.step_env(jax.random.PRNGKey(key), state, actions)


def _qtran_moves(pos, acts, size):
    """Direct transcription of QTRAN's recursive ``World.single_agent_step``."""
    pos = [tuple(p) for p in pos]
    done = [False] * len(pos)
    waiting = [False] * len(pos)
    moves = np.asarray(_MOVES)

    def occupant(cell):
        for j, p in enumerate(pos):
            if p == cell:
                return j
        return None

    def step(i):
        if done[i] or waiting[i]:
            return
        if acts[i] == STAY:
            done[i] = True
            return
        t = (pos[i][0] + moves[acts[i]][0], pos[i][1] + moves[acts[i]][1])
        inside = 0 <= t[0] < size and 0 <= t[1] < size
        o = occupant(t) if inside else None
        if o is not None:
            waiting[i] = True
            step(o)
            waiting[i] = False
            o = occupant(t)
        if inside and o is None:
            pos[i] = t
        done[i] = True

    for i in range(len(pos)):
        step(i)
    return np.array(pos)


def test_registered_and_spaces():
    env = make("ModifiedPredatorPrey")
    assert env.num_agents == 2 and env.n_prey == 1 and env.map_size == 5
    obs, state = env.reset(jax.random.PRNGKey(0))
    assert obs[env.agents[0]].shape == (4,)
    assert env.action_space(env.agents[0]).n == 5
    # distinct cells
    assert len({tuple(p) for p in np.asarray(state.pos)}) == 3
    env_s = make("ModifiedPredatorPrey", obs_type="state", n_predators=4, n_prey=2, map_size=7)
    obs, _ = env_s.reset(jax.random.PRNGKey(0))
    assert obs[env_s.agents[0]].shape == (12,)
    assert np.array_equal(obs[env_s.agents[0]], obs[env_s.agents[3]])


def test_capture_pays_and_respawns():
    env = make("ModifiedPredatorPrey", penalty=0.5)
    # prey in the corner, both neighbours held by staying predators: it cannot move
    s = _state([[0, 1], [1, 0], [0, 0]])
    for key in range(5):
        _, s2, rew, dones, info = _step(env, s, [STAY, STAY], key)
        assert float(rew[env.agents[0]]) == 1.0
        assert float(rew[env.agents[1]]) == 1.0
        assert int(info["captures"][0]) == 1
        prey = tuple(np.asarray(s2.pos[2]))
        assert prey not in {(0, 1), (1, 0), (0, 0)}
        assert np.array_equal(np.asarray(s2.pos[:2]), [[0, 1], [1, 0]])
        assert not bool(dones["__all__"])


def test_capture_without_respawn_pays_every_step():
    env = make("ModifiedPredatorPrey", penalty=0.5, respawn_on_capture=False)
    # cornered prey that cannot move: kept surrounded, it pays +1 on every step
    s = _state([[0, 1], [1, 0], [0, 0]])
    for key in range(3):
        _, s, rew, _, info = _step(env, s, [STAY, STAY], key)
        assert float(rew[env.agents[0]]) == 1.0
        assert np.array_equal(np.asarray(s.pos), [[0, 1], [1, 0], [0, 0]])
    assert int(info["captures"][0]) == 3


def test_sole_hunt_is_punished():
    env = make("ModifiedPredatorPrey", penalty=0.3)
    # wherever the prey goes it ends next to exactly one predator
    s = _state([[0, 1], [1, 1], [0, 0]])
    for key in range(10):
        _, s2, rew, _, info = _step(env, s, [STAY, STAY], key)
        assert np.isclose(float(rew[env.agents[0]]), -0.3)
        assert int(info["sole_hunts"][0]) == 1
        assert int(info["captures"][0]) == 0


@pytest.mark.parametrize(
    "pos, acts, expected",
    [
        # a predator behind another that moves the same way follows it
        ([[2, 1], [2, 2], [4, 4]], [RIGHT, RIGHT, STAY], [[2, 2], [2, 3], [4, 4]]),
        # ... even when it comes first (the occupant moves first)
        ([[2, 2], [2, 3], [4, 4]], [RIGHT, RIGHT, STAY], [[2, 3], [2, 4], [4, 4]]),
        # swaps are blocked
        ([[2, 2], [2, 3], [4, 4]], [RIGHT, LEFT, STAY], [[2, 2], [2, 3], [4, 4]]),
        # walls block
        ([[0, 0], [4, 4], [2, 2]], [UP, DOWN, STAY], [[0, 0], [4, 4], [2, 2]]),
        # the earlier entity wins a contested free cell
        ([[1, 2], [3, 2], [0, 0]], [DOWN, UP, STAY], [[2, 2], [3, 2], [0, 0]]),
        # A waits for B to leave X; the later prey wanting X too loses
        ([[2, 1], [2, 2], [1, 2]], [RIGHT, RIGHT, DOWN], [[2, 2], [2, 3], [1, 2]]),
    ],
)
def test_move_resolution(pos, acts, expected):
    env = make("ModifiedPredatorPrey")
    out = env._move_all(jnp.array(pos, jnp.int32), jnp.array(acts, jnp.int32))
    assert np.array_equal(np.asarray(out), expected)
    assert np.array_equal(_qtran_moves(pos, acts, 5), expected)


def test_moves_match_qtran_on_random_configurations():
    rng = np.random.default_rng(0)
    env = make("ModifiedPredatorPrey", n_predators=4, n_prey=2, map_size=4)
    move = jax.jit(env._move_all)
    for _ in range(300):
        cells = rng.choice(16, size=6, replace=False)
        pos = np.stack([cells // 4, cells % 4], -1)
        acts = rng.integers(0, 5, size=6)
        out = np.asarray(move(jnp.array(pos, jnp.int32), jnp.array(acts, jnp.int32)))
        assert np.array_equal(out, _qtran_moves(pos, acts, 4)), (pos, acts)
        assert len({tuple(p) for p in out}) == 6


def test_rollout_reward_and_episode_limit():
    env = make("ModifiedPredatorPrey", penalty=1.0, n_predators=3, n_prey=2, map_size=6)

    def body(carry, key):
        state = carry
        k_act, k_step = jax.random.split(key)
        acts = jax.random.randint(k_act, (env.num_agents,), 0, 5)
        actions = {a: acts[i] for i, a in enumerate(env.agents)}
        _, state, rew, dones, info = env.step(k_step, state, actions)
        return state, (rew[env.agents[0]], dones["__all__"], info["captures"][0], info["sole_hunts"][0])

    _, state = env.reset(jax.random.PRNGKey(1))
    keys = jax.random.split(jax.random.PRNGKey(2), 250)
    _, (rew, done, caps, sole) = jax.jit(lambda s: jax.lax.scan(body, s, keys))(state)
    rew, done = np.asarray(rew), np.asarray(done)
    # infos hold episode totals so far; per-step counts are their increments
    def per_step(x):
        x = np.asarray(x)
        prev = np.concatenate([[0.0], x[:-1]])
        prev[1:][done[:-1]] = 0.0  # a new episode starts after each done
        return x - prev
    assert np.allclose(rew, per_step(caps) - 1.0 * per_step(sole))
    # at the last step of an episode they are its totals
    assert np.isclose(np.asarray(caps)[99], per_step(caps)[:100].sum())
    # episodes last exactly episode_limit steps
    assert np.array_equal(np.nonzero(done)[0], [99, 199])


def test_obs_values():
    env = make("ModifiedPredatorPrey")
    s = _state([[0, 1], [4, 3], [2, 2]])
    obs = env.get_obs(s)
    np.testing.assert_allclose(obs["agent_0"], [-0.5, -0.3, 0.4, 0.2])
    np.testing.assert_allclose(obs["agent_1"], [0.3, 0.1, -0.4, -0.2])


def test_ct_rollout_manager_shared_reward():
    env = make("ModifiedPredatorPrey")
    wrapped = CTRolloutManager(env, batch_size=4)
    obs, state = wrapped.batch_reset(jax.random.PRNGKey(0))
    # obs + one-hot agent id appended by the wrapper
    assert obs["agent_0"].shape[-1] == 4 + 2
    acts = {a: jnp.zeros((4,), jnp.int32) for a in env.agents}
    _, _, rew, _, _ = wrapped.batch_step(jax.random.PRNGKey(1), state, acts)
    assert np.array_equal(np.asarray(wrapped.global_reward(rew)), np.asarray(rew["agent_0"]))
