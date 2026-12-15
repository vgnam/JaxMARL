"""Run from the checkout root with python baselines/QLearning/scripts/check_bql_ma2ql.py."""

import sys
import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

QL = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(QL), str(QL.parents[1])]

import bql_rnn  # noqa: E402
import checkpointing  # noqa: E402
import independent_rnn as local  # noqa: E402
import ma2ql_rnn  # noqa: E402


def config(**overrides):
    return dict({
        "GAMMA": 0.5, "NUM_STEPS": 3, "NUM_EPOCHS": 1, "PARAM_SHARING": False,
        "TAU": 1.0, "TARGET_UPDATE_INTERVAL": 2, "MA2QL_TURN_STEPS": 2,
        "BQL_LAMBDA": 0.1, "BQL_TAU": 0.25,
    }, **overrides)


def table(params, hidden, obs, resets):
    return hidden, params["values"][obs]


def inputs():
    # Two agents, three observations, one trajectory. Action 1 at s1 is
    # unavailable and the second transition leads to an auto-reset.
    def both(x):
        return jnp.stack([x, x])

    return local.Batch(
        jnp.zeros((2, 1, 1)), both(jnp.arange(3)[:, None]),
        both(jnp.array([[False], [False], [True]])),
        jnp.zeros((2, 3, 1), dtype=jnp.int32),
        both(jnp.array([[1.0], [-1.0], [0.0]])),
        both(jnp.array([[[1, 1]], [[1, 0]], [[1, 1]]])),
    )


def initial(_key):
    return {"values": jnp.tile(jnp.array([[0., 0.], [2., 30.], [50., 50.]]), (2, 1, 1))}


class UpdateTests(unittest.TestCase):
    def assert_tree_equal(self, x, y):
        self.assertEqual(jax.tree.structure(x), jax.tree.structure(y))
        for left, right in zip(jax.tree.leaves(x), jax.tree.leaves(y)):
            np.testing.assert_array_equal(left, right)

    def test_bql_equations_and_target_order(self):
        learner = bql_rnn.BQL(config())
        state = learner.create(table, initial, jax.random.PRNGKey(0), optax.sgd(0.1))
        target = state.agents.target["values"].at[:, 0, 0].set(1.).at[:, 1, 0].set(0.)
        state = state.replace(agents=state.agents.replace(target={"values": target}))
        updated, _ = jax.jit(learner.step)(state, *inputs())
        # Eq. 9 targets 1 + .5 * 2 and -1. Eq. 10 uses the old lagged
        # values (1, 0), with downward learning scaled by lambda.
        a = updated.agents
        expected, q = a.expected.params["values"], a.q.params["values"]
        np.testing.assert_allclose(expected[0, :2, 0], [0.2, 1.7], atol=1e-6)
        np.testing.assert_allclose(q[0, :2, 0], [0.1, 1.98], atol=1e-6)
        np.testing.assert_allclose(a.target["values"], 0.75 * target + 0.25 * expected)
        np.testing.assert_array_equal(q[:, :, 1], initial(None)["values"][:, :, 1])
        with tempfile.TemporaryDirectory() as path:
            checkpointing._save_state(path, updated, 1)
            restored, _ = checkpointing._load_state(path, updated)
            self.assert_tree_equal(restored, updated)

    def test_alternation_freezes_optimizer_and_resumes(self):
        learner = ma2ql_rnn.MA2QL(config(), 2)
        self.assertEqual(learner.epochs, 2)
        state = learner.create(table, initial, jax.random.PRNGKey(0), optax.adam(0.01))
        step = jax.jit(learner.step)
        for t, active in enumerate((0, 0, 1, 1, 0)):
            before = state
            state, _ = step(state, *inputs())
            frozen = 1 - active
            self.assert_tree_equal(
                jax.tree.map(lambda x: x[frozen], before.agents),
                jax.tree.map(lambda x: x[frozen], state.agents),
            )
            a = state.agents
            self.assertFalse(np.array_equal(
                a.q.params["values"][active], before.agents.q.params["values"][active]
            ))
            expected = a.q.params if int(a.q.step[active]) % 2 == 0 else before.agents.target
            np.testing.assert_array_equal(a.target["values"][active], expected["values"][active])
            if t == 2:
                with tempfile.TemporaryDirectory() as path:
                    checkpointing._save_state(path, state, 3)
                    restored, count = checkpointing._load_state(path, state)
                    self.assertEqual(count, 3)
                    self.assert_tree_equal(step(state, *inputs()), step(restored, *inputs()))
                    state = restored
        np.testing.assert_array_equal(state.agents.q.step, [3, 2])

    def test_config_and_guards(self):
        with initialize_config_dir(version_base=None, config_dir=str(QL / "config")):
            for env in ("lbf", "mpp", "smax", "staghunt"):
                base = compose(config_name="config", overrides=[f"+alg=ql_rnn_{env}"])
                for name in ("bql_rnn", "ma2ql_rnn"):
                    result = compose(config_name="config", overrides=[f"+alg={name}_{env}"])
                    self.assertFalse(result.PARAM_SHARING)
                    self.assertEqual(result.alg.ALG_NAME, name)
                    for key, value in OmegaConf.to_container(base.alg).items():
                        self.assertEqual(result.alg[key], value)
        with self.assertRaises(ValueError):
            ma2ql_rnn.MA2QL(config(PARAM_SHARING=True), 2)
        with self.assertRaises(ValueError):
            bql_rnn.BQL(config(PARAM_SHARING=True))
        with self.assertRaises(ValueError):
            bql_rnn.BQL(config(BQL_LAMBDA=-1))
        with self.assertRaises(ValueError):
            ma2ql_rnn.MA2QL(config(MA2QL_TURN_STEPS=0), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
