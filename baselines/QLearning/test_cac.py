"""Regression tests for copula evidence, filtering chronology and decentralized replay."""

from pathlib import Path
import unittest

import jax
import jax.numpy as jnp
import numpy as np
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from cac_model import CACNetwork, binary_log_mass, continuous_log_terms, initial_memory
from cac_rnn import make_train
from iql_rnn import env_from_config


class CACTests(unittest.TestCase):
    def test_binary_rectangle_mass(self):
        cells = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        rho = jnp.array([-0.9, 0.0, 0.9])
        logits = jnp.broadcast_to(jnp.array([-0.75, 1.25]), (4, 2))
        mass = jnp.exp(binary_log_mass(cells, logits, rho))
        np.testing.assert_allclose(mass.sum(0), 1, atol=1e-6)
        np.testing.assert_allclose(mass[2:].sum(0), jax.nn.sigmoid(-0.75), atol=1e-6)
        np.testing.assert_allclose(
            mass[[1, 3], :].sum(0), jax.nn.sigmoid(1.25), atol=1e-6
        )
        self.assertLess(float(mass[3, 0]), float(mass[3, 2]))

    def test_continuous_evidence(self):
        outcomes = jnp.array([[1.0, 1.0], [1.0, -1.0]])
        _, logp = continuous_log_terms(
            outcomes, jnp.zeros((2, 4)), jnp.array([-0.8, 0.8])
        )
        np.testing.assert_array_equal(logp.argmax(-1), [1, 0])
        cov = jnp.array([[[1.0, 0.8], [0.8, 1.0]], [[1.0, -0.8], [-0.8, 1.0]]])
        _, matrix = continuous_log_terms(
            outcomes, jnp.zeros((2, 4)), jnp.linalg.cholesky(cov)
        )
        np.testing.assert_allclose(matrix, logp[:, ::-1], atol=1e-5)

    def test_filter_resets_and_no_future_evidence_in_q(self):
        model = CACNetwork(2, 8, 2, "continuous", 3)
        mem = initial_memory(2, 8, 2, 2)
        args = (mem, jnp.ones((2, 4)), jnp.ones(2, int), jnp.zeros(2))
        done = jnp.array([False, True])
        outcomes = jnp.ones((2, 3))
        p = model.init(jax.random.PRNGKey(7), *args, outcomes, done)
        following, (q, nll, _, _) = model.apply(p, *args, outcomes, done)
        other, (same_q, *_) = model.apply(p, *args, outcomes.at[:, 0].set(-2), done)
        np.testing.assert_array_equal(q, same_q)
        self.assertFalse(np.allclose(following.belief[0], other.belief[0]))
        np.testing.assert_allclose(following.belief.sum(-1), 1.0, atol=1e-6)
        np.testing.assert_array_equal(following.belief[1], mem.belief[1])
        np.testing.assert_array_equal(following.hidden[1], mem.hidden[1])
        self.assertEqual(float(nll[1]), 0.0)

        def actor_value(belief):
            return model.apply(
                p, mem._replace(belief=belief), args[1], method=model.decide
            )[1].sum()

        np.testing.assert_array_equal(jax.grad(actor_value)(mem.belief), 0.0)
        grads = jax.grad(
            lambda params: model.apply(params, *args, outcomes, done)[1][0].sum()
        )(p)
        np.testing.assert_array_equal(grads["params"]["dependence"], 0.0)

    def test_training_smoke(self):
        config_dir = str(Path(__file__).resolve().parent / "config")
        for task in ("mpe", "mpp"):
            with (
                self.subTest(task=task),
                initialize_config_dir(config_dir=config_dir, version_base=None),
            ):
                cfg = OmegaConf.to_container(
                    compose(config_name="config", overrides=["+alg=cac_rnn_" + task])
                )
                cfg.update(cfg.pop("alg"))
                cfg.update(
                    NUM_ENVS=2,
                    NUM_STEPS=3,
                    BUFFER_SIZE=4,
                    BUFFER_BATCH_SIZE=2,
                    NUM_EPOCHS=1,
                    HIDDEN_SIZE=8,
                    TOTAL_TIMESTEPS=18,
                    LEARNING_STARTS=0,
                    TEST_NUM_ENVS=1,
                    TEST_NUM_STEPS=3,
                    TEST_INTERVAL=1.0 / 3,
                    PARAM_SHARING=False,
                )
                cfg["ENV_KWARGS"]["max_steps" if task == "mpe" else "episode_limit"] = 3
                env, _ = env_from_config(cfg)
                train = make_train(cfg, env)
                result = jax.jit(train)(jax.random.PRNGKey(23))
                state, _, index, _ = result["runner_state"]
                self.assertEqual(int(index), 3)
                self.assertEqual(state.step.shape, (len(env.agents),))
                np.testing.assert_array_equal(state.step, np.full(len(env.agents), 3))
                for key in ("td_loss", "context_nll", "test_returned_episode_returns"):
                    self.assertTrue(np.isfinite(result["metrics"][key]).all(), key)
                self.assertGreater(
                    float(jnp.abs(result["metrics"]["context_nll"]).sum()), 0.0
                )
                rho = state.params["params"]["dependence"]
                self.assertFalse(np.array_equal(rho[0], rho[1]))
                self.assertTrue(
                    all(np.isfinite(v).all() for v in jax.tree.leaves(state.params))
                )

    def test_detached_context_leaves_trunk(self):
        model = CACNetwork(2, 8, 2, "binary", detach=True)
        mem = initial_memory(2, 8, 2, 2)
        args = (mem, jnp.ones((2, 4)), jnp.ones(2, int), jnp.zeros(2))
        outcomes, done = jnp.ones((2, 2)), jnp.zeros(2, bool)
        p = model.init(jax.random.PRNGKey(3), *args, outcomes, done)
        grads = jax.grad(
            lambda params: model.apply(params, *args, outcomes, done)[1][1].sum()
        )(p)["params"]
        for name in ("gru", "encoder", "value", "value_hidden"):
            for leaf in jax.tree.leaves(grads[name]):
                np.testing.assert_array_equal(leaf, 0.0)
        self.assertGreater(
            sum(float(jnp.abs(g).sum()) for g in jax.tree.leaves(grads["margins"])), 0.0
        )

    def test_shared_training_smoke(self):
        config_dir = str(Path(__file__).resolve().parent / "config")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = OmegaConf.to_container(
                compose(config_name="config", overrides=["+alg=cac_rnn_lbf"])
            )
        cfg.update(cfg.pop("alg"))
        cfg.update(
            NUM_ENVS=2, NUM_STEPS=3, BUFFER_SIZE=4, BUFFER_BATCH_SIZE=2, NUM_EPOCHS=2,
            HIDDEN_SIZE=8, TOTAL_TIMESTEPS=18, LEARNING_STARTS=0, TEST_NUM_ENVS=1,
            TEST_NUM_STEPS=3, TEST_INTERVAL=1.0 / 3, EPS_DECAY_STEPS=None,
            PARAM_SHARING=True, CAC_DOUBLE_Q=True, CAC_CONTEXT_BALANCE=True,
            CAC_CONTEXT_WEIGHT=1.0,
        )
        cfg["ENV_KWARGS"]["max_episode_steps"] = 3
        env, _ = env_from_config(cfg)
        result = jax.jit(make_train(cfg, env))(jax.random.PRNGKey(5))
        state, _, index, _ = result["runner_state"]
        self.assertEqual(int(index), 3)
        self.assertEqual(int(state.step), 6)  # one shared optimizer: 2 epochs x 3 updates
        # one parameter set, not one per agent
        self.assertEqual(
            state.params["params"]["dependence"].shape, (cfg["CAC_CONTEXTS"],)
        )
        for key in ("td_loss", "context_nll", "test_returned_episode_returns"):
            self.assertTrue(np.isfinite(result["metrics"][key]).all(), key)


if __name__ == "__main__":
    unittest.main()
