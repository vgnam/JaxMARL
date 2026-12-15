"""Regression checks for HQL and OODQ. Run from the repository root."""

from pathlib import Path
import sys
import unittest

from hydra import compose, initialize_config_dir
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

QL = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(QL), str(QL.parents[1])]

import hql_rnn  # noqa: E402
import iql_rnn  # noqa: E402
import oodq_rnn  # noqa: E402
from tabular.oodq import OODQ  # noqa: E402


def preset(method, env="matrix"):
    with initialize_config_dir(version_base=None, config_dir=str(QL / "config")):
        cfg = compose(config_name="config", overrides=[f"+alg={method}_rnn_{env}"])
    config = OmegaConf.to_container(cfg, resolve=True)
    config.update(config.pop("alg"))
    return config


class WeightTests(unittest.TestCase):
    def test_order_after_wrap(self):
        dates = jnp.arange(20, 28)
        np.testing.assert_array_equal(
            oodq_rnn.age_bins(dates, 27, 8, 4), [3, 3, 2, 2, 1, 1, 0, 0]
        )
        np.testing.assert_array_equal(
            oodq_rnn.age_bins(jnp.arange(4), 3, 8, 4), [3, 2, 1, 0]
        )

    def test_empirical_equivalence(self):
        # Two features, multiple actions, shuffled replay columns, unequal counts.
        rng = np.random.default_rng(123)
        t, b, k = 9, 16, 4
        windows = rng.permutation(np.arange(b) % k)
        states = rng.integers(0, 6, (t, b))
        features = np.stack((states // 2, states % 2), -1)
        actions = rng.integers(0, 3, (t, b))
        y = rng.normal(size=(t, b)).astype(np.float32)
        for beta in (0.0, 0.8, 1.0):
            tab = OODQ(6, 3, windows=k, min_count=3, beta=beta, gamma=0)
            for win in reversed(range(k)):
                s, a, r = (x[:, windows == win].reshape(1, -1) for x in (states, actions, y))
                tab.observe(s, a, r, s, np.ones_like(s, bool))
            weights = np.asarray(oodq_rnn.replay_weights(
                *map(jnp.asarray, (y, features, actions, windows, np.ones_like(y, bool))),
                k, 3, beta
            ))
            for (s, a), target in np.ndenumerate(tab.targets()[0]):
                mask = (states == s) & (actions == a)
                if mask.any():
                    self.assertAlmostEqual(float(weights[mask].mean()), 1, places=5)
                    self.assertAlmostEqual(float((weights[mask] * y[mask]).mean()), target, places=5)

    def test_exclude_truncations_and_ignore_unsupported_max(self):
        target = jnp.array([[3., 3., 2., 1000.]])
        obs = jnp.zeros((1, 4, 2))
        actions = jnp.zeros((1, 4), dtype=jnp.int32)
        keep = jnp.array([[True, True, True, False]])
        w = oodq_rnn.replay_weights(target, obs, actions, jnp.array([1, 1, 0, 0]), keep, 2, 2, 0.8)
        np.testing.assert_allclose(w, [[1.4, 1.4, 0.2, 0.0]], atol=1e-6)

    def test_presets_and_validation(self):
        for env in ("matrix", "mpp", "lbf", "smax"):
            for method in ("hql", "oodq"):
                cfg = preset(method, env)
                self.assertFalse(cfg["PARAM_SHARING"])
                self.assertEqual(cfg["ALG_NAME"], f"{method}_rnn")
        with self.assertRaises(ValueError):
            hql_rnn.make_train(dict(preset("hql"), HQL_NEGATIVE_WEIGHT=1.1), None)
        with self.assertRaises(ValueError):
            oodq_rnn.make_train(dict(preset("oodq"), OODQ_WINDOWS=0), None)

    def test_neutral_settings_match_iql_after_ring_wrap(self):
        def fit(module, name):
            cfg = preset(name)
            cfg.update(NUM_ENVS=2, HIDDEN_SIZE=8, BUFFER_SIZE=8, BUFFER_BATCH_SIZE=2,
                       NUM_EPOCHS=1, LEARNING_STARTS=0, TEST_NUM_ENVS=4, TOTAL_TIMESTEPS=32,
                       TARGET_UPDATE_INTERVAL=2, HQL_NEGATIVE_WEIGHT=1.0, OODQ_WINDOWS=1,
                       OODQ_MIN_COUNT=1, RETURN_METRICS=True)
            env, _ = module.env_from_config(cfg)
            train = module.make_train(cfg, env)
            out = jax.jit(train)(jax.random.PRNGKey(42))
            self.assertGreater(int(out["runner_state"][0].grad_steps), 0)
            return out["runner_state"][0].params, out["metrics"]

        params, stats = fit(iql_rnn, "ql")
        for module, name in ((hql_rnn, "hql"), (oodq_rnn, "oodq")):
            actual, metrics = fit(module, name)
            np.testing.assert_allclose(metrics["loss"], stats["loss"], atol=1e-5)
            np.testing.assert_array_equal(metrics["td_reweighted_fraction"], 0.0)
            for p, q in zip(jax.tree.leaves(params), jax.tree.leaves(actual)):
                np.testing.assert_allclose(p, q, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
