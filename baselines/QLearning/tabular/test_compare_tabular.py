"""Checks for tabular updates and the paired experiment design."""

import unittest

import numpy as np

from compare_tabular import PROTOCOLS, metrics, parse, run
from run_oodq import matrix
from tabular_baselines import HystereticQL, MatrixBQL


class BaselineTests(unittest.TestCase):
    def test_hysteretic_switches_on_td_error_not_reward(self):
        model = HystereticQL(2, 2, replicas=2, gamma=0.5)
        model.q[:, 0, 0] = [1.0, 4.0]
        model.q[:, 1, 1] = 8
        # First reward negative but delta positive (-1+4-1). Second
        # reward positive but terminal delta negative (+2-4).
        model.update(0, 0, [-1, 2], [1, -1], [False, True])
        np.testing.assert_allclose(model.q[:, 0, 0], [1.2, 3.98])
        np.testing.assert_array_equal(model.q[:, 1, 1], [8, 8])

    def test_bql_uses_means_and_never_decreases(self):
        model = MatrixBQL(2, replicas=2, blocks=2, rng=np.random.default_rng(0))
        action = np.array([[0, 0, 1], [1, 1, 0]])
        model.update(action, [[10, -2, -4], [1, 3, 4]])
        np.testing.assert_array_equal(model.q[:, 0], [[4, 0], [4, 2]])
        model.update(action, np.full_like(action, -10))
        np.testing.assert_array_equal(model.q[:, 0], [[4, 0], [4, 2]])

    def test_bql_replay_draws_old_buffers_per_agent(self):
        class Draws:
            def integers(self, high, size):
                self.request = (high, size)
                return np.zeros(size, int) if high == 1 else np.array([[0], [1]])

        rng = Draws()
        model = MatrixBQL(1, replicas=2, blocks=2, rng=rng, draws=1)
        acts = np.zeros((2, 2), int)
        model.update(acts, [[1, 1], [2, 2]])
        model.update(acts, [[7, 7], [8, 8]])
        self.assertEqual(rng.request, (2, (2, 1)))
        np.testing.assert_array_equal(model.q[:, 0, 0], [1, 8])

    def test_support_and_exhaustive_max(self):
        model = MatrixBQL(2, replicas=1, blocks=2, rng=None, draws=0, min_count=2)
        model.update([[0, 0, 1]], [[7, 3, 20]])
        model.update([[1, 1, 0]], [[1, 3, -2]])
        np.testing.assert_array_equal(model.q[0, 0], [5, 2])

    def test_paired_reduction_to_iql(self):
        cfg = parse(
            [
                "--seeds",
                "10",
                "--blocks",
                "12",
                "--window",
                "16",
                "--negative-lr",
                "0.1",
            ]
        )
        cells = [[[8], [-4]], [[-4], [2]]]
        for protocol in PROTOCOLS:
            for task in ("coordination", "lottery"):
                iql = run(cfg, task, cells, protocol, "iql")
                hql = run(cfg, task, cells, protocol, "hql")
                np.testing.assert_array_equal(iql, hql)

    def test_step_reproduces_existing_runner(self):
        cfg = parse(["--seeds", "16", "--blocks", "12", "--window", "32"])
        cfg.online_lr = cfg.lr
        cfg.alpha = 1.0
        cells = [[[8, 10], [-4]], [[-4], [2]]]
        for method, old_name in (
            ("iql", "online_iql"),
            ("oodq", "oodq"),
            ("cross_fit", "cross_fit"),
        ):
            old = matrix(cfg, cells, old_name, [cfg.seed, 0])
            actual = metrics(run(cfg, "coordination", cells, "step", method), 9)
            for key, values in old.items():
                np.testing.assert_array_equal(actual[key], values)


if __name__ == "__main__":
    unittest.main()
