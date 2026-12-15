"""Unit and protocol checks. Run python -m unittest discover -s baselines/QLearning/tabular."""

from collections import Counter
from types import SimpleNamespace
import unittest

import numpy as np

from oodq import OODQ
from run_oodq import matrix, probes


def terminal_window(agent, actions, rewards):
    actions = np.asarray(actions, dtype=int)
    zeros = np.zeros_like(actions)
    agent.observe(zeros, actions, rewards, zeros - 1, np.ones_like(actions, dtype=bool))


class BackupTests(unittest.TestCase):
    def test_cooperation_example(self):
        agent = OODQ(1, 2, min_count=5, beta=0.8)
        for m in [6, 1, 2, 1]:
            terminal_window(agent, [[0] * 10 + [1] * 10],
                            [[8] * m + [-4] * (10 - m) + [-4] * m + [2] * (10 - m)])
        np.testing.assert_allclose(agent.targets()[0, 0], [2, 1.4])
        agent.beta = 0
        np.testing.assert_allclose(agent.targets()[0, 0], [-2.8, 1.4])
        agent.correct = False
        np.testing.assert_allclose(agent.targets()[0, 0], [-1, 0.5])

    def test_conditional_ratio_equivalence_and_rebootstrap(self):
        agent = OODQ(3, 2, min_count=2, beta=0.7, gamma=0.5)
        # Unequal sample counts. Each tuple is (reward, next state, terminal).
        x, y, z = (2, 1, False), (3, 2, False), (9, -1, True)
        windows = [[x, x, z, y], [x, y, y], [y, x]]
        for window in windows:
            r, sp, done = np.array(window).T
            zeros = np.zeros((1, len(r)), dtype=int)
            agent.observe(zeros, zeros, r[None], sp[None], done[None])

        def distribution(samples):
            return {k: n / len(samples) for k, n in Counter(samples).items()}

        replay = sum(windows, [])
        pooled = distribution(replay)
        for value in [0.0, 40.0]:
            agent.q[0, 2, 1] = value
            def g(outcome):
                r, sp, done = outcome
                return r if done else r + agent.gamma * agent.q[0, sp].max()

            best = distribution(max(windows, key=lambda w: np.mean([g(v) for v in w])))
            recent = distribution(windows[-1])
            def ratio(k):
                return (0.3 * recent.get(k, 0) + 0.7 * best.get(k, 0)) / pooled[k]

            self.assertAlmostEqual(np.mean([ratio(v) for v in replay]), 1.0)
            expected = np.mean([ratio(v) * g(v) for v in replay])
            self.assertAlmostEqual(agent.targets()[0, 0, 0], expected)

    def test_support_fallback_replica_isolation_and_eviction(self):
        agent = OODQ(1, 2, replicas=2, windows=2, min_count=2, beta=0.5, alpha=0.5)
        agent.q[:, 0, 1] = 8
        terminal_window(agent, [[0, 0], [0, 0]], [[4, 4], [-7, -7]])
        np.testing.assert_allclose(agent.backup()[:, 0], [[2, 8], [-3.5, 8]])
        terminal_window(agent, [[0], [0]], [[100], [-1]])
        # Latest unsupported: use pooled for the base, only the first window for optimism.
        np.testing.assert_allclose(agent.targets()[:, 0, 0], [20, -6])
        terminal_window(agent, [[0], [0]], [[-2], [1]])
        # After eviction no eligible window remains. Both estimates fall back to pooled.
        np.testing.assert_allclose(agent.targets()[:, 0, 0], [49, 0])

    def test_select_and_evaluate_on_disjoint_halves(self):
        agent = OODQ(1, 1, cross_fit=True, beta=1, min_count=2)
        terminal_window(agent, [[0, 0]], [[8, -4]])
        terminal_window(agent, [[0, 0]], [[0, 3]])
        # First half chooses window 1, second half chooses window 2.
        self.assertAlmostEqual(agent.targets().item(), (-4 + 0) / 2)

    def test_invalid_input_does_not_erase_replay(self):
        agent = OODQ(1, 1, windows=1, min_count=1)
        terminal_window(agent, [[0]], [[3]])
        with self.assertRaises(ValueError):
            terminal_window(agent, [[1]], [[8]])
        self.assertEqual(agent.targets().item(), 3)
        with self.assertRaises(ValueError):
            OODQ(1, 2, beta=1.1)

    def test_paired_streams_and_beta_zero(self):
        cfg = SimpleNamespace(seeds=8, window=16, windows=4, min_count=2, blocks=8,
                              alpha=1.0, online_lr=0.1, beta=0.0, seed=7)
        cells = [[[8], [-4]], [[-4], [2]]]
        for experiment in (lambda m: matrix(cfg, cells, m, 7), lambda m: probes(cfg, m)):
            for left, right in (("oodq", "recent"), ("optimism_only", "replay_iql")):
                a, b = experiment(left), experiment(right)
                for k in a:
                    np.testing.assert_array_equal(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
