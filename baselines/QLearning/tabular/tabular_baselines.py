"""Independent tabular learners. The first array axis indexes local agents or runs."""

import numpy as np


class HystereticQL:
    """Matignon, Laurent & Le Fort-Piat (2007). Equal rates give ordinary IQL."""

    def __init__(
        self, states, actions, *, replicas=1, positive=0.1, negative=0.01, gamma=0.99
    ):
        if not (0 <= negative <= positive <= 1 and positive > 0 and 0 <= gamma <= 1):
            raise ValueError(
                "require 0 <= negative <= positive <= 1, positive > 0, gamma in [0, 1]"
            )
        self.q = np.zeros((replicas, states, actions))
        self.positive, self.negative, self.gamma = positive, negative, gamma
        self.rows = np.arange(replicas)

    def update(self, state, action, reward, next_state, terminal):
        """One transition per replica. Terminal states may use a sentinel next index."""
        idx = self.rows, state, action
        target = np.asarray(reward)
        if self.gamma:
            future = self.q[self.rows, np.where(terminal, 0, next_state)].max(axis=-1)
            target = target + self.gamma * np.where(terminal, 0, future)
        delta = target - self.q[idx]
        self.q[idx] += np.where(delta >= 0, self.positive, self.negative) * delta
        return self.q


class MatrixBQL:
    """BQL equations 7-8 for one-step games with a buffer per policy epoch.

    A terminal buffer's empirical conditional mean never needs re-bootstrapping,
    so store means rather than trajectories. With draws=0, sweep all buffers:
    by idempotence of max this only requires processing the new one.
    """

    def __init__(self, actions, *, replicas, blocks, rng, draws=16, min_count=1):
        if draws < 0 or min_count < 1 or blocks < 1:
            raise ValueError("invalid BQL replay configuration")
        self.q = np.zeros((replicas, 1, actions))
        self.draws, self.min_count = draws, min_count
        self.rng = rng
        self.history = np.empty((blocks, replicas, actions)) if draws else None
        self.size = 0

    def update(self, action, reward):
        """Each row contains a window of local actions and the corresponding rewards."""
        q = self.q[:, 0]
        counts = np.zeros_like(q, dtype=int)
        sums = np.zeros_like(q)
        rows = np.arange(len(q))[:, None]
        np.add.at(counts, (rows, action), 1)
        np.add.at(sums, (rows, action), reward)
        means = np.where(
            counts >= self.min_count, sums / np.maximum(1, counts), -np.inf
        )
        if self.draws:
            self.history[self.size] = means
            selected = self.rng.integers(self.size + 1, size=(len(q), self.draws))
            means = self.history[selected, rows].max(axis=1)
        self.size += 1
        np.maximum(q, means, out=q)
        return self.q
