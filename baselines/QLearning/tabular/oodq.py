"""Tabular Optimistic Off-Dynamics Q-learning, with independent vectorized replicas.

One local update consumes a time window of (state, own action, reward, next
state, terminal) observations. No teammate actions, policies or window labels
other than the local clock are used. Dense counts are intended for small MDPs.
"""

import numpy as np


class OODQ:
    """All arrays have an independent replica axis. Pass (replicas, time) windows.

    beta=0 and correct=False gives the pooled empirical IQL backup.
    beta=0 and correct=True uses recent dynamics. Optimism interpolates from
    that base to the best sufficiently supported window, separately per (s,a).
    """

    def __init__(self, states, actions, *, replicas=1, windows=16, min_count=5,
                 beta=0.8, correct=True, gamma=0.99, alpha=1.0, cross_fit=False):
        if min(states, actions, replicas, windows, min_count) < 1:
            raise ValueError("dimensions and min_count must be positive")
        if not (0 <= beta <= 1 and 0 <= gamma <= 1 and 0 < alpha <= 1):
            raise ValueError("invalid beta, gamma or alpha")
        self.beta, self.correct = beta, correct
        self.gamma, self.alpha = gamma, alpha
        self.min_count = min_count
        self.q = np.zeros((replicas, states, actions), dtype=float)
        shape = (windows, *self.q.shape)
        self.count = np.zeros(shape, dtype=np.int64)
        self.reward_sum = np.zeros(shape)
        self.next_count = np.zeros((*shape, states), dtype=np.int64)
        # Optional diagnostic. Store only one extra half, derive the rest by subtraction.
        self.half = None
        if cross_fit:
            self.half = tuple(np.zeros_like(x) for x in (self.count, self.reward_sum, self.next_count))
        self.cursor = 0

    def observe(self, state, action, reward, next_state, terminal):
        """Append one complete window to the ring. Terminal next states are ignored."""
        s, a, r, sp, done = map(np.asarray, (state, action, reward, next_state, terminal))
        n, states, actions = self.q.shape
        if s.ndim != 2 or s.shape[0] != n or not s.shape[1] or any(
            x.shape != s.shape for x in (a, r, sp, done)
        ):
            raise ValueError("expected equally shaped (replicas, time) arrays")
        if not all(np.issubdtype(x.dtype, np.integer) for x in (s, a, sp)):
            raise ValueError("state and action indices must be integers")
        done = done.astype(bool)
        if (np.any((s < 0) | (s >= states)) or np.any((a < 0) | (a >= actions))
                or np.any(~done & ((sp < 0) | (sp >= states))) or not np.isfinite(r).all()):
            raise ValueError("invalid local transition")
        k = self.cursor
        def accumulate(arrays, end):
            counts, rewards, transitions = (x[k] for x in arrays)
            for x in (counts, rewards, transitions):
                x.fill(0)
            index = (np.arange(n)[:, None], s[:, :end], a[:, :end])
            np.add.at(counts, index, 1)
            np.add.at(rewards, index, r[:, :end])
            live = ~done[:, :end]
            np.add.at(transitions, (*index, np.where(live, sp[:, :end], 0)), live)

        accumulate((self.count, self.reward_sum, self.next_count), s.shape[1])
        if self.half is not None:
            accumulate(self.half, s.shape[1] // 2)
        self.cursor = (k + 1) % len(self.count)

    def _totals(self, rewards, transitions):
        if not self.gamma:
            return rewards
        return rewards + self.gamma * np.einsum(
            "kbsan,bn->kbsa", transitions, self.q.max(axis=-1)
        )

    def _cross_fit(self, totals, eligible, pooled):
        """Select on one half, score on the other, then reverse their roles."""
        count, rewards, transitions = self.half
        other = self.count - count
        shared = eligible & (count > 0) & (other > 0)
        first = self._totals(rewards, transitions)
        a = first / np.maximum(count, 1)
        b = (totals - first) / np.maximum(other, 1)

        def score(select, evaluate):
            winner = np.where(shared, select, -np.inf).argmax(axis=0, keepdims=True)
            return np.take_along_axis(evaluate, winner, axis=0)[0]

        return np.where(shared.any(axis=0), (score(a, b) + score(b, a)) / 2, pooled)

    def targets(self):
        """Exact empirical expectations, equivalent to conditional ratio weighting.

        Re-evaluate every window with the SAME frozen Q. Maximizing individual
        transitions or storing old bootstrapped targets would change the operator.
        """
        totals = self._totals(self.reward_sum, self.next_count)
        support = self.count.sum(axis=0)
        pooled = totals.sum(axis=0) / np.maximum(support, 1)
        means = totals / np.maximum(self.count, 1)
        eligible = self.count >= self.min_count
        last = self.cursor - 1
        current = np.where(eligible[last], means[last], pooled)
        if self.half is None:
            best = np.max(means, where=eligible, initial=-np.inf, axis=0)
            best = np.where(eligible.any(axis=0), best, pooled)
        else:
            best = self._cross_fit(totals, eligible, pooled)
        base = current if self.correct else pooled
        target = (1 - self.beta) * base + self.beta * best
        return np.where(support > 0, target, self.q)

    def backup(self):
        """One simultaneous Bellman sweep over all supported local state-action pairs."""
        self.q += self.alpha * (self.targets() - self.q)
        return self.q

    def update(self, state, action, reward, next_state, terminal):
        self.observe(state, action, reward, next_state, terminal)
        return self.backup()
