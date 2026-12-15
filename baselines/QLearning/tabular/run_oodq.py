"""Reproducible tabular tests for replay drift, coordination and reward noise.

Run python baselines/QLearning/tabular/run_oodq.py from the checkout root.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from oodq import OODQ

TASKS = ("coordination", "climbing", "penalty",
         "partially_stochastic_climbing", "fully_stochastic_climbing")
METHODS = ("online_iql", "replay_iql", "recent", "optimism_only", "oodq", "cross_fit")


def make_learner(cfg, method, states, actions, replicas, gamma):
    return OODQ(
        states, actions, replicas=replicas, windows=cfg.windows, min_count=cfg.min_count,
        beta=cfg.beta if method in ("optimism_only", "oodq", "cross_fit") else 0.0,
        correct=method in ("recent", "oodq", "cross_fit"), gamma=gamma, alpha=cfg.alpha,
        cross_fit=method == "cross_fit",
    )


def matrix_cells():
    # Share the environment's exact payoff distributions. Only the simulator
    # and evaluator see the joint action and the payoff table.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from jaxmarl.environments.matrix_game.matrix_game import _payoff_tables

    return {"coordination": [[[8], [-4]], [[-4], [2]]], **_payoff_tables(-15.0)}


def matrix(cfg, cells, method, seed):
    """Independent simultaneous learning. Greedy evaluation integrates out reward noise."""
    n, a, w = cfg.seeds, len(cells), cfg.window
    rng = np.random.default_rng(seed)
    # All the repository's stochastic cells have at most two equiprobable outcomes.
    payoff = np.array([[[x[0], x[-1]] for x in row] for row in cells], dtype=float)
    expected = payoff.mean(axis=-1)
    learner = make_learner(cfg, method, 1, a, 2 * n, 0.0)
    q = learner.q[:, 0]
    idx = np.arange(2 * n)
    s = np.zeros((2 * n, w), dtype=int)
    done = np.ones_like(s, dtype=bool)
    # Independent, fixed random tie orders avoid coordinating via action index.
    order = rng.random(q.shape).argsort(axis=1)

    def greedy():
        return order[idx, q[idx[:, None], order].argmax(axis=1)]

    curve = np.empty((cfg.blocks, n))
    for t in range(cfg.blocks):
        eps = max(0.05, 1.0 - 0.95 * t / max(1, int(0.8 * cfg.blocks) - 1))
        explore = rng.random((2 * n, w)) < eps
        uniform = rng.integers(a, size=(2 * n, w))
        noise = rng.integers(2, size=(n, w))
        if method == "online_iql":
            for j in range(w):
                act = np.where(explore[:, j], uniform[:, j], greedy())
                reward = payoff[act[:n], act[n:], noise[:, j]]
                q[idx, act] += cfg.online_lr * (np.tile(reward, 2) - q[idx, act])
        else:
            act = np.where(explore, uniform, greedy()[:, None])
            reward = payoff[act[:n], act[n:], noise]
            learner.update(s, act, np.tile(reward, (2, 1)), s, done)
        left, right = greedy().reshape(2, n)
        curve[t] = expected[left, right]
    return {
        "final": curve[-1], "mean_curve": curve.mean(axis=0),
        "optimal_rate": (curve[-1] == expected.max()).astype(float),
    }


def probes(cfg, method):
    """Paired offline data. The learner never sees the partner probabilities."""
    n, w = cfg.seeds, cfg.window
    rng = np.random.default_rng([cfg.seed, 100])
    action = np.broadcast_to(np.arange(w) % 2, (n, w))
    zero = np.zeros_like(action)
    terminal = np.ones_like(action, dtype=bool)
    # A two-step game. At s=0, each joint action selects an intermediate
    # state. The next step pays +8, -4 or +2 regardless of the second action.
    # Both actions at the intermediate states are sampled under a random policy.
    gamma = 0.95
    drift = make_learner(cfg, method, 4, 2, n, gamma)
    # Null control: identical dynamics in every period, no teammate influence.
    lottery = make_learner(cfg, method, 1, 2, n, 0.0)
    length = cfg.windows
    errors, risky, bias = [], [], []
    for t in range(3 * length):
        p = (0.1, 0.6, 0.1)[t // length]
        mate = (rng.random((n, w)) >= p).astype(int)
        branch = 1 + action + mate
        payout = np.array([0., 8., -4., 2.])[branch]
        second = rng.integers(2, size=(n, w))
        # One local window consists of w complete two-step episodes.
        drift.update(
            np.stack([zero, branch], -1).reshape(n, -1),
            np.stack([action, second], -1).reshape(n, -1),
            np.stack([zero, payout], -1).reshape(n, -1),
            np.stack([branch, zero], -1).reshape(n, -1),
            np.stack([~terminal, terminal], -1).reshape(n, -1),
        )
        drift.backup()  # propagate the terminal rewards to the first decision
        exact = gamma * np.array([12 * p - 4, 2 - 6 * p])
        errors.append(np.abs(drift.q[:, 0] - exact).mean(axis=-1))

        reward = np.where(action == 0, rng.choice([-10, 10], size=(n, w)), 2)
        lottery.update(zero, action, reward, zero, terminal)
        risky.append(lottery.q[:, 0, 0] > lottery.q[:, 0, 1])
        bias.append(lottery.q[:, 0, 0].copy())
    errors = np.asarray(errors)
    horizon = max(1, length // 4)
    return {
        "improving_mae": errors[length:length + horizon].mean(0),
        "declining_mae": errors[2 * length:2 * length + horizon].mean(0),
        "lottery_risky_rate": np.mean(risky[length:], axis=0),
        "lottery_bias": np.mean(bias[length:], axis=0),
    }


def summarize(data):
    def estimate(x):
        return {"mean": round(float(x.mean()), 6),
                "se": round(float(x.std(ddof=1) / np.sqrt(len(x))), 6)}

    summary = {}
    for task, methods in data.items():
        rows = {m: {key: estimate(v) for key, v in result.items()} for m, result in methods.items()}
        diffs = {m: {key: estimate(methods["oodq"][key] - value) for key, value in row.items()}
                 for m, row in methods.items() if "oodq" in methods and m != "oodq"}
        summary[task] = {"estimates": rows, "paired_oodq_minus": diffs}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=128, help="independent replicas per task")
    parser.add_argument("--seed", type=int, default=0, help="master seed for paired random streams")
    parser.add_argument("--window", type=int, default=64, help="episodes per block")
    parser.add_argument("--blocks", type=int, default=128, help="training blocks per matrix game")
    parser.add_argument("--windows", type=int, default=16, help="blocks retained per agent")
    parser.add_argument("--min-count", type=int, default=5)
    parser.add_argument("--beta", type=float, default=0.8)
    parser.add_argument("--alpha", type=float, default=1.0, help="relaxation per empirical sweep")
    parser.add_argument("--online-lr", type=float, default=0.1)
    parser.add_argument("--out", type=Path, help="directory for summary.json and per-replica scores.npz")
    parser.add_argument("--tasks", nargs="+", choices=("probes", *TASKS), default=("probes", *TASKS))
    cfg = parser.parse_args()
    if (cfg.seeds < 2 or cfg.window < 2 or cfg.blocks < 1 or cfg.windows < 1
            or not 0 < cfg.online_lr <= 1 or cfg.seed < 0):
        parser.error("need >=2 seeds and episodes per window, positive blocks/windows and a valid LR/seed")
    data = {}
    if "probes" in cfg.tasks:
        data["probes"] = {m: probes(cfg, m) for m in METHODS[1:]}
    if any(task in TASKS for task in cfg.tasks):
        cells = matrix_cells()
        for i, task in enumerate(TASKS):
            if task in cfg.tasks:
                data[task] = {m: matrix(cfg, cells[task], m, [cfg.seed, i]) for m in METHODS}
    results = summarize(data)
    for task, result in results.items():
        print(task)
        for method, metrics in result["estimates"].items():
            print(f"  {method:15}", "  ".join(f"{k}={v['mean']:.4f}" for k, v in metrics.items()))
    if cfg.out:
        cfg.out.mkdir(parents=True, exist_ok=True)
        config = {k: v for k, v in vars(cfg).items() if k != "out"}
        (cfg.out / "summary.json").write_text(
            json.dumps({"config": config, "results": results}, indent=2) + "\n", encoding="utf-8"
        )
        np.savez_compressed(cfg.out / "scores.npz", **{
            f"{task}/{method}/{metric}": scores
            for task, methods in data.items() for method, stats in methods.items()
            for metric, scores in stats.items()
        })


if __name__ == "__main__":
    main()
