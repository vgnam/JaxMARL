"""Paired tabular comparison. See COMPARISON.md for protocols and metrics."""

import argparse
import json
from pathlib import Path

import numpy as np

from oodq import OODQ
from run_oodq import TASKS, matrix_cells, summarize
from tabular_baselines import HystereticQL, MatrixBQL


METHODS = ("iql", "hql", "bql", "oodq", "cross_fit", "bql_supported", "bql_sweep")
PROTOCOLS = ("step", "persistent", "deterministic")


def learner_for(cfg, method, rows, actions, stream):
    if method in ("iql", "hql"):
        return HystereticQL(
            1,
            actions,
            replicas=rows,
            gamma=0,
            positive=cfg.lr,
            negative=cfg.lr if method == "iql" else cfg.negative_lr,
        )
    if method in ("bql", "bql_supported", "bql_sweep"):
        return MatrixBQL(
            actions,
            replicas=rows,
            blocks=cfg.blocks,
            rng=np.random.default_rng([*stream, 31415]),
            draws=0 if method == "bql_sweep" else cfg.draws,
            min_count=cfg.min_count if method == "bql_supported" else 1,
        )
    if method in ("oodq", "cross_fit"):
        return OODQ(
            1,
            actions,
            replicas=rows,
            windows=cfg.windows,
            gamma=0,
            min_count=cfg.min_count,
            beta=cfg.beta,
            cross_fit=method == "cross_fit",
        )
    raise ValueError(method)


def run(cfg, task, cells, protocol, method):
    """Simulate joint payoffs centrally, but pass each learner only local observations."""
    single = task == "lottery"
    if single:
        # Single-agent control: noisy action with mean 0 versus sure +2.
        payoff = np.array([[-10.0, 10.0], [2.0, 2.0]])
        stream = [cfg.seed, 100]
    else:
        if any(len(x) not in (1, 2) for row in cells for x in row):
            raise ValueError(
                "this simulator supports one or two equally likely outcomes"
            )
        payoff = np.array([[[x[0], x[-1]] for x in row] for row in cells], dtype=float)
        stream = [cfg.seed, TASKS.index(task)]
    expected = payoff.mean(-1)
    n, w, a = cfg.seeds, cfg.window, len(payoff)
    rows = n if single else 2 * n
    rng = np.random.default_rng(stream)
    anchor_rng = np.random.default_rng([*stream, 9999])
    learner = learner_for(cfg, method, rows, a, stream)
    q = learner.q[:, 0]
    order = rng.random(q.shape).argsort(axis=1)
    idx = np.arange(rows)
    state = np.zeros((rows, w), dtype=int)
    done = np.ones_like(state, dtype=bool)

    def greedy():
        return order[idx, q[idx[:, None], order].argmax(axis=1)]

    def local_rewards(actions, coin):
        if single:
            return payoff[actions, coin]
        reward = payoff[actions[:n], actions[n:], coin]
        return np.concatenate([reward, reward])

    curve = np.empty((cfg.blocks, n))
    for t in range(cfg.blocks):
        eps = max(0.05, 1.0 - 0.95 * t / max(1, int(0.8 * cfg.blocks) - 1))
        uniform = rng.random((rows, w))
        random_action = rng.integers(a, size=(rows, w))
        coin = rng.integers(2, size=(n, w))
        if protocol == "step" and isinstance(learner, HystereticQL):
            # Online baselines may change greedy action after every episode.
            for j in range(w):
                act = np.where(uniform[:, j] < eps, random_action[:, j], greedy())
                r = local_rewards(act, coin[:, j])
                learner.update(0, act, r, 0, True)
        else:
            anchor = greedy()
            inner = eps
            if protocol != "step":
                # Preserve marginal epsilon at the start of the window.
                inner = 0.05 if protocol == "persistent" else 0.0
                resample = anchor_rng.random(rows) < (eps - inner) / (1 - inner)
                anchor = np.where(resample, anchor_rng.integers(a, size=rows), anchor)
            actions = np.where(uniform < inner, random_action, anchor[:, None])
            rewards = local_rewards(actions, coin)
            if isinstance(learner, HystereticQL):
                # Behavior is held fixed, but each sample still gets its own TD update.
                for j in range(w):
                    learner.update(0, actions[:, j], rewards[:, j], 0, True)
            elif isinstance(learner, MatrixBQL):
                learner.update(actions, rewards)
            else:
                learner.update(state, actions, rewards, state, done)
        g = greedy()
        curve[t] = expected[g] if single else expected[g[:n], g[n:]]
    return curve


def metrics(curve, optimum):
    return {
        "final": curve[-1],
        "optimal_rate": (curve[-1] == optimum).astype(float),
        "last_eighth": curve[-max(1, len(curve) // 8) :].mean(0),
        "mean_curve": curve.mean(0),
    }


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=512)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--blocks", type=int, default=128)
    p.add_argument("--window", type=int, default=64)
    p.add_argument("--windows", type=int, default=16)
    p.add_argument("--min-count", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--negative-lr", type=float, default=0.01)
    p.add_argument("--beta", type=float, default=0.8)
    p.add_argument("--draws", type=int, default=16)
    p.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=PROTOCOLS)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument(
        "--tasks", nargs="+", choices=(*TASKS, "lottery"), default=(*TASKS, "lottery")
    )
    p.add_argument("--out", type=Path)
    cfg = p.parse_args(argv)
    if (
        cfg.seed < 0
        or cfg.seeds < 2
        or min(cfg.blocks, cfg.window, cfg.windows, cfg.draws, cfg.min_count) < 1
    ):
        p.error("need >=2 replicas, a nonnegative seed and positive sizes")
    if not (0 < cfg.lr <= 1 and 0 <= cfg.negative_lr <= cfg.lr and 0 <= cfg.beta <= 1):
        p.error("invalid learning rates or optimism weight")
    return cfg


def main():
    cfg = parse()
    tables = matrix_cells() if any(t != "lottery" for t in cfg.tasks) else {}
    if cfg.out:
        cfg.out.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for protocol in cfg.protocols:
        data = {}
        for task in cfg.tasks:
            cells = tables.get(task)
            optimum = (
                2.0
                if task == "lottery"
                else max(np.mean(c) for row in cells for c in row)
            )
            curves = {}
            data[task] = {}
            for method in cfg.methods:
                curve = run(cfg, task, cells, protocol, method)
                scores = metrics(curve, optimum)
                curves[method] = curve
                data[task][method] = scores
                print(
                    f"{protocol:14} {task:32} {method:14} "
                    f"final={scores['final'].mean():6.3f} optimal={scores['optimal_rate'].mean():6.2%} "
                    f"tail={scores['last_eighth'].mean():6.3f} mean={curve.mean():6.3f}",
                    flush=True,
                )
            if cfg.out:
                np.savez_compressed(cfg.out / f"{protocol}-{task}.npz", **curves)
        summaries[protocol] = summarize(data)
    if cfg.out:
        config = {k: v for k, v in vars(cfg).items() if k != "out"}
        (cfg.out / "summary.json").write_text(
            json.dumps({"config": config, "results": summaries}, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
