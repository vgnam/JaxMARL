"""Smoke check of PARAM_SHARING (shared vs per-agent Q networks) for the RNN
Q-learning baselines: a few jitted updates per learner in both modes.

    python baselines/QLearning/scripts/check_param_sharing.py [learner ...]

Per learner and mode: training runs with gradient steps, the parameters and
the returned loss metrics are finite. With
PARAM_SHARING=False additionally: every leaf of the per-agent networks has a
leading agent axis of size N and the agents' parameters differ; with
PARAM_SHARING=True no agent axis. Exit code = number of failures.
"""

import copy
import importlib
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
QL = os.path.dirname(HERE)
sys.path.insert(0, QL)
sys.path.insert(0, os.path.dirname(os.path.dirname(QL)))

import jax  # noqa: E402
import numpy as np  # noqa: E402

from omegaconf import OmegaConf  # noqa: E402


def load_config(preset, overrides):
    base = OmegaConf.load(os.path.join(QL, "config", "config.yaml"))
    base.pop("defaults", None)
    base["alg"] = OmegaConf.load(os.path.join(QL, "config", "alg", f"{preset}.yaml"))
    cfg = OmegaConf.to_container(OmegaConf.merge(base, OmegaConf.from_dotlist(list(overrides))))
    return {**cfg, **cfg["alg"]}


TINY = [
    "alg.NUM_ENVS=4", "alg.NUM_STEPS=16", "alg.TOTAL_TIMESTEPS=384",  # 6 updates
    "alg.BUFFER_SIZE=32", "alg.BUFFER_BATCH_SIZE=4", "alg.LEARNING_STARTS=0",
    "alg.NUM_EPOCHS=2", "alg.TEST_NUM_ENVS=4", "alg.TEST_NUM_STEPS=16",
    "alg.TEST_INTERVAL=0.5", "alg.EPS_DECAY_STEPS=100",
]
# learner module, preset, overrides, per-agent parameter subtrees
CASES = {
    "iql_rnn": ("ql_rnn_staghunt", TINY, [()]),
    "i2q_rnn": ("i2q_rnn_staghunt", TINY, [()]),
    "rac_rnn": ("rac_rnn_staghunt", TINY, [("agent",), ("twin",)]),
}
FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def first_state(tree):
    """The first object with ``params`` in the runner state (the Q train state)."""
    if hasattr(tree, "params"):
        return tree
    if isinstance(tree, (tuple, list)):
        for t in tree:
            s = first_state(t)
            if s is not None:
                return s
    return None


def run(learner, sharing):
    preset, overrides, subtrees = CASES[learner]
    cfg = load_config(preset, overrides + (["PARAM_SHARING=True"] if sharing else []))
    assert cfg["PARAM_SHARING"] is sharing, "Expected independent networks by default"
    cfg["WANDB_MODE"] = "disabled"
    mod = importlib.import_module(learner)
    env, _ = mod.env_from_config(copy.deepcopy(cfg))
    n = len(env.agents)
    t0 = time.time()
    out = jax.block_until_ready(jax.jit(mod.make_train(cfg, env))(jax.random.PRNGKey(0)))
    tag = f"{learner} PARAM_SHARING={sharing}"
    # episode-return metrics are NaN when no episode ends in the short test
    # rollout; some learners log through W&B only and return no metrics
    metrics = {k: v for k, v in (out.get("metrics") or {}).items() if "returned_" not in k}
    bad = [k for k, v in metrics.items()
           if np.issubdtype(np.asarray(v).dtype, np.floating) and not np.isfinite(np.asarray(v)).all()]
    state = first_state(out["runner_state"])
    params = state.params

    def shapes(tree):
        return jax.tree.map(lambda x: x.shape, tree)

    check(f"{tag}: target and online parameter shapes match",
          shapes(params) == shapes(state.target_network_params))
    finite = all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(params))
    moved = int(np.asarray(state.grad_steps)) > 0 if hasattr(state, "grad_steps") else True
    check(f"{tag}: trains, params and metrics finite", not bad and finite and moved,
          f"{time.time() - t0:.0f}s, {len(metrics)} metrics"
          + (f", grad steps {int(np.asarray(state.grad_steps))}" if hasattr(state, "grad_steps") else "")
          + (f", non-finite {bad}" if bad else "") + ("" if finite else ", non-finite params"))
    for path in subtrees:
        p = params
        for k in path:
            p = p[k]
        leaves = jax.tree.leaves(p)
        name = "/".join(path) or "params"
        if sharing:
            check(f"{tag}: {name} has no agent axis", not all(x.shape[:1] == (n,) for x in leaves))
        else:
            check(f"{tag}: {name} leaves have a leading agent axis N={n}",
                  all(x.shape[:1] == (n,) for x in leaves), f"{len(leaves)} leaves")
            differ = any(not np.allclose(np.asarray(x[0]), np.asarray(x[1])) for x in leaves if x[0].size > 1)
            check(f"{tag}: {name} differs across agents", differ)


def main():
    learners = sys.argv[1:] or list(CASES)
    for learner in learners:
        print(f"== {learner}", flush=True)
        for sharing in (True, False):
            try:
                run(learner, sharing)
            except Exception as e:  # report and continue with the next learner
                check(f"{learner} PARAM_SHARING={sharing}: runs", False, f"{type(e).__name__}: {e}"[:400])
    print(f"[check_param_sharing] {len(FAILS)} failure(s)" + (": " + "; ".join(FAILS) if FAILS else ""))
    sys.exit(len(FAILS))


if __name__ == "__main__":
    main()
