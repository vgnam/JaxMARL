"""Run any Q-learning learner's own ``single_run`` without Hydra (Hydra's
argparse breaks on Python 3.14), logging every update's metrics to a CSV.

    python baselines/QLearning/scripts/run_ql.py --learner iql_rnn --preset ql_rnn_lbf \
        --out results/lbf/iql_full.csv NUM_SEEDS=3 PARAM_SHARING=False \
        SAVE_PATH=models/lbf_full CHECKPOINT_DIR=checkpoints/lbf_full

Overrides are OmegaConf dotlists on config.yaml (top level) and the preset
(``alg.X=Y``). W&B is replaced by the CSV writer (rows are appended and flushed
every update, so a crashed run keeps its progress); with CHECKPOINT_DIR the
learner's own checkpointing resumes an interrupted run (already logged updates
are not written twice).
"""

import argparse
import csv
import importlib
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
QL = os.path.dirname(HERE)
sys.path.insert(0, QL)
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import wandb  # noqa: E402
from run_lpcq import load_config  # noqa: E402


class _Run:
    id = None
    summary = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learner", required=True, help="module name, e.g. iql_rnn, i2q_rnn, rac_rnn")
    ap.add_argument("--preset", required=True, help="config/alg/<preset>.yaml")
    ap.add_argument("--out", required=True, help="CSV of the per-update metrics (appended)")
    ap.add_argument("--label", default=None, help="method label in the CSV (default: run name)")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.preset, args.overrides)
    cfg["WANDB_MODE"] = "collect"  # learners log only when the mode is not 'disabled'
    cfg["NUM_UPDATES"] = int(cfg["TOTAL_TIMESTEPS"] // cfg["NUM_STEPS"] // cfg["NUM_ENVS"])
    seed0 = int(cfg.get("SEED", 0))
    n_seeds = int(cfg.get("NUM_SEEDS", 1))
    mod = importlib.import_module(args.learner)
    label = args.label or (cfg.get("ALG_NAME", args.learner) + ("" if cfg.get("PARAM_SHARING", True) else "_ind"))
    env_tag = ";".join(f"{k}={v}" for k, v in (cfg.get("ENV_KWARGS") or {}).items()
                       if k in ("sight", "field_size", "num_agents", "max_num_food"))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    state = {"keys": None, "t0": time.time(), "n": 0}

    def collect(metrics, *a, **k):
        m = {key: np.asarray(v) for key, v in metrics.items() if "/" not in key}
        per_seed = ([{key: v[s] for key, v in m.items()} for s in range(len(m["update_steps"]))]
                    if np.ndim(m["update_steps"]) == 1 else [m])
        if state["keys"] is None:
            state["keys"] = sorted(key for key, v in per_seed[0].items() if np.ndim(v) == 0)
            new = not os.path.exists(args.out) or os.path.getsize(args.out) == 0
            state["f"] = open(args.out, "a", newline="")
            state["w"] = csv.writer(state["f"])
            if new:
                state["w"].writerow(["method", "env_kwargs", "seed", *state["keys"]])
        if len(per_seed) > 1:  # one batched call for all seeds
            seeds = list(range(len(per_seed)))
        else:  # one call per seed, seeds in order
            seeds = [state["n"] % n_seeds]
            state["n"] += 1
            state.setdefault("pending", []).append(per_seed[0])
        for s, r in zip(seeds, per_seed):
            state["w"].writerow([label, env_tag, seed0 + s,
                                 *[float(r[key]) if key in r and np.ndim(r[key]) == 0 else "" for key in state["keys"]]])
        state["f"].flush()
        if len(per_seed) == 1:
            if seeds[0] != n_seeds - 1:
                return
            per_seed, state["pending"] = state["pending"], []
        r = per_seed[0]
        u, n_up = int(r["update_steps"]), int(cfg["NUM_UPDATES"])
        every = max(1, int(n_up * cfg.get("TEST_INTERVAL", 0.05)))
        if u % every == 0 or u == n_up:
            ret = [float(p.get("test_returned_episode_returns", np.nan)) for p in per_seed]
            print(f"[{label} {env_tag}] update {u}/{n_up} env_step {int(r['env_step'])} "
                  f"({time.time() - state['t0']:.0f}s) test return per seed "
                  + " ".join(f"{x:.3f}" for x in ret), flush=True)

    wandb.init = lambda *a, **k: _Run()
    wandb.log = collect
    print(f"[run_ql] {args.learner} {args.preset} {label} seeds {seed0}..{seed0 + n_seeds - 1} {env_tag}", flush=True)
    mod.single_run(cfg)
    print(f"[run_ql] done in {time.time() - state['t0']:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
