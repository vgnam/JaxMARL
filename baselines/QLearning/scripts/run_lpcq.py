"""Train LPCQ without Hydra/W&B (Hydra's argparse breaks on Python 3.14).

Loads config/config.yaml + config/alg/<preset>.yaml, applies OmegaConf dotlist
overrides (alg.X=Y), trains NUM_SEEDS vmapped seeds, writes every update's
metrics to a CSV and saves the inference weights (+ config, meta) per seed.

    python baselines/QLearning/scripts/run_lpcq.py --preset lpcq_rnn_smax \
        --seeds 1 --out results/lpcq/smoke.csv --save models/lpcq \
        alg.TOTAL_TIMESTEPS=40960 alg.LEARNING_STARTS=4096
"""

import argparse
import copy
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
QL = os.path.dirname(HERE)
sys.path.insert(0, QL)

import jax  # noqa: E402
import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import wandb  # noqa: E402
import lpcq_rnn  # noqa: E402
from jaxmarl.wrappers.baselines import CTRolloutManager  # noqa: E402


def load_config(preset, overrides):
    base = OmegaConf.load(os.path.join(QL, "config", "config.yaml"))
    base.pop("defaults", None)
    base["alg"] = OmegaConf.load(os.path.join(QL, "config", "alg", f"{preset}.yaml"))
    cfg = OmegaConf.merge(base, OmegaConf.from_dotlist(list(overrides)))
    cfg = OmegaConf.to_container(cfg)
    return {**cfg, **cfg["alg"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="lpcq_rnn")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--out", required=True, help="CSV of the per-update metrics")
    ap.add_argument("--save", default=None, help="directory for the inference weights")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.preset, args.overrides)
    cfg["WANDB_MODE"] = "collect"
    cfg["NUM_SEEDS"] = args.seeds
    cfg["SEED"] = args.seed0
    env, env_name = lpcq_rnn.env_from_config(copy.deepcopy(cfg))
    probe = lpcq_rnn.LPCQ(cfg, env, CTRolloutManager(env, batch_size=1))
    if cfg.get("ALG_NAME", "lpcq_rnn") == "lpcq_rnn":
        cfg["ALG_NAME"] = f"lpcq_rnn_{probe.arm}"
    cfg["ALG_NAME"] += "" if cfg.get("PARAM_SHARING", True) else "_ind"
    label = cfg["ALG_NAME"]

    rows = []
    t0 = time.time()

    def collect(metrics, *a, **k):
        m = {key: np.asarray(v) for key, v in metrics.items()}
        if np.ndim(m["update_steps"]) == 1:  # one batched call for all seeds
            per_seed = [{key: v[s] for key, v in m.items()} for s in range(len(m["update_steps"]))]
        else:  # one call per seed, seeds in order
            per_seed = [m]
        for s, r in enumerate(per_seed):
            r["_seed"] = s if len(per_seed) > 1 else len(rows) % args.seeds
            rows.append(r)
        m = per_seed[0]
        u = int(m["update_steps"])
        n_up = int(cfg["NUM_UPDATES"])
        every = max(1, int(n_up * cfg["TEST_INTERVAL"]))
        if u % every == 0 or u == n_up:
            keys = ["test_returned_won_episode", "test_returned_episode_returns", "td_loss",
                    "lpcq_lili_reward", "lpcq_lili_base_reward", "lpcq_liam_mate_acc",
                    "lpcq_liam_base_mate_acc", "lpcq_liam_persist_acc",
                    "lpcq_segment_pairs", "lpcq_segment_loss", "lpcq_segment_accuracy",
                    "lpcq_latent_nll", "lpcq_latent_gain", "lpcq_latent_usage_max",
                    "lpcq_latent_prior_entropy", "lpcq_latent_post_entropy",
                    "lpcq_latent_branch_spread"]
            shown = " ".join(f"{k.replace('lpcq_', '')}={float(m[k]):.4g}" for k in keys if k in m)
            print(f"[{label}] update {u}/{n_up} env_step {int(m['env_step'])} "
                  f"({time.time() - t0:.0f}s) {shown}", flush=True)

    wandb.log = collect
    train = jax.jit(jax.vmap(lpcq_rnn.make_train(cfg, env)))
    rngs = jax.random.split(jax.random.PRNGKey(args.seed0), args.seeds)
    out = jax.block_until_ready(train(rngs))
    wall = time.time() - t0

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    keys = sorted({k for r in rows for k in r if k != "_seed"})
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "env", "seed", *keys])
        for r in rows:
            w.writerow([label, env_name, args.seed0 + int(r["_seed"]),
                        *[float(r[k]) if k in r and np.ndim(r[k]) == 0 else "" for k in keys]])
    print(f"[run_lpcq] {label} {env_name}: {args.seeds} seed(s), {cfg['NUM_UPDATES']} updates, "
          f"{wall:.0f}s -> {args.out}")

    if args.save:
        params = out["runner_state"][0].params
        save_dir = os.path.join(args.save, env_name)
        for i in range(args.seeds):
            stem = f"{label}_{env_name}_seed{args.seed0}_vmap{i}"
            lpcq_rnn.save_inference(
                save_dir, stem, jax.tree.map(lambda x: x[i], params), cfg, probe
            )
            print(f"[run_lpcq] saved {os.path.join(save_dir, stem)}")


if __name__ == "__main__":
    main()
