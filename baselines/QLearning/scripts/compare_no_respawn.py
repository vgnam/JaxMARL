"""Compare recurrent independent learners on MPP with capture respawn disabled."""

import argparse
import importlib
import json
from pathlib import Path
import sys
import time

from hydra import compose, initialize_config_dir
import jax
import numpy as np
from omegaconf import OmegaConf

QL = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(QL), str(QL.parents[1])]
METHODS = ("iql", "i2q", "rac", "hql", "oodq", "bql")


def settings(method, args):
    preset = "ql" if method == "iql" else method
    with initialize_config_dir(version_base=None, config_dir=str(QL / "config")):
        raw = compose(config_name="config", overrides=[f"+alg={preset}_rnn_mpp"])
    cfg = OmegaConf.to_container(raw, resolve=True)
    cfg.update(cfg.pop("alg"))
    cfg.update(PARAM_SHARING=False, WANDB_MODE="disabled", RETURN_METRICS=True)
    cfg["ENV_KWARGS"].update(respawn_on_capture=False, penalty=args.penalty)
    if args.pilot:
        steps = 400 * cfg["NUM_ENVS"] * cfg["NUM_STEPS"]
        cfg.update(TOTAL_TIMESTEPS=steps, EPS_DECAY_STEPS=steps // 2,
                   BUFFER_BATCH_SIZE=16, NUM_EPOCHS=2)
    cfg["TOTAL_TIMESTEPS"] = int(cfg["TOTAL_TIMESTEPS"])
    return cfg


def benchmark(method, args):
    module = importlib.import_module(f"{method}_rnn")
    cfg = settings(method, args)
    env, _ = module.env_from_config(cfg)
    train = module.make_train(cfg, env)
    interval = max(1, int(cfg["NUM_UPDATES"] * cfg["TEST_INTERVAL"]))

    @jax.jit
    def evaluate(key):
        metrics = train(key)["metrics"]
        keys = (
            "env_step", "grad_steps", "test_returned_episode_returns",
            "test_captures", "test_sole_hunts"
        )
        if "td_reweighted_fraction" in metrics:
            keys += ("td_reweighted_fraction",)
        return {k: metrics[k][interval - 1::interval] for k in keys}

    for seed in args.seeds:
        out = args.out / f"{method}-{seed}.json"
        if out.exists():
            raise FileExistsError(out)
        start = time.perf_counter()
        print(method, seed, cfg["NUM_UPDATES"], jax.devices(), flush=True)
        metrics = jax.device_get(evaluate(jax.random.PRNGKey(seed)))
        ret = metrics["test_returned_episode_returns"]
        np.testing.assert_allclose(ret, metrics["test_captures"] -
                                   args.penalty * metrics["test_sole_hunts"], atol=1e-4)
        if not np.isfinite(ret).all() or metrics["grad_steps"][-1] == 0:
            raise RuntimeError("Invalid evaluation or no learning")
        data = dict(method=method, seed=seed, config=dict(cfg, SEED=seed),
                    elapsed_seconds=time.perf_counter() - start,
                    metrics={k: v.tolist() for k, v in metrics.items()})
        out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
        print(method, seed, "seconds", round(data["elapsed_seconds"], 1),
              "last", ret[-1], "tail5", ret[-5:].mean(), "mean", ret.mean(), flush=True)
    jax.clear_caches()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--penalty", type=float, default=0.5)
    parser.add_argument("--pilot", action="store_true", help="400 updates, 2 epochs, batch 16")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        benchmark(method, args)


if __name__ == "__main__":
    main()
