"""Run a baselines/QLearning script unchanged, printing the evaluation metrics it sends to wandb.
usage: python iql_print.py <script.py> [hydra overrides ...]   (WANDB_MODE=offline is needed for the script to log)"""
import os, runpy, sys
import numpy as np
import wandb
script = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.dirname(script))
_orig, _last = wandb.log, {}
def log(m, *a, **k):
    try:
        r = float(np.asarray(m.get("test_returned_episode_returns", np.nan)).mean())
        u = int(np.asarray(m["update_steps"]).max())
        if _last.get("r") != r:  # the test value only changes when a new evaluation ran
            _last["r"] = r
            print("[base] step %d test_return %.2f captures %.1f sole %.1f loss %.4f" % (
                int(np.asarray(m["env_step"]).max()), r, float(np.asarray(m.get("test_captures", np.nan)).mean()),
                float(np.asarray(m.get("test_sole_hunts", np.nan)).mean()), float(np.asarray(m["loss"]).mean())), flush=True)
    except Exception as e:
        print("[base] log error", e, flush=True)
    return _orig(m, *a, **k)
wandb.log = log
_init = wandb.init
def init(*a, **k):
    global _orig
    run = _init(*a, **{**k, "mode": "disabled"})  # never contact wandb
    _orig = wandb.log  # wandb.init rebinds wandb.log to the run's
    wandb.log = log
    return run
wandb.init = init
sys.argv = [script] + sys.argv[2:]
runpy.run_path(script, run_name="__main__")
