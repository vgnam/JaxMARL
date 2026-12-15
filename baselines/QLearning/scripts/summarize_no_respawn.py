"""Summarize paired seeds for the no-respawn comparison, using only fresh evaluations."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(folder):
    runs = {}
    common = None
    for path in sorted(folder.glob("*-*.json")):
        data = json.loads(path.read_text(encoding="utf8"))
        cfg, m = data["config"], data["metrics"]
        if cfg["ENV_KWARGS"]["respawn_on_capture"] or cfg["PARAM_SHARING"]:
            raise ValueError(f"{path} does not use the independent no-respawn setting")
        signature = [cfg[k] for k in (
            "ENV_NAME", "ENV_KWARGS", "NUM_ENVS", "NUM_STEPS", "NUM_EPOCHS", "TEST_NUM_ENVS",
            "TEST_NUM_STEPS", "BUFFER_SIZE", "BUFFER_BATCH_SIZE", "HIDDEN_SIZE", "GAMMA",
            "TARGET_UPDATE_INTERVAL", "LEARNING_STARTS", "LR", "LR_LINEAR_DECAY",
            "EPS_START", "EPS_FINISH", "EPS_DECAY_STEPS", "TOTAL_TIMESTEPS"
        )] + [m["env_step"]]
        if common is not None and signature != common:
            raise ValueError(f"Budget, task or evaluation mismatch in {path}")
        common = signature
        score = np.array(m["test_returned_episode_returns"])
        captures = np.array(m["test_captures"])
        sole = np.array(m["test_sole_hunts"])
        np.testing.assert_allclose(score, captures - cfg["ENV_KWARGS"]["penalty"] * sole, atol=1e-4)
        if not np.isfinite(score).all() or m["grad_steps"][-1] <= 0:
            raise ValueError(f"Missing updates or invalid return in {path}")
        method, seed = data["method"], data["seed"]
        rows = runs.setdefault(method, {})
        if seed in rows:
            raise ValueError(f"Duplicate {method} seed {seed}")
        rows[seed] = {
            "final": score[-1], "tail5": score[-5:].mean(), "mean": score.mean(),
            "captures5": captures[-5:].mean(), "sole5": sole[-5:].mean(),
        }
        if "td_reweighted_fraction" in m:
            rows[seed]["reweighted"] = np.mean(m["td_reweighted_fraction"])

    if not runs:
        raise ValueError("No run data")
    seeds = sorted(next(iter(runs.values())))
    result = {}
    for method, rows in runs.items():
        if sorted(rows) != seeds:
            raise ValueError(f"Unmatched seeds in {method}")
        result[method] = {}
        for key in rows[seeds[0]]:
            values = np.array([rows[s][key] for s in seeds])
            result[method][key] = dict(
                mean=float(values.mean()), by_seed=values.tolist(),
                sd=float(values.std(ddof=1)) if len(values) > 1 else None,
            )
    return dict(seeds=seeds, evaluation_steps=common[-1], results=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = summarize(args.folder)
    (args.folder / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print("method   final    tail5     mean   captures5   sole5")
    for name, stats in report["results"].items():
        print(f"{name:6}", *(f"{stats[k]['mean']:8.3f}" for k in (
            "final", "tail5", "mean", "captures5", "sole5"
        )))
