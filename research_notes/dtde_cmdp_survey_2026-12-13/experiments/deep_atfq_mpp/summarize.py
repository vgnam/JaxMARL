"""Table of the deep MPP runs in logs/: last evaluation and mean of the last five, per run.

usage: python summarize.py            (from this folder)
JSONL rows are written by atfq_ff.py (alg.LOG_JSONL=...), one per evaluation and seed.
"""
import collections, glob, json, os
import numpy as np
print("| run | seeds | final (per seed) | mean of last 5 evals (per seed) | mean | captures | sole hunts | follower hit rate |\n|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "*.jsonl"))):
    by = collections.defaultdict(list)
    for line in open(f):
        r = json.loads(line)
        by[r["seed"]].append(r)
    g = lambda k, n: [float(np.mean([x[k] for x in v[-n:]])) for v in by.values()]  # noqa: E731
    fin, l5 = g("test_returned_episode_returns", 1), g("test_returned_episode_returns", 5)
    fmt = lambda xs: " ".join(f"{x:.2f}" for x in xs)  # noqa: E731
    print(f"| {os.path.basename(f)[:-6]} | {len(by)} | {fmt(fin)} | {fmt(l5)} | {np.mean(l5):.2f} | "
          f"{np.mean(g('test_captures', 5)):.1f} | {np.mean(g('test_sole_hunts', 5)):.1f} | {np.mean(g('hit_rate_follower', 5)):.2f} |")
