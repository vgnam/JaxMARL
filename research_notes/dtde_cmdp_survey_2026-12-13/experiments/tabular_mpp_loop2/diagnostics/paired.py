"""Paired differences between runs of one results.json (all runs share the same seeds).

usage: python paired.py <results.json> [substring ...]   (run from the repo root)
Prints, for every pair of selected runs, mean difference ± paired standard error of the
final evaluation (and of the last-5 mean and the AUC where the file holds them per seed).
"""
import json, sys, itertools, numpy as np
d = json.load(open(sys.argv[1]))["algos"]
sel = [k for k in d if not sys.argv[2:] or any(s == k or (s.endswith("*") and k.startswith(s[:-1])) for s in sys.argv[2:])]
def diff(a, b, f):
    if f not in d[a] or f not in d[b]: return "      -      "
    x = np.asarray(d[a][f]) - np.asarray(d[b][f])
    return f"{x.mean():+6.2f} ± {x.std(ddof=1) / np.sqrt(len(x)):.2f}"
print("| A | B | final A − B | last-5 A − B | AUC A − B |\n|---|---|---|---|---|")
for a, b in itertools.combinations(sel, 2):
    print(f"| {a} | {b} | {diff(a, b, 'seeds_final')} | {diff(a, b, 'seeds_last5')} | {diff(a, b, 'seeds_auc')} |")
