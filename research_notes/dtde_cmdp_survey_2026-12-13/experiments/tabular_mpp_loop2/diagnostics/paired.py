"""Paired differences between runs that share the same seeds (same environment, same --seed).

usage: python paired.py <results.json> [more.json ...] [run name | prefix* ...]   (run from the repo root)
Several files are merged (a later file wins on a name clash); merge only files of the same
environment and base seed, otherwise the pairing is meaningless.
Prints, for every pair of selected runs, mean difference ± paired standard error of the
final evaluation (and of the last-5 mean and the AUC where the file holds them per seed).
"""
import json, sys, itertools, numpy as np
files = [a for a in sys.argv[1:] if a.endswith(".json")]; pats = [a for a in sys.argv[1:] if not a.endswith(".json")]
d = {}
for f in files: d.update(json.load(open(f))["algos"])
sel = [k for k in d if not pats or any(s == k or (s.endswith("*") and k.startswith(s[:-1])) for s in pats)]
def diff(a, b, f):
    if f not in d[a] or f not in d[b]: return "      -      "
    x = np.asarray(d[a][f]) - np.asarray(d[b][f])
    return f"{x.mean():+6.2f} ± {x.std(ddof=1) / np.sqrt(len(x)):.2f}"
print("| A | B | final A − B | last-5 A − B | AUC A − B |\n|---|---|---|---|---|")
for a, b in itertools.combinations(sel, 2):
    print(f"| {a} | {b} | {diff(a, b, 'seeds_final')} | {diff(a, b, 'seeds_last5')} | {diff(a, b, 'seeds_auc')} |")
