"""Print every run of the loop-2 experiment folders as one table (run from the repo root)."""
import glob, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for path in sorted(glob.glob(os.path.join(ROOT, "tabular_mpp_loop[23]*", "*", "results.json"))):
    d = json.load(open(path))
    opt = d["optimum"]
    ep = d["args"]["episodes"]
    print(f"\n## {os.path.relpath(path, ROOT)}  (optimum {opt:.2f}, {d['args']['seeds']} seeds, {ep} episodes)")
    print("| run | final | central plan | AUC | first eval >= 80% / 95% of optimum (episodes) |")
    print("|---|---|---|---|---|")
    for k, v in d["algos"].items():
        c = v["curve"]
        step = ep // len(c)
        ref = opt if opt == opt else max(max(r["curve"]) for r in d["algos"].values())
        hit = lambda f: next((str((j + 1) * step) for j, y in enumerate(c) if y >= f * ref), "-")
        cen = v["final_central"]
        print(f"| {k} | {v['final_return']:.2f} ± {v['final_return_se']:.2f} | {'-' if cen != cen else f'{cen:.2f}'} | {v['auc_return']:.2f} | {hit(0.8)} / {hit(0.95)} |")
