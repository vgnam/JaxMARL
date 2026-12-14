"""Exact team optimum of MPP-D with slip, and the value of the plan that ignores slip.

usage: python exact_slip.py [slip ...]        (run from the repo root; default 0 0.1 0.2)
The afterstate value does not depend on slip (slip only changes s -> z, and W is a function of z),
so a learner that maximises over both predators' effects converges to the no-slip plan. The second
column is therefore the ceiling of ATFQ with own=mode / oracle kinematics; the gap to the first
column is the price of being optimistic about execution noise.
"""
import sys, numpy as np
sys.path.insert(0, "baselines/QLearning/tabular")
import tabular_mpp as tm
print("| slip | optimum | plan ignoring slip | gap |\n|---|---|---|---|")
for slip in [float(a) for a in sys.argv[1:]] or [0.0, 0.1, 0.2]:
    w = tm.World(4, 1.0, 100, "D", 0.0, slip); conf = w.config_table()
    a, b = w.optimum(conf), w.optimum(conf, plan_slip=0.0)
    print(f"| {slip} | {a:.3f} | {b:.3f} | {a - b:.3f} |", flush=True)
