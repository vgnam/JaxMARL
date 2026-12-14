# Diagnostics for the afterstate proposal (loop 2)

Run from the repository root.

- `exact_after.py [P] [gamma]`: model-based (no sampling). Discounted value iteration on MPP-D 4x4,
  check that Q* depends on (s, a0, a1) only through the afterstate, return of the greedy policy,
  return of the decentralised greedy policy read from the exact afterstate values through the
  learner's own code path. Saves `Wstar_P{P}_g{gamma}.npy`.
- `ties.py`: counts states with several optimal afterstates and tests the smallest-index convention.
- `learned_w.py <algo> <episodes> ["dict(hp=...)"]`: trains 4 seeds, prints the evaluation curve,
  the central-plan return and the error of the learned afterstate values against the exact ones.
