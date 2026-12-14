import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "baselines/QLearning/tabular")
import tabular_mpp as T
NA = T.NA
world = T.World(4, 1.0, 100, "D", 0.0)
conf = world.config_table(); S, C = world.S, world.C
valid = world.valid_states()
W = np.load(HERE + "/Wstar_P1.0_g0.99.npy")
prey = np.arange(S) % C
z = conf[..., 0] * C * C + conf[..., 1] * C + prey[:, None, None]   # (S, a0, a1)
Q = W[z]
mx = Q.reshape(S, -1).max(-1)
tied = np.array([len(np.unique(z[s][np.isclose(Q[s], mx[s], atol=1e-9)])) for s in range(S)])
print("states with >1 optimal afterstate:", (tied[valid] > 1).sum(), "of", valid.sum(),
      "| mean #optimal afterstates:", tied[valid].mean())
# each agent: first own action whose best partner response reaches the max  (argmax semantics)
a0 = (Q.max(2) >= mx[:, None] - 1e-9).argmax(1)
a1 = (Q.max(1) >= mx[:, None] - 1e-9).argmax(1)
bad = valid & (Q[np.arange(S), a0, a1] < mx - 1e-9)
print("independent argmax lands on a suboptimal afterstate in", bad.sum(), "states; mean loss there",
      (mx - Q[np.arange(S), a0, a1])[bad].mean())
# convention: smallest afterstate index among the optimal ones, each agent plays its part
zz = np.where(np.isclose(Q, mx[:, None, None], atol=1e-9), z, 10**9).reshape(S, -1)
pick = zz.argmin(-1)
zstar = zz[np.arange(S), pick]
b0 = (np.where(z == zstar[:, None, None], 1, 0).max(2)).argmax(1)
b1 = (np.where(z == zstar[:, None, None], 1, 0).max(1)).argmax(1)
ok = z[np.arange(S), b0, b1] == zstar
print("with the afterstate convention: joint action reaches z* in", (ok & valid).sum(), "of", valid.sum())
