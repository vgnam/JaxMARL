"""Exact (model-based) check of the afterstate operator on MPP-D.
1. discounted joint-action VI -> Q*(s,a0,a1)
2. is Q* a function of the afterstate z only?  (assumption A)
3. greedy decentralised policy from exact W* through the learner's own code path (atfq_F)
"""
import os, sys, numpy as np, jax, jax.numpy as jnp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "baselines/QLearning/tabular")
import tabular_mpp as T
NA = T.NA
P = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
world = T.World(4, P, 100, "D", 0.0)
conf = world.config_table()
m, C, S, g = world.m, world.C, world.S, (float(sys.argv[2]) if len(sys.argv) > 2 else 0.99)
valid = world.valid_states()
n0, n1 = conf[..., 0], conf[..., 1]
prey = np.arange(S) % C
pr, pc = prey // m, prey % m
mv = np.asarray(T._MOVES)
nr, nc = pr[:, None] + mv[None, :, 0], pc[:, None] + mv[None, :, 1]
inside = (nr >= 0) & (nr < m) & (nc >= 0) & (nc < m)
tgt = np.where(inside, nr * m + nc, prey[:, None])
tgt = np.broadcast_to(tgt[:, None, None, :], (S, NA, NA, 5))
occ = (tgt == n0[..., None]) | (tgt == n1[..., None])
prey2 = np.where(occ, prey[:, None, None, None], tgt)
def adj(a, b):
    return (np.abs(a // m - b // m) + np.abs(a % m - b % m)) == 1
cnt = adj(n0[..., None], prey2).astype(int) + adj(n1[..., None], prey2).astype(int)
cap = cnt >= 2
rew = np.where(cap, 1.0, np.where(cnt == 1, -P, 0.0))
nxt = n0[..., None] * C * C + n1[..., None] * C + prey2
def backup(V, gam):
    Vg = V.reshape(C, C, C)
    tot = Vg.sum(-1)
    a, b = n0[..., None], n1[..., None]
    excl = Vg[a, b, a] + Vg[a, b, b] + Vg[a, b, prey2]
    vresp = (tot[a, b] - excl) / (C - 3)
    return (rew + gam * np.where(cap, vresp, V[nxt])).mean(-1)
V = np.zeros(S)
for it in range(3000):
    Q = backup(V, g)
    Vn = np.where(valid, Q.reshape(S, -1).max(-1), 0.0)
    if np.abs(Vn - V).max() < 1e-10: break
    V = Vn
print("discounted VI iters", it, "mean V*", V[valid].mean())
# (A): Q* depends on (s,a0,a1) only through z
z = n0 * C * C + n1 * C + prey[:, None, None]
W = np.full(S, np.nan); dev = 0.0
zz, qq = z[valid].ravel(), Q[valid].ravel()
order = np.argsort(zz)
zs, qs = zz[order], qq[order]
lo = np.minimum.reduceat(qs, np.r_[0, np.flatnonzero(np.diff(zs)) + 1])
hi = np.maximum.reduceat(qs, np.r_[0, np.flatnonzero(np.diff(zs)) + 1])
uz = np.unique(zs)
print("afterstates reached:", len(uz), "of S =", S, "| (s,a0,a1) triples:", valid.sum() * 25,
      "| distinct (s,z):", len(np.unique(np.stack([np.repeat(np.arange(S)[valid], 25), zz]), axis=1).T))
print("max spread of Q* within one afterstate:", (hi - lo).max())
W[uz] = lo
Wf = np.nan_to_num(W, nan=0.0)

# finite-horizon undiscounted evaluation of a deterministic joint policy by exact DP
def evaluate(a0, a1):
    idx = np.arange(S)
    Vh = np.zeros(S)
    for _ in range(100):
        Qh = backup(Vh, 1.0)
        Vh = np.where(valid, Qh[idx, a0, a1], 0.0)
    return Vh[valid].mean()
flat = Q.reshape(S, -1).argmax(-1)
print("central greedy of discounted Q*: undiscounted H=100 return", evaluate(flat // NA, flat % NA))

# decentralised greedy from exact W* through the learner's code path
zt = jnp.asarray(world.afterstate_table()); fe, dk = world.kinematics_tables(conf)
kind, hp = T.ALGOS["atfq_F"]; hp = dict(T.DEFAULTS, **hp)
algo = T.Algo(kind, S, hp, zt, jnp.asarray(fe), jnp.asarray(dk))
st = dict(W=jnp.asarray(Wf, jnp.float32), N=jnp.zeros((S, NA, NA), jnp.int32))
mm = jnp.ones((NA,), bool)
acts = np.zeros((S, 2), np.int32)
for i in range(2):
    acts[:, i] = np.asarray(jax.vmap(lambda s: algo.greedy(st, s, i, None, mm))(jnp.arange(S)))
print("decentralised greedy of exact W* (atfq_F code path):", evaluate(acts[:, 0], acts[:, 1]))
agree = (acts[:, 0] == flat // NA) & (acts[:, 1] == flat % NA)
print("  states where it differs from the central argmax pair:", (~agree & valid).sum(), "of", valid.sum())
# uniqueness of own displacement given (a_i, x')  (assumption D)
d = world.displacement_table(conf)
amb = 0
for s_ in np.flatnonzero(valid)[::7]:
    for a0 in range(NA):
        seen = {}
        for a1 in range(NA):
            seen.setdefault(d[s_, a0, a1, 1], set()).add(d[s_, a0, a1, 0])
        amb += sum(len(v) > 1 for v in seen.values())
print("ambiguous own displacement given (a0, x1) [sampled states]:", amb)
np.save(HERE + "/Wstar_P%s_g%s.npy" % (P, g), Wf)
