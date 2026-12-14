"""Execute action rules on the EXACT afterstate values W* (both agents hold the same table,
no history of the teammate). Shows what each rule loses to ties alone.

usage: python exact_follow.py
"""
import os, sys, numpy as np, jax, jax.numpy as jnp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "baselines/QLearning/tabular")
import tabular_mpp as T
NA = T.NA
world = T.World(4, 1.0, 100, "D", 0.0)
conf = world.config_table(); S, C = world.S, world.C
valid = world.valid_states()
zt = jnp.asarray(world.afterstate_table()); fe, dk = world.kinematics_tables(conf)
keytab = jnp.asarray(conf[..., 0] * C + conf[..., 1]); mmtab = jnp.asarray(world.marginal_mask(conf))
Ws = np.load(HERE + "/Wstar_P1.0_g0.99.npy")
prey = np.arange(S) % C
z = conf[..., 0] * C * C + conf[..., 1] * C + prey[:, None, None]   # (S, a0, a1) -> afterstate
best = Ws[z].reshape(S, -1).max(-1)
kind, hp0 = T.ALGOS["atfq_F"]
agents = jnp.arange(2)
keys = jax.random.split(jax.random.PRNGKey(3), 512)

def ret(table, key):
    def step(c, _):
        pos, key, r0 = c
        key, ke = jax.random.split(key)
        pos2, r, *_ = world.step(ke, pos, table[world.index(pos)])
        return (pos2, key, r0 + r), None
    k0, key = jax.random.split(key)
    return jax.lax.scan(step, (world.reset(k0), key, 0.0), None, length=world.H)[0][2]

for o in [dict(), dict(lex=True, eta=1e-6), dict(follow="mode"), dict(follow="kl", kappa=1.6),
          dict(follow="mode", prior=1.0, eta=1e-6), dict(follow="kl", kappa=1.6, prior=1.0, eta=1e-6),
          dict(follow="hit", prior=2.0, eta=1e-6)]:
    algo = T.Algo(kind, S, dict(T.DEFAULTS, **hp0, **o), zt, jnp.asarray(fe), jnp.asarray(dk))
    st = jax.vmap(lambda _: dict(algo.init(), W=jnp.asarray(Ws, jnp.float32)))(agents)
    f = lambda s: jax.vmap(algo.greedy, (0, None, 0, None, 0))(st, s, agents, keytab[s], mmtab[s])
    tab = jax.jit(jax.vmap(f))(jnp.arange(S))
    R = np.asarray(jax.jit(jax.vmap(lambda k: ret(tab, k)))(keys))
    t = np.asarray(tab)
    loss = best - Ws[z[np.arange(S), t[:, 0], t[:, 1]]]
    bad = valid & (loss > 1e-4)
    print(f"{str(o):60s} return {R.mean():6.2f} ± {R.std() / np.sqrt(len(R)):.2f}   suboptimal afterstate in {bad.sum():4d} of {valid.sum()} states")
