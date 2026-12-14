"""Train with one action rule, evaluate the final tables with other action rules.

Separates two ways the ordered response can change the return: through the data it
generates during learning, and through the action it picks at execution time.

usage: python cross_eval.py <algo> <episodes> "<train overrides>" [slip]
"""
import sys, numpy as np, jax, jax.numpy as jnp
sys.path.insert(0, "baselines/QLearning/tabular")
import tabular_mpp as T
NA = T.NA
name = sys.argv[1]; EP = int(sys.argv[2]); over = eval(sys.argv[3]) if len(sys.argv) > 3 else {}
slip = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
SEEDS, NTEST = 4, 64
world = T.World(4, 1.0, 100, "D", 0.0, slip)
conf = world.config_table(); S, C = world.S, world.C
valid = jnp.asarray(world.valid_states())
zt = jnp.asarray(world.afterstate_table()); fe, dk = world.kinematics_tables(conf)
keytab = jnp.asarray(conf[..., 0] * C + conf[..., 1]); mmtab = jnp.asarray(world.marginal_mask(conf))
kind, hp0 = T.ALGOS[name]
base = dict(T.DEFAULTS, **hp0, center=1.0, alpha=0.02)
mk = lambda o: T.Algo(kind, S, dict(base, **o), zt, jnp.asarray(fe), jnp.asarray(dk))
run = T.build_runner(world, mk(over), keytab, mmtab, EP, 1.0, 0.05, 0.5, 10, 32, return_state=True)
train, ev, st = jax.block_until_ready(run(jax.random.split(jax.random.PRNGKey(0), SEEDS)))
print(f"{name} trained with {over}, {EP} episodes, slip {slip}: in-training eval {np.asarray(ev)[:, -1, 0].mean():.2f}")
agents = jnp.arange(2)

def acts_all(algo, st1):  # greedy action of both agents in every state, shape (S, 2)
    f = lambda s: jax.vmap(algo.greedy, (0, None, 0, None, 0))(st1, s, agents, keytab[s], mmtab[s])
    return jax.vmap(f)(jnp.arange(S))

def ret(table, key):
    def step(c, _):
        pos, key, r0 = c
        key, ke = jax.random.split(key)
        pos2, r, *_ = world.step(ke, pos, table[world.index(pos)])
        return (pos2, key, r0 + r), None
    k0, key = jax.random.split(key)
    return jax.lax.scan(step, (world.reset(k0), key, 0.0), None, length=world.H)[0][2]

rules = [dict(), dict(follow="mode"), dict(follow="kl", kappa=0.3), dict(follow="kl", kappa=0.69),
         dict(follow="kl", kappa=1.6), dict(follow="kl", kappa=3.0),
         dict(follow="mode", prior=1.0), dict(follow="mode", prior=2.0), dict(follow="mode", prior=5.0),
         dict(follow="kl", kappa=1.6, prior=1.0), dict(follow="kl", kappa=1.6, prior=2.0),
         dict(follow="kl", kappa=0.3, prior=2.0),
         dict(follow="kl", kappa=1.0, kauto=True, prior=1.0), dict(follow="kl", kappa=1.0, kauto=True, prior=2.0),
         dict(follow="kl", kappa=1.0, kauto=True, prior=5.0)]
if len(sys.argv) > 5: rules = [rules[0]] + rules[-3:]
if len(sys.argv) > 5 and sys.argv[5] == "hit":  # needs tables trained with follow="hit" (they hold H)
    rules = [dict(), dict(follow="kl", kappa=0.3), dict(follow="kl", kappa=1.6), dict(follow="kl", kappa=1.0, kauto=True, prior=2.0),
             dict(follow="hit", prior=1.0), dict(follow="hit", prior=2.0), dict(follow="hit", prior=5.0),
             dict(follow="hit", prior=2.0, kappa=0.3)]
keys = jax.random.split(jax.random.PRNGKey(7), NTEST)
ref = None
for o in rules:
    algo = mk(o)
    tabs = jax.jit(jax.vmap(lambda s1: acts_all(algo, s1)))(st)          # (seeds, S, 2)
    R = jax.jit(jax.vmap(lambda t: jax.vmap(lambda k: ret(t, k))(keys).mean()))(tabs)
    tabs = np.asarray(tabs)
    if ref is None: ref = tabs
    ch = (tabs[:, :, 1] != ref[:, :, 1])[:, np.asarray(valid)].mean()
    print(f"  execute with {str(o):48s} return {np.asarray(R).mean():6.2f} ± {np.asarray(R).std() / np.sqrt(SEEDS):.2f}   follower action differs from Friend in {100 * ch:4.1f}% of states")
