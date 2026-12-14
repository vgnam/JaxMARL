import os, sys, numpy as np, jax, jax.numpy as jnp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "baselines/QLearning/tabular")
import tabular_mpp as T
NA = T.NA
name = sys.argv[1]; EP = int(sys.argv[2]); over = eval(sys.argv[3]) if len(sys.argv) > 3 else {}
world = T.World(4, 1.0, 100, "D", 0.0)
conf = world.config_table(); S, C = world.S, world.C
valid = world.valid_states()
zt = jnp.asarray(world.afterstate_table()); fe, dk = world.kinematics_tables(conf)
keytab = jnp.asarray(conf[..., 0] * C + conf[..., 1]); mmtab = jnp.asarray(world.marginal_mask(conf))
kind, hp = T.ALGOS[name]; hp = dict(T.DEFAULTS, **hp, **over)
algo = T.Algo(kind, S, hp, zt, jnp.asarray(fe), jnp.asarray(dk))
run = T.build_runner(world, algo, keytab, mmtab, EP, 1.0, 0.05, 0.5, 10, 32, return_state=True)
train, ev, st = jax.block_until_ready(run(jax.random.split(jax.random.PRNGKey(0), 4)))
ev = np.asarray(ev)
print(name, over, "curve", np.round(ev[:, :, 0].mean(0), 1), "central", np.round(ev[:, -1, 3].mean(), 2))
Ws = np.load(HERE + "/Wstar_P1.0_g%s.npy" % hp["gamma"])
if kind != "after": sys.exit()
W = np.asarray(st["W"]); Nw = np.asarray(st["Nw"])
print("W0 == W1 exactly:", np.array_equal(W[:, 0], W[:, 1]))
prey = np.arange(S) % C
z = conf[..., 0] * C * C + conf[..., 1] * C + prey[:, None, None]
reach = np.zeros(S, bool); reach[np.unique(z[valid])] = True
for k in range(2):
    w = W[k, 0]; e = (w - Ws)[reach]
    print(f" seed {k}: visited {(Nw[k,0][reach] > 0).mean():.3f}  bias {e.mean():+.3f}  rmse-after-removing-offset {e.std():.3f}  W* mean {Ws[reach].mean():.2f} sd {Ws[reach].std():.2f}")
    Q = w[z]; Qs = Ws[z]
    a0 = Q.max(2).argmax(1); a1 = Q.max(1).argmax(1)   # ignores infeasible-pair subtleties: z is exact here
    idx = np.arange(S)
    gap = (Qs.reshape(S, -1).max(-1) - Qs[idx, a0, a1])[valid]
    flat = Q.reshape(S, -1).argmax(-1)
    gapc = (Qs.reshape(S, -1).max(-1) - Qs[idx, flat // NA, flat % NA])[valid]
    print(f"   one-step regret of greedy pair under W*: decentralised {gap.mean():.3f} (>1e-6 in {(gap>1e-6).mean():.2f} of states); central plan {gapc.mean():.3f}")
    print(f"   agents aim at different afterstates in {((z[idx, a0, a1] != z[idx, flat//NA, flat%NA]) & valid).sum()} states")
