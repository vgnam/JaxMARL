"""Tabular comparison on MPP-D: modified predator-prey with deterministic
predator kinematics (teb_q_v4.md Sec. 2).

World: ``jaxmarl.environments.modified_predator_prey`` (QTRAN's rules, its
``_move_all`` chain resolution, capture by >= 2 adjacent predators, -P for a
sole hunter, prey respawn). MPP-D changes exactly one rule: a predator move
into the cell the prey currently occupies is always blocked (in the standard
game it waits for the random prey to move first, so the predators' next
positions depend on the prey's random move: (F2) is violated). With
``--dynamics std`` the unmodified rule is used.

Two predators, one prey, full observation (MPP-state): every agent sees the
three positions, its tabular state is their cell indices. Every agent keeps
its own tables (no sharing, no communication); exploration is the same
epsilon-greedy schedule for every algorithm.

Algorithms (x = what the agent records about its teammate after a step):

* ``iql``, ``hysteretic``, ``lenient``, ``bql``: Q(s, a_i), see tabular_coop.py.
* ``jal``         x = teammate's true action; expectation over its empirical
                  frequencies (Claus & Boutilier 1998).
* ``friendq``     x = teammate's true action; Friend-Q (Littman 2001):
                  target max over all (a', a_j') pairs. Sees actions.
* ``friendq_inf`` x = action inferred from the teammate's displacement (a
                  blocked move reads as "stay"); max over all 25 pairs.
* ``tfq``         x = the same displacement (teammate's next cell, the effect);
                  max over pairs that passed the count gate N >= n_min.
* ``tfq_lex``     tfq + the configuration convention of Prop. 5: among pairs
                  within eta of the best, the lexicographically smallest
                  joint next configuration (cell of agent 0, cell of agent 1),
                  computed from the known predator kinematics.

The team optimum of the metric (undiscounted return over the episode, from
the uniform start distribution) is computed by finite-horizon value
iteration on the joint MDP (MPP-D only, where predator kinematics are
deterministic).

    python baselines/QLearning/tabular/tabular_mpp.py --map_size 4 --penalty 1.0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jaxmarl.environments.modified_predator_prey.modified_predator_prey import (
    _MOVES,
    STAY,
    ModifiedPredatorPrey,
)

NA = 5
BIG = 1 << 30


# ---------------------------------------------------------------- the world
class World:
    def __init__(self, map_size=4, penalty=1.0, episode_limit=100, dynamics="D", reward_shift=0.0):
        # constant added to every step's reward: leaves the optimal policy
        # unchanged (no termination) but moves all values relative to the
        # initial Q of pairs that can never be visited
        self.shift = float(reward_shift)
        self.env = ModifiedPredatorPrey(
            n_predators=2,
            n_prey=1,
            map_size=map_size,
            penalty=penalty,
            episode_limit=episode_limit,
            obs_type="state",
            respawn_on_capture=True,
        )
        self.m = map_size
        self.C = map_size * map_size
        self.S = self.C**3
        self.H = episode_limit
        self.dynamics = dynamics
        assert dynamics in ("D", "std")

    def index(self, pos):
        cells = pos[:, 0] * self.m + pos[:, 1]
        return cells[0] * self.C * self.C + cells[1] * self.C + cells[2]

    def decode(self, s):
        cells = jnp.stack([s // (self.C * self.C), (s // self.C) % self.C, s % self.C])
        return jnp.stack([cells // self.m, cells % self.m], -1).astype(jnp.int32)

    def mask_d(self, pos, acts):
        """MPP-D: a predator move into the prey's current cell is blocked (= stay)."""
        if self.dynamics != "D":
            return acts
        tgt = pos[:2] + _MOVES[acts[:2]]
        hit = jnp.all(tgt == pos[2][None], -1)
        return acts.at[:2].set(jnp.where(hit, STAY, acts[:2]))

    def step(self, key, pos, pred_acts):
        env = self.env
        k_prey, k_resp = jax.random.split(key)
        prey_act = jax.random.randint(k_prey, (1,), 0, NA)
        acts = jnp.concatenate([pred_acts.astype(jnp.int32), prey_act])
        acts = self.mask_d(pos, acts)
        new = env._move_all(pos, acts)
        counts = env._neighbour_counts(new)
        captured = counts >= 2
        reward = jnp.sum(jnp.where(captured, env.reward_capture, jnp.where(counts == 1, -env.penalty, 0.0)))
        resp = env._sample_cell(k_resp, env._free(new))
        moved = new
        new = new.at[2].set(jnp.where(captured[0], resp, new[2]))
        # displacement index of each predator (what the teammate sees)
        delta = moved[:2] - pos[:2]
        disp = jnp.argmax(jnp.all(delta[:, None, :] == _MOVES[None], -1), -1)
        return new, (reward + self.shift).astype(jnp.float32), disp, captured[0], counts[0] == 1

    def reset(self, key):
        return self.env.reset(key)[1].pos

    # predator configuration after (a0, a1); in MPP-D independent of the prey
    def config_table(self):
        def conf(s, a0, a1):
            pos = self.decode(s)
            acts = jnp.array([a0, a1, STAY], jnp.int32)
            acts = self.mask_d(pos, acts)
            new = self.env._move_all(pos, acts)
            cells = new[:2, 0] * self.m + new[:2, 1]
            return cells

        ss = jnp.arange(self.S)
        aa = jnp.arange(NA)
        f = jax.vmap(jax.vmap(jax.vmap(conf, (None, None, 0)), (None, 0, None)), (0, None, None))
        out = []
        for chunk in np.array_split(np.arange(self.S), max(1, self.S // 1024)):
            out.append(np.asarray(f(jnp.asarray(chunk), aa, aa)))
        return np.concatenate(out)  # (S, NA, NA, 2) next cells of predator 0, 1

    def displacement_table(self, conf):
        """(S, NA, NA, 2): displacement index of predator 0 / 1 after (a0, a1)."""
        m, C = self.m, self.C
        s = np.arange(self.S)
        cur = np.stack([s // (C * C), (s // C) % C], -1)
        mv = np.asarray(_MOVES)
        d = np.zeros(conf.shape, np.int32)
        for j in range(2):
            dr = conf[..., j] // m - (cur[:, j] // m)[:, None, None]
            dc = conf[..., j] % m - (cur[:, j] % m)[:, None, None]
            d[..., j] = np.argmax((dr[..., None] == mv[:, 0]) & (dc[..., None] == mv[:, 1]), -1)
        return d

    def marginal_mask(self, conf):
        """(S, 2, NA) bool: row i = displacements of agent i's TEAMMATE that some joint
        action produces at s (walls and the prey's cell excluded). What a per-agent
        "available moves" mask can know; it ignores which a_i they are compatible with."""
        d = self.displacement_table(conf)
        mm = np.zeros((self.S, 2, NA), bool)
        s = np.arange(self.S)[:, None, None]
        for i in range(2):
            mm[np.broadcast_to(s, d.shape[:3]), i, d[..., 1 - i]] = True
        return mm

    def valid_states(self):
        s = np.arange(self.S)
        c0, c1, c2 = s // (self.C * self.C), (s // self.C) % self.C, s % self.C
        return (c0 != c1) & (c0 != c2) & (c1 != c2)

    def optimum(self, conf):
        """Finite-horizon team-optimal expected return from the uniform start (MPP-D)."""
        assert self.dynamics == "D"
        m, C, S = self.m, self.C, self.S
        P = self.env.penalty
        valid = self.valid_states()
        n0, n1 = conf[..., 0], conf[..., 1]  # (S, A, A)
        prey = np.arange(S) % C
        pr, pc = prey // m, prey % m
        mv = np.asarray(_MOVES)
        # prey next cell for each of its 5 moves, blocked by walls / new predator cells
        nxt_r = pr[:, None] + mv[None, :, 0]
        nxt_c = pc[:, None] + mv[None, :, 1]
        inside = (nxt_r >= 0) & (nxt_r < m) & (nxt_c >= 0) & (nxt_c < m)
        tgt = np.where(inside, nxt_r * m + nxt_c, prey[:, None])  # (S, 5)
        tgt = np.broadcast_to(tgt[:, None, None, :], (S, NA, NA, 5))
        occ = (tgt == n0[..., None]) | (tgt == n1[..., None])
        prey2 = np.where(occ, prey[:, None, None, None], tgt)  # (S, A, A, 5)

        def adj(a, b):
            ar, ac, br, bc = a // m, a % m, b // m, b % m
            return (np.abs(ar - br) + np.abs(ac - bc)) == 1

        cnt = adj(n0[..., None], prey2).astype(int) + adj(n1[..., None], prey2).astype(int)
        cap = cnt >= 2
        rew = np.where(cap, 1.0, np.where(cnt == 1, -P, 0.0))  # (S, A, A, 5)
        base = n0[..., None] * C * C + n1[..., None] * C  # (S, A, A, 1)
        nxt = base + prey2
        V = np.zeros(S)
        for _ in range(self.H):
            Vg = V.reshape(C, C, C)
            tot = Vg.sum(-1)  # sum over prey cells for fixed predator cells
            # respawn on a free cell: not the two predators, not the old prey cell
            excl = (
                Vg[n0[..., None], n1[..., None], n0[..., None]]
                + Vg[n0[..., None], n1[..., None], n1[..., None]]
                + Vg[n0[..., None], n1[..., None], prey2]
            )
            vresp = (tot[n0[..., None], n1[..., None]] - excl) / (C - 3)
            cont = np.where(cap, vresp, V[nxt])
            Qj = (rew + cont).mean(-1)  # prey move uniform
            V = np.where(valid, Qj.reshape(S, -1).max(-1), 0.0)
        return float(V[valid].mean())


# ------------------------------------------------------------- algorithms
DEFAULTS = dict(
    gamma=0.99,
    alpha=0.1,
    beta=0.01,
    lenient_K=2.0,
    temp_init=50.0,
    temp_decay=0.995,
    alpha_e=0.1,
    lam=0.01,
    bql_alpha=0.1,
    n_min=1,
    eta=0.0,
    lex=False,
    q_init=0.0,  # initial Q of every entry
    mask="none",  # "marginal": joint learners only max over teammate displacements possible at s
    xsrc="disp",  # what x is for joint learners: "disp" (effect) or "act" (true action)
)

FAMILIES = {
    "iql": {"iql": ("iql", {})},
    "jal": {"jal": ("jal", dict(xsrc="act"))},
    "hysteretic": {"hyst_b0.01": ("hysteretic", dict(beta=0.01)), "hyst_b0.05": ("hysteretic", dict(beta=0.05))},
    "lenient": {
        "len_T50_d0.99": ("lenient", dict(temp_decay=0.99)),
        "len_T50_d0.995": ("lenient", dict(temp_decay=0.995)),
        "len_T50_d0.999": ("lenient", dict(temp_decay=0.999)),
    },
    "bql": {
        "bql_l0.01": ("bql", dict(lam=0.01)),
        "bql_l0.1": ("bql", dict(lam=0.1)),
    },
    "friendq": {"friendq": ("joint", dict(xsrc="act", n_min=0))},
    "friendq_inf": {"friendq_inf": ("joint", dict(xsrc="disp", n_min=0))},
    # Friend-Q on inferred actions + mask of the teammate's moves blocked by walls / the prey
    "friendq_inf_wm": {"friendq_inf_wm": ("joint", dict(xsrc="disp", n_min=0, mask="marginal"))},
    # Friend-Q on inferred actions with pessimistic initial values (tabular fix for unvisited pairs)
    "friendq_inf_pess": {"friendq_inf_pess": ("joint", dict(xsrc="disp", n_min=0, q_init=-300.0))},
    "tfq": {
        "tfq": ("joint", dict(xsrc="disp", n_min=1)),
        "tfq_lex": ("joint", dict(xsrc="disp", n_min=1, lex=True, eta=0.05)),
        "tfq_lex_e0": ("joint", dict(xsrc="disp", n_min=1, lex=True, eta=0.0)),  # exact ties only
        "tfq_lex_e0.005": ("joint", dict(xsrc="disp", n_min=1, lex=True, eta=0.005)),
    },
}
ALGOS = {v: spec for vs in FAMILIES.values() for v, spec in vs.items()}


class Algo:
    def __init__(self, kind, S, hp):
        self.kind, self.S, self.hp = kind, S, hp

    def init(self):
        S = self.S
        q0 = self.hp["q_init"]
        if self.kind in ("joint", "jal"):
            return dict(Q=jnp.full((S, NA, NA), q0), N=jnp.zeros((S, NA, NA), jnp.int32))
        st = dict(Q=jnp.full((S, NA), q0))
        if self.kind == "lenient":
            st["T"] = jnp.full((S, NA), self.hp["temp_init"])
        if self.kind == "bql":
            st["Qe"] = jnp.zeros((S, NA))
        return st

    def _ok(self, N, mm):
        ok = N >= self.hp["n_min"]
        if self.hp["mask"] == "marginal":
            ok = ok & mm[None, :]
        return jnp.where(ok.any(), ok, True)

    def value(self, st, s, mm):
        """max_a' bootstrap value at s (mm: (NA,) marginal mask of the teammate's displacements)."""
        if self.kind == "joint":
            Q = st["Q"][s]
            return jnp.where(self._ok(st["N"][s], mm), Q, -jnp.inf).max()
        if self.kind == "jal":
            return _jal(st["Q"][s], st["N"][s]).max()
        return st["Q"][s].max()

    def greedy(self, st, s, i, keys, mm):
        """keys: (NA, NA) global configuration key of (a0, a1) at s."""
        hp = self.hp
        if self.kind == "jal":
            return jnp.argmax(_jal(st["Q"][s], st["N"][s]))
        if self.kind != "joint":
            return jnp.argmax(st["Q"][s])
        Qm = jnp.where(self._ok(st["N"][s], mm), st["Q"][s], -jnp.inf)  # (own, x)
        if not hp["lex"]:
            return jnp.argmax(Qm.reshape(-1)) // NA
        k = jnp.where(i == 0, keys, keys.T)  # (own, x)
        cand = Qm >= Qm.max() - hp["eta"]
        return jnp.argmin(jnp.where(cand, k, BIG).reshape(-1)) // NA

    def update(self, st, key, s, a, x, r, s2, mm2):
        hp, g = self.hp, self.hp["gamma"]
        if self.kind in ("joint", "jal"):
            # count first, then read the counts: reading N before writing it
            # makes XLA copy the whole table every step (15x slower)
            N = st["N"].at[s, a, x].add(1)
            st = dict(Q=st["Q"], N=N)
            y = r + g * self.value(st, s2, mm2)
            Q = st["Q"]
            return dict(Q=Q.at[s, a, x].add(hp["alpha"] * (y - Q[s, a, x])), N=N)
        y = r + g * self.value(st, s2, mm2)
        Q = st["Q"]
        d = y - Q[s, a]
        if self.kind == "iql":
            return dict(Q=Q.at[s, a].add(hp["alpha"] * d))
        if self.kind == "hysteretic":
            return dict(Q=Q.at[s, a].add(jnp.where(d > 0, hp["alpha"], hp["beta"]) * d))
        if self.kind == "lenient":
            # decay first, then read (old T = new T / decay): read-before-write copies the table
            T = st["T"].at[s, a].multiply(hp["temp_decay"])
            len_ = 1.0 - jnp.exp(-hp["lenient_K"] * T[s, a] / hp["temp_decay"])
            take = (d > 0) | (jax.random.uniform(key) > len_)
            return dict(Q=Q.at[s, a].add(jnp.where(take, hp["alpha"] * d, 0.0)), T=T)
        if self.kind == "bql":
            Qe = st["Qe"].at[s, a].add(hp["alpha_e"] * (y - st["Qe"][s, a]))
            gap = Qe[s, a] - Q[s, a]
            return dict(Q=Q.at[s, a].add(hp["bql_alpha"] * jnp.where(gap > 0, 1.0, hp["lam"]) * gap), Qe=Qe)
        raise ValueError(self.kind)


def _jal(Qs, Ns):
    f = Ns.sum(0).astype(jnp.float32)
    f = jnp.where(f.sum() > 0, f / jnp.maximum(f.sum(), 1.0), 1.0 / NA)
    return Qs @ f


# --------------------------------------------------------------- simulation
def build_runner(world: World, algo: Algo, keytab, mmtab, n_episodes, eps_start, eps_finish, eps_frac, n_evals, n_test):
    H = world.H
    agents = jnp.arange(2)
    decay = max(1, int(eps_frac * n_episodes))
    every = n_episodes // n_evals
    xsrc = algo.hp["xsrc"]

    def choose(st, s, key, eps):
        g = jax.vmap(algo.greedy, (0, None, 0, None, 0))(st, s, agents, keytab[s], mmtab[s])
        k1, k2 = jax.random.split(key)
        rnd = jax.random.randint(k1, (2,), 0, NA)
        return jnp.where(jax.random.uniform(k2, (2,)) < eps, rnd, g)

    def rollout(st, key, eps, learn):
        def step(c, _):
            st, pos, key, ret, caps, soles = c
            key, ka, ke, ku = jax.random.split(key, 4)
            s = world.index(pos)
            acts = choose(st, s, ka, eps)
            pos2, r, disp, cap, sole = world.step(ke, pos, acts)
            s2 = world.index(pos2)
            if learn:
                x = (acts if xsrc == "act" else disp)[::-1]  # teammate's action / effect
                st = jax.vmap(algo.update, (0, 0, None, 0, 0, None, None, 0))(
                    st, jax.random.split(ku, 2), s, acts, x, r, s2, mmtab[s2]
                )
            return (st, pos2, key, ret + r - world.shift, caps + cap, soles + sole), None

        k0, key = jax.random.split(key)
        (st, _, _, ret, caps, soles), _ = jax.lax.scan(step, (st, world.reset(k0), key, 0.0, 0, 0), None, length=H)
        return st, ret, caps, soles

    def evaluate(st, key):
        _, ret, caps, soles = jax.vmap(lambda k: rollout(st, k, 0.0, False))(jax.random.split(key, n_test))
        return jnp.stack([ret.mean(), caps.mean(), soles.mean()])

    def episode(carry, ep):
        st, key = carry
        key, k1, k2 = jax.random.split(key, 3)
        eps = eps_start + jnp.minimum(ep / decay, 1.0) * (eps_finish - eps_start)
        st, ret, _, _ = rollout(st, k1, eps, True)
        ev = jax.lax.cond((ep + 1) % every == 0, lambda: evaluate(st, k2), lambda: jnp.full((3,), jnp.nan))
        return (st, key), (ret, ev)

    def run(key):
        st = jax.vmap(lambda _: algo.init())(agents)
        (_, _), (train, ev) = jax.lax.scan(episode, (st, key), jnp.arange(n_episodes))
        return train, ev[every - 1 :: every]

    return jax.jit(jax.vmap(run))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map_size", type=int, default=4)
    ap.add_argument("--penalty", type=float, default=1.0)
    ap.add_argument("--episode_limit", type=int, default=100)
    ap.add_argument("--dynamics", default="D", choices=["D", "std"])
    ap.add_argument("--reward_shift", type=float, default=0.0, help="constant added to every step's reward")
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--eps_start", type=float, default=1.0)
    ap.add_argument("--eps_finish", type=float, default=0.05)
    ap.add_argument("--eps_frac", type=float, default=0.5)
    ap.add_argument("--evals", type=int, default=25)
    ap.add_argument("--test", type=int, default=32)
    ap.add_argument("--algos", default="all")
    ap.add_argument("--out", default="research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_mpp")
    ap.add_argument("--resume", action="store_true", help="keep algorithms already in results.json")
    args = ap.parse_args()

    world = World(args.map_size, args.penalty, args.episode_limit, args.dynamics, args.reward_shift)
    tag = f"mpp{args.dynamics}_m{args.map_size}_P{args.penalty}_H{args.episode_limit}"
    if args.reward_shift:
        tag += f"_shift{args.reward_shift}"
    out = Path(args.out) / tag
    out.mkdir(parents=True, exist_ok=True)

    conf = world.config_table()  # (S, A, A, 2)
    keytab = jnp.asarray(conf[..., 0] * world.C + conf[..., 1], jnp.int32)
    mmtab = jnp.asarray(world.marginal_mask(conf))
    # returns are reported WITHOUT the shift (it adds H * shift to every return and
    # does not change the optimal policy), so numbers are comparable across shifts
    opt = world.optimum(conf) if args.dynamics == "D" else float("nan")
    print(f"{tag}: team optimum (finite-horizon VI) = {opt:.3f}", flush=True)

    asel = list(ALGOS) if args.algos == "all" else args.algos.split(",")
    results = dict(optimum=opt, args=vars(args), defaults=DEFAULTS, algos={})
    if args.resume and (out / "results.json").exists():
        results["algos"] = json.loads((out / "results.json").read_text())["algos"]
    for name in asel:
        if name in results["algos"]:
            print(f"{name:15s} (kept from results.json)", flush=True)
            continue
        kind, over = ALGOS[name]
        hp = {**DEFAULTS, **over}
        algo = Algo(kind, world.S, hp)
        runner = build_runner(
            world, algo, keytab, mmtab, args.episodes, args.eps_start, args.eps_finish, args.eps_frac, args.evals, args.test
        )
        t0 = time.time()
        train, ev = jax.block_until_ready(runner(jax.random.split(jax.random.PRNGKey(0), args.seeds)))
        ev = np.asarray(ev)  # (seeds, evals, 3)
        fin = ev[:, -1]
        results["algos"][name] = dict(
            hp=hp,
            final_return=float(fin[:, 0].mean()),
            final_return_se=float(fin[:, 0].std(ddof=1) / np.sqrt(len(fin))),
            final_captures=float(fin[:, 1].mean()),
            final_sole_hunts=float(fin[:, 2].mean()),
            frac_of_opt=float(fin[:, 0].mean() / opt) if opt == opt else None,
            auc_return=float(ev[:, :, 0].mean()),
            curve=ev[:, :, 0].mean(0).tolist(),
            seeds_final=fin[:, 0].tolist(),
            seconds=time.time() - t0,
        )
        r = results["algos"][name]
        print(
            f"{name:15s} final {r['final_return']:7.2f} ± {r['final_return_se']:.2f}  AUC {r['auc_return']:7.2f}"
            f"  caps {r['final_captures']:5.1f}  sole {r['final_sole_hunts']:5.1f}  ({r['seconds']:.0f}s)",
            flush=True,
        )
        (out / "results.json").write_text(json.dumps(results, indent=1))
    done = list(results["algos"])  # everything in results.json, including resumed runs
    write_summary(results, done, out / "summary.md", tag)
    plot(results, done, out / "curves.png", tag, args)


def write_summary(res, asel, path, tag):
    opt = res["optimum"]
    L = [
        f"# {tag}",
        "",
        f"Team optimum (finite-horizon value iteration, uniform start): {opt:.2f}",
        f"Args: {res['args']}",
        "",
        "| algo | final return (greedy) | % of optimum | AUC (mean over evals) | captures | sole hunts |",
        "|---|---|---|---|---|---|",
    ]
    for a in asel:
        r = res["algos"][a]
        pct = f"{100 * r['frac_of_opt']:.0f}%" if r["frac_of_opt"] is not None else "-"
        L.append(
            f"| {a} | {r['final_return']:.2f} ± {r['final_return_se']:.2f} | {pct} | {r['auc_return']:.2f}"
            f" | {r['final_captures']:.1f} | {r['final_sole_hunts']:.1f} |"
        )
    path.write_text("\n".join(L) + "\n")


def plot(res, asel, path, tag, args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    cmap = plt.get_cmap("tab20")
    for j, a in enumerate(asel):
        c = res["algos"][a]["curve"]
        x = np.linspace(args.episodes / len(c), args.episodes, len(c))
        ax.plot(x, c, label=a, color=cmap(j % 20), lw=2.2 if a.startswith(("tfq", "friendq")) else 1.2)
    if res["optimum"] == res["optimum"]:
        ax.axhline(res["optimum"], color="k", ls="--", lw=1, label="team optimum")
    ax.set_title(tag)
    ax.set_xlabel("episodes")
    ax.set_ylabel("greedy return")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


if __name__ == "__main__":
    main()
