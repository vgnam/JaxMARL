"""Tabular comparison of decentralised Q-learners on small cooperative games.

Algorithms (every agent keeps its own tables, no parameter sharing, no
communication; exploration is the same epsilon-greedy schedule for all):

* ``iql``        independent Q-learning (reference).
* ``hysteretic`` Matignon et al. (2007): learning rate ``alpha`` on positive TD
                 errors and ``beta`` < ``alpha`` on negative ones (reference).
* ``lenient``    lenient Q-learning (Panait et al. 2006; Wei & Luke 2016;
                 Palmer et al. 2018): a negative TD error is ignored with
                 probability ``1 - exp(-K * T(s, a))``; the temperature
                 ``T(s, a)`` decays by ``temp_decay`` at each visit.
* ``bql``        Best Possible Q-learning (Jiang, Su & Lu 2023), tabular form:
                 an expected value ``Qe(s, a)`` tracks
                 ``E[r + gamma max Q(s')]`` under the current teammate (a
                 running mean with rate ``alpha_e``, standing in for the
                 paper's small recent buffer), and ``Q`` is pulled towards
                 ``Qe`` with weight 1 when ``Qe > Q`` and ``lam`` otherwise.
                 ``lam = 0`` and ``alpha = 1`` is the paper's
                 ``Q = max(Q, Qe)``. The paper's segmented (deterministic
                 per epoch) teammate exploration is NOT used: epsilon-greedy
                 like the others. To be checked against the paper / code.
* ``jal``        joint-action learner (Claus & Boutilier 1998): sees the
                 teammate's action like TFQ but values my action by the
                 expectation over the teammate's empirical frequencies
                 (control: seeing the action is not what helps).
* ``friendq``    Friend-Q (Littman 2001) on the observed teammate action: TFQ
                 without the count gate (max over every joint pair). In a
                 matrix game the effect map is one-to-one, so it differs from
                 TFQ only through the gate.
* ``tfq``        TFQ (research_notes/dtde_cmdp_survey_2026-12-13/loop/teb_q_v4.md):
                 ``Q(s, a_i, x')`` with ``x'`` the teammate's effect, here the
                 teammate's action seen after the step (in a matrix game the
                 effect map is one-to-one, so TFQ is Friend-Q on the observed
                 effect). Target
                 ``r + gamma * max_{(a', x'') in G(s')} Q(s', a', x'')`` with
                 the count gate ``G = {N >= n_min}`` (all pairs if none
                 passes). Action: among joint pairs within ``eta`` of the
                 best, take the lexicographically smallest joint
                 configuration (agent 0 first), play my component.
                 ``eta = 0`` is plain argmax.

Games: the matrix games of ``jaxmarl.environments.matrix_game`` (climbing,
penalty, partially / fully stochastic climbing) and the two-step lottery
game of Theorem 6 in teb_q_v4.md.

Evaluation is exact: the greedy (epsilon = 0) joint policy is rolled out on
the tabular model and its expected return is computed in closed form.

    python baselines/QLearning/tabular/tabular_coop.py --out research_notes/.../results
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

NA = 3  # actions per agent in every game here


# --------------------------------------------------------------------- games
@dataclass
class Game:
    """Two-agent tabular Markov game with deterministic transitions.

    ``trans[s, a0, a1]`` is the next state (``S`` = terminal); the reward of
    ``(s, a0, a1)`` is ``vals[s, a0, a1, k]`` with probability
    ``probs[s, a0, a1, k]``. Every episode starts in state 0 and lasts at most
    ``horizon`` steps.
    """

    name: str
    trans: np.ndarray  # (S, NA, NA) int
    vals: np.ndarray  # (S, NA, NA, K)
    probs: np.ndarray  # (S, NA, NA, K)
    horizon: int

    @property
    def n_states(self) -> int:
        return self.trans.shape[0]

    def expected_reward(self) -> np.ndarray:
        return (self.vals * self.probs).sum(-1)

    def optimal_return(self, gamma: float = 1.0) -> float:
        """Team optimum (joint action, undiscounted return over the horizon)."""
        S = self.n_states
        er = self.expected_reward()
        V = np.zeros(S + 1)
        for _ in range(self.horizon):
            Qj = er + gamma * V[self.trans]
            V = np.concatenate([Qj.reshape(S, -1).max(-1), [0.0]])
        return float(V[0])


def matrix_game(name: str, cells) -> Game:
    width = max(len(c) for row in cells for c in row)
    vals = np.zeros((1, NA, NA, width), np.float32)
    probs = np.zeros((1, NA, NA, width), np.float32)
    for a in range(NA):
        for b in range(NA):
            c = cells[a][b]
            vals[0, a, b, : len(c)] = c
            probs[0, a, b, : len(c)] = 1.0 / len(c)
    trans = np.ones((1, NA, NA), np.int32)  # -> terminal
    return Game(name, trans, vals, probs, horizon=1)


def lottery_game(C=15.0, q=0.8, H=40.0, K=24.0, p=0.5, P=10.0) -> Game:
    """Theorem 6 family G(q, C, m, H, K, P), n = 2 (teb_q_v4.md Sec. 4.6).

    Actions in state 0: 0 = advance, 1 = retreat, 2 = lottery.
    * an agent that advances alone always costs -P (whatever the other does);
    * any agent plays lottery: +H w.p. p, -K otherwise (mean m), end;
    * both advance: reward 0, go to state 1 (both next to the prey);
    * otherwise (one advances, other retreats: -P; both retreat: 0), end.
    State 1 (any actions): capture, +C w.p. q, else 0, end.
    Coordination is worth gamma*q*C > m = pH - (1-p)K, but H > C.
    """
    S, T = 2, 2
    trans = np.full((S, NA, NA), T, np.int32)
    vals = np.zeros((S, NA, NA, 2), np.float32)
    probs = np.zeros((S, NA, NA, 2), np.float32)
    for a in range(NA):
        for b in range(NA):
            alone = (a == 0) != (b == 0)  # exactly one agent advances
            if a == 2 or b == 2:
                vals[0, a, b] = [H - P * alone, -K - P * alone]
                probs[0, a, b] = [p, 1 - p]
            elif a == 0 and b == 0:
                trans[0, a, b] = 1
                probs[0, a, b] = [1.0, 0.0]
            elif a == 1 and b == 1:
                probs[0, a, b] = [1.0, 0.0]
            else:
                vals[0, a, b] = [-P, 0.0]
                probs[0, a, b] = [1.0, 0.0]
            vals[1, a, b] = [C, 0.0]
            probs[1, a, b] = [q, 1 - q]
    return Game(f"lottery(C={C},q={q},H={H},K={K},p={p},P={P})", trans, vals, probs, horizon=2)


def make_games() -> dict[str, Game]:
    from jaxmarl.environments.matrix_game.matrix_game import _payoff_tables

    games = {}
    t = _payoff_tables(-15.0)
    for g in ["climbing", "partially_stochastic_climbing", "fully_stochastic_climbing"]:
        games[g] = matrix_game(g, t[g])
    for k in [-15.0, -50.0, -100.0]:
        games[f"penalty_k{int(k)}"] = matrix_game(f"penalty_k{int(k)}", _payoff_tables(k)["penalty"])
    games["lottery"] = lottery_game()
    games["lottery_noP"] = lottery_game(P=0.0)  # luck only, no RO pressure
    games["lottery_P30"] = lottery_game(P=30.0)  # luck + strong RO: Thm 6(b)-(d) all bite
    return games


# ---------------------------------------------------------------- algorithms
DEFAULTS = dict(
    gamma=0.99,
    alpha=0.1,
    # hysteretic
    beta=0.01,
    # lenient
    lenient_K=2.0,
    temp_decay=0.995,
    temp_init=1.0,
    # bql
    alpha_e=0.1,
    lam=0.01,
    bql_alpha=0.1,
    # tfq
    n_min=3,
    eta=0.0,
    # credible optimism (TFQ-C, see tabular_mpp.py): KL budget, init-free steps, belief forgetting
    kappa=None,
    step="const",
    lam_b=0.05,
    kappa_backup=True,
)


def _eps_greedy(key, greedy, eps):
    k1, k2 = jax.random.split(key)
    rand = jax.random.randint(k1, (), 0, NA)
    return jnp.where(jax.random.uniform(k2) < eps, rand, greedy)


def _gate_max(Qs, Ns, n_min):
    """max over (a, x) of Q restricted to N >= n_min (all pairs if none)."""
    ok = Ns >= n_min
    any_ok = ok.any()
    masked = jnp.where(ok, Qs, -jnp.inf)
    return jnp.where(any_ok, masked.max(), Qs.max())


def _jal_values(Qs, Ns):
    """Joint-action learner (Claus & Boutilier 1998): E_{x ~ empirical teammate freq.} Q(a, x)."""
    freq = Ns.sum(0)
    freq = jnp.where(freq.sum() > 0, freq / jnp.maximum(freq.sum(), 1.0), 1.0 / NA)
    return Qs @ freq


class Algo:
    """Per-agent tabular learner. Every method acts on ONE agent's tables."""

    def __init__(self, kind: str, S: int, hp: dict):
        self.kind, self.S, self.hp = kind, S, hp

    def init(self):
        S = self.S
        if self.kind in ("tfq", "jal"):
            st = dict(Q=jnp.zeros((S + 1, NA, NA)), N=jnp.zeros((S + 1, NA, NA)))
            if self.hp["kappa"] is not None:
                st["B"] = jnp.ones((S + 1, NA))
            return st
        st = dict(Q=jnp.zeros((S + 1, NA)))
        if self.kind == "lenient":
            st["T"] = jnp.full((S + 1, NA), self.hp["temp_init"])
        if self.kind == "bql":
            st["Qe"] = jnp.zeros((S + 1, NA))
        return st

    # greedy action of agent ``i`` in state s
    def greedy(self, st, s, i):
        if self.kind == "jal":
            return jnp.argmax(_jal_values(st["Q"][s], st["N"][s]))
        if self.kind != "tfq":
            return jnp.argmax(st["Q"][s])
        hp = self.hp
        Q, N = st["Q"][s], st["N"][s]  # (own, other)
        if hp["kappa"] is not None:
            return jnp.argmax(self._cred_values(st, s))
        J = jnp.where(i == 0, Q, Q.T)  # joint table in global (a0, a1) order
        NJ = jnp.where(i == 0, N, N.T)
        ok = NJ >= hp["n_min"]
        ok = jnp.where(ok.any(), ok, True)
        Jm = jnp.where(ok, J, -jnp.inf)
        best = Jm.max()
        cand = (Jm >= best - hp["eta"]).reshape(-1)
        flat = jnp.argmax(cand)  # lexicographically smallest joint config
        a0, a1 = flat // NA, flat % NA
        return jnp.where(i == 0, a0, a1)

    def _cred_values(self, st, s):
        """(NA,) best expectation of Q(s, a, .) within kappa nats of the belief over the teammate."""
        from tabular_mpp import _kl_optimistic

        ok = st["N"][s] >= self.hp["n_min"]
        ok = jnp.where(ok.any(), ok, True)
        logw = jnp.log(st["B"][s])[None, :] + jnp.where(ok, 0.0, -jnp.inf)
        return jax.vmap(_kl_optimistic, (0, 0, None))(logw, st["Q"][s], self.hp["kappa"])

    def update(self, st, key, s, a, x, r, s2, done):
        """One transition seen by this agent: own action a, teammate effect x."""
        hp, g = self.hp, self.hp["gamma"]
        nd = 1.0 - done
        if self.kind == "tfq":
            Q, N = st["Q"], st["N"]
            N = N.at[s, a, x].add(1.0)
            st = dict(st, N=N)
            if hp["kappa"] is not None:
                st["B"] = st["B"].at[s].multiply(1.0 - hp["lam_b"]).at[s, x].add(1.0)
            if hp["kappa"] is not None and hp["kappa_backup"]:
                boot = self._cred_values(st, s2).max()
            else:
                boot = _gate_max(Q[s2], N[s2], hp["n_min"])
            y = r + g * nd * boot
            lr = hp["alpha"]
            if hp["step"] == "initfree":
                lr = jnp.maximum(1.0 / N[s, a, x], lr)
            return dict(st, Q=Q.at[s, a, x].add(lr * (y - Q[s, a, x])))
        if self.kind == "jal":
            Q, N = st["Q"], st["N"]
            N = N.at[s, a, x].add(1.0)
            y = r + g * nd * _jal_values(Q[s2], N[s2]).max()
            Q = Q.at[s, a, x].add(hp["alpha"] * (y - Q[s, a, x]))
            return dict(Q=Q, N=N)
        Q = st["Q"]
        y = r + g * nd * Q[s2].max()
        d = y - Q[s, a]
        if self.kind == "iql":
            return dict(Q=Q.at[s, a].add(hp["alpha"] * d))
        if self.kind == "hysteretic":
            lr = jnp.where(d > 0, hp["alpha"], hp["beta"])
            return dict(Q=Q.at[s, a].add(lr * d))
        if self.kind == "lenient":
            T = st["T"]
            leniency = 1.0 - jnp.exp(-hp["lenient_K"] * T[s, a])
            take = (d > 0) | (jax.random.uniform(key) > leniency)
            Q = Q.at[s, a].add(jnp.where(take, hp["alpha"] * d, 0.0))
            T = T.at[s, a].multiply(hp["temp_decay"])
            return dict(Q=Q, T=T)
        if self.kind == "bql":
            Qe = st["Qe"]
            Qe = Qe.at[s, a].add(hp["alpha_e"] * (y - Qe[s, a]))
            gap = Qe[s, a] - Q[s, a]
            w = jnp.where(gap > 0, 1.0, hp["lam"])
            Q = Q.at[s, a].add(hp["bql_alpha"] * w * gap)
            return dict(Q=Q, Qe=Qe)
        raise ValueError(self.kind)


# --------------------------------------------------------------- simulation
def build_runner(game: Game, algo: Algo, n_episodes: int, eps_start, eps_finish, eps_frac, n_evals):
    trans = jnp.asarray(game.trans)
    vals = jnp.asarray(game.vals)
    logp = jnp.log(jnp.asarray(game.probs) + 1e-30)
    exp_r = jnp.asarray(game.expected_reward())
    S, Hz = game.n_states, game.horizon
    decay_eps = max(1, int(eps_frac * n_episodes))
    eval_every = n_episodes // n_evals
    agents = jnp.arange(2)

    def act_all(st, s, key, eps):
        keys = jax.random.split(key, 2)
        greedy = jax.vmap(algo.greedy, in_axes=(0, None, 0))(st, s, agents)
        return jax.vmap(_eps_greedy, in_axes=(0, 0, None))(keys, greedy, eps)

    def eval_greedy(st):
        """Expected (undiscounted) return of the greedy joint policy + its first joint action."""

        def body(c, _):
            s, ret, alive = c
            acts = jax.vmap(algo.greedy, in_axes=(0, None, 0))(st, s, agents)
            ret = ret + alive * exp_r[jnp.minimum(s, S - 1), acts[0], acts[1]]
            s2 = trans[jnp.minimum(s, S - 1), acts[0], acts[1]]
            alive = alive * (s2 < S)
            return (jnp.where(s2 < S, s2, S), ret, alive), acts

        (_, ret, _), acts = jax.lax.scan(body, (jnp.array(0), 0.0, 1.0), None, length=Hz)
        return ret, acts[0]

    def episode(carry, ep):
        st, key = carry
        frac = jnp.minimum(ep / decay_eps, 1.0)
        eps = eps_start + frac * (eps_finish - eps_start)

        def step(c, _):
            st, s, alive, key = c
            key, ka, kr, ku = jax.random.split(key, 4)
            sc = jnp.minimum(s, S - 1)
            acts = act_all(st, sc, ka, eps)
            k = jax.random.categorical(kr, logp[sc, acts[0], acts[1]])
            r = vals[sc, acts[0], acts[1], k]
            s2 = trans[sc, acts[0], acts[1]]
            done = (s2 >= S).astype(jnp.float32)
            ukeys = jax.random.split(ku, 2)
            others = acts[::-1]  # teammate's action = effect x' (TFQ only uses it)
            new = jax.vmap(algo.update, in_axes=(0, 0, None, 0, 0, None, None, None))(
                st, ukeys, sc, acts, others, r, s2, done
            )
            st = jax.tree.map(lambda n, o: jnp.where(alive > 0, n, o), new, st)
            return (st, s2, alive * (1.0 - done), key), r * alive

        (st, _, _, key), rs = jax.lax.scan(step, (st, jnp.array(0), 1.0, key), None, length=Hz)
        out = jax.lax.cond(
            (ep + 1) % eval_every == 0,
            lambda: eval_greedy(st),
            lambda: (jnp.nan, jnp.full((2,), -1, jnp.int32)),
        )
        return (st, key), (rs.sum(), out[0], out[1])

    def run(key):
        st = jax.vmap(lambda _: algo.init())(agents)
        (st, _), (train_ret, ev_ret, ev_act) = jax.lax.scan(episode, (st, key), jnp.arange(n_episodes))
        idx = jnp.arange(eval_every - 1, n_episodes, eval_every)
        return train_ret, ev_ret[idx], ev_act[idx], st

    return jax.jit(jax.vmap(run))


# family -> {variant name: hyper-parameter overrides}. Every variant is run;
# the summary reports, per family, the ONE variant with the best mean
# fraction of optimal seeds over all games (no per-game tuning).
FAMILIES = {
    "iql": {"iql": {}},
    "jal": {"jal": {}},  # sees the teammate's action, expectation instead of optimism
    "hysteretic": {
        "hyst_b0.01": dict(beta=0.01),
        "hyst_b0.05": dict(beta=0.05),
    },
    "lenient": {
        "len_T1_d0.9995": dict(temp_init=1.0, temp_decay=0.9995),
        "len_T50_d0.995": dict(temp_init=50.0, temp_decay=0.995),
        "len_T50_d0.999": dict(temp_init=50.0, temp_decay=0.999),
        "len_T50_d0.9995": dict(temp_init=50.0, temp_decay=0.9995),
        "len_T50_d0.9998": dict(temp_init=50.0, temp_decay=0.9998),
    },
    "bql": {
        "bql_l0.01": dict(lam=0.01),
        "bql_l0.1": dict(lam=0.1),
        "bql_max": dict(lam=0.0, bql_alpha=1.0, alpha_e=0.02),  # Q = max(Q, Qe)
    },
    "friendq": {"friendq": dict(n_min=0)},  # Friend-Q (Littman 2001): TFQ without the count gate
    "tfq_if": {"tfq_if": dict(step="initfree")},
    "cred": {
        "cred_k0.69": dict(step="initfree", kappa=0.693),
        "cred_k0.2": dict(step="initfree", kappa=0.2),
        "cred_k1.6": dict(step="initfree", kappa=1.609),
        "credact_k0.69": dict(step="initfree", kappa=0.693, kappa_backup=False),
    },
    "tfq": {
        "tfq": dict(eta=0.0),  # plain argmax
        "tfq_lex": dict(eta=0.5),  # configuration convention
    },
}
ALGOS = {v: ("tfq" if f in ("friendq", "tfq_if", "cred") else f, o) for f, vs in FAMILIES.items() for v, o in vs.items()}
FAMILY_OF = {v: f for f, vs in FAMILIES.items() for v in vs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="research_notes/dtde_cmdp_survey_2026-12-13/experiments/tabular_matrix")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--episodes", type=int, default=10000)
    ap.add_argument("--eps_start", type=float, default=1.0)
    ap.add_argument("--eps_finish", type=float, default=0.05)
    ap.add_argument("--eps_frac", type=float, default=0.5)
    ap.add_argument("--evals", type=int, default=50)
    ap.add_argument("--games", default="all")
    ap.add_argument("--algos", default="all")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    games = make_games()
    gsel = list(games) if args.games == "all" else args.games.split(",")
    asel = list(ALGOS) if args.algos == "all" else args.algos.split(",")

    results = {}
    for gname in gsel:
        game = games[gname]
        opt = game.optimal_return()
        results[gname] = dict(optimal=opt, desc=game.name, algos={})
        for aname in asel:
            kind, over = ALGOS[aname]
            hp = {**DEFAULTS, **over}
            algo = Algo(kind, game.n_states, hp)
            runner = build_runner(game, algo, args.episodes, args.eps_start, args.eps_finish, args.eps_frac, args.evals)
            t0 = time.time()
            keys = jax.random.split(jax.random.PRNGKey(0), args.seeds)
            train_ret, ev_ret, ev_act, _ = jax.block_until_ready(runner(keys))
            ev_ret, ev_act = np.asarray(ev_ret), np.asarray(ev_act)
            final = ev_ret[:, -1]
            first_acts = ev_act[:, -1]  # final greedy joint action at state 0
            joint_counts = {}
            for a0, a1 in first_acts.tolist():
                joint_counts[f"{a0}{a1}"] = joint_counts.get(f"{a0}{a1}", 0) + 1
            results[gname]["algos"][aname] = dict(
                hp=hp,
                final_mean=float(final.mean()),
                final_se=float(final.std(ddof=1) / np.sqrt(len(final))),
                frac_optimal=float((np.abs(final - opt) < 1e-3).mean()),
                final_joint_counts=dict(sorted(joint_counts.items())),
                curve_mean=ev_ret.mean(0).tolist(),
                curve_frac_opt=(np.abs(ev_ret - opt) < 1e-3).mean(0).tolist(),
                seconds=time.time() - t0,
            )
            r = results[gname]["algos"][aname]
            print(
                f"{gname:32s} {aname:11s} final {r['final_mean']:7.2f} ± {r['final_se']:.2f}"
                f"  opt {opt:6.2f}  %opt {100 * r['frac_optimal']:5.1f}  joint {r['final_joint_counts']}",
                flush=True,
            )

    meta = dict(vars(args), defaults=DEFAULTS, families=FAMILIES)
    (out / "results.json").write_text(json.dumps(dict(meta=meta, results=results), indent=1))
    write_table(results, asel, out / "summary.md", args)
    plot(results, asel, out, args)


def family_best(results, asel):
    """Per family, the variant with the best mean fraction of optimal seeds over all games."""
    best = {}
    for f, vs in FAMILIES.items():
        vs = [v for v in vs if v in asel]
        if vs:
            best[f] = max(vs, key=lambda v: np.mean([R["algos"][v]["frac_optimal"] for R in results.values()]))
    return best


def write_table(results, asel, path, args):
    lines = [
        "# Tabular comparison on cooperative matrix games",
        "",
        f"{args.seeds} seeds, {args.episodes} episodes, epsilon {args.eps_start} -> {args.eps_finish} "
        f"linearly over the first {int(100 * args.eps_frac)}% of episodes (same for every algorithm).",
        "Cell: expected return of the final greedy joint policy, mean ± SE / % seeds optimal.",
        "",
    ]
    rows = ["| game | optimum | " + " | ".join(asel) + " |", "|---|---|" + "---|" * len(asel)]
    for g, R in results.items():
        cells = []
        for a in asel:
            r = R["algos"][a]
            cells.append(f"{r['final_mean']:.2f} ± {r['final_se']:.2f} / {100 * r['frac_optimal']:.0f}%")
        rows.append(f"| {g} | {R['optimal']:.2f} | " + " | ".join(cells) + " |")
    fam_best = family_best(results, asel)
    lines += ["", "## One configuration per family (best mean % optimal over all games)", ""]
    lines += ["| game | optimum | " + " | ".join(f"{f} ({v})" for f, v in fam_best.items()) + " |",
              "|---|---|" + "---|" * len(fam_best)]
    for g, R in results.items():
        cells = [f"{R['algos'][v]['final_mean']:.2f} / {100 * R['algos'][v]['frac_optimal']:.0f}%" for v in fam_best.values()]
        lines.append(f"| {g} | {R['optimal']:.2f} | " + " | ".join(cells) + " |")
    lines += ["", "## All variants", ""] + rows
    lines += ["", "Final greedy joint action at the start state (count over seeds):", ""]
    for g, R in results.items():
        lines.append(f"- **{g}**: " + "; ".join(f"{a} {R['algos'][a]['final_joint_counts']}" for a in asel))
    path.write_text("\n".join(lines) + "\n")


def plot(results, asel, out, args):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    n = len(results)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
    best = family_best(results, asel)
    for ax, (g, R) in zip(axes.flat, results.items()):
        for f, a in best.items():
            c = R["algos"][a]["curve_frac_opt"]
            x = np.linspace(args.episodes / len(c), args.episodes, len(c))
            ax.plot(x, c, label=f"{f} ({a})", lw=2.2 if f == "tfq" else 1.4)
        ax.set_title(g, fontsize=9)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("episodes")
        ax.set_ylabel("frac. seeds optimal")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "frac_optimal.png", dpi=120)


if __name__ == "__main__":
    main()
