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
    def __init__(self, map_size=4, penalty=1.0, episode_limit=100, dynamics="D", reward_shift=0.0, slip=0.0):
        self.slip = float(slip)  # each predator's move is replaced by STAY with this probability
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
        k_prey, k_resp, k_slip = jax.random.split(key, 3)
        prey_act = jax.random.randint(k_prey, (1,), 0, NA)
        pred_acts = jnp.where(jax.random.uniform(k_slip, (2,)) < self.slip, STAY, pred_acts)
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

    def afterstate_table(self):
        """(S, 2, NA, NA) int: index of the afterstate (predators' cells after the move,
        prey still on its old cell) when agent i is displaced by d_own and its teammate
        by x. Pure geometry (cell + displacement), not a model of who gets blocked.
        Off-grid entries are clipped; they are never used (never observed)."""
        m, C = self.m, self.C
        s = np.arange(self.S)
        cells = np.stack([s // (C * C), (s // C) % C], -1)  # (S, 2)
        mv = np.asarray(_MOVES)
        r = cells // m
        c = cells % m
        nr = np.clip(r[:, :, None] + mv[None, None, :, 0], 0, m - 1)  # (S, 2, NA)
        nc = np.clip(c[:, :, None] + mv[None, None, :, 1], 0, m - 1)
        nxt = nr * m + nc  # next cell of predator j under displacement d
        zt = np.zeros((self.S, 2, NA, NA), np.int32)
        prey = s % C
        for i in range(2):
            own, mate = nxt[:, i, :, None], nxt[:, 1 - i, None, :]
            c0, c1 = (own, mate) if i == 0 else (mate, own)
            zt[:, i] = c0 * C * C + c1 * C + prey[:, None, None]
        return zt

    def kinematics_tables(self, conf):
        """Known predator kinematics from each agent's view: FE[s, i, a_i, x] = the
        teammate displacement x is jointly feasible with a_i; DK[s, i, a_i, x] = agent
        i's own displacement in that case. (Oracle for the feasible set F(s, a_i).)"""
        d = self.displacement_table(conf)  # (S, NA, NA, 2)
        fe = np.zeros((self.S, 2, NA, NA), bool)
        dk = np.zeros((self.S, 2, NA, NA), np.int32)
        s = np.arange(self.S)
        for a0 in range(NA):
            for a1 in range(NA):
                d0, d1 = d[:, a0, a1, 0], d[:, a0, a1, 1]
                fe[s, 0, a0, d1] = True
                dk[s, 0, a0, d1] = d0
                fe[s, 1, a1, d0] = True
                dk[s, 1, a1, d0] = d1
        return fe, dk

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

    def optimum(self, conf, plan_slip=None, plan_gamma=None):
        """Finite-horizon team-optimal expected return from the uniform start (MPP-D).

        With slip the backup averages over which predators are replaced by STAY. `plan_slip`
        (default: the true slip) is the slip the planner believes in: plan_slip=0 gives the
        return, under the true slip, of the plan that is optimal when nobody slips. `plan_gamma`
        makes the planner stationary and discounted (what a Q-learner with that discount converges
        to) instead of finite-horizon; the score is always the undiscounted H-step return."""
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
        def backup(V, p, g=1.0):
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
            q = (rew + g * cont).mean(-1)  # prey move uniform; (S, A, A)
            if p:  # each predator's move is replaced by STAY with probability p, independently
                q = ((1 - p) ** 2 * q + p * (1 - p) * (q[:, STAY, None, :] + q[:, :, STAY, None])
                     + p * p * q[:, STAY, STAY, None, None])
            return q.reshape(S, -1)

        V = np.zeros(S)
        Vp = np.zeros(S)  # the planner's own recursion when it believes in another slip
        ps = self.slip if plan_slip is None else plan_slip
        if plan_gamma is not None:
            for _ in range(5000):
                Vn = np.where(valid, backup(Vp, ps, plan_gamma).max(-1), 0.0)
                done = np.abs(Vn - Vp).max() < 1e-10
                Vp = Vn
                if done:
                    break
            pick = backup(Vp, ps, plan_gamma).argmax(-1)
            for _ in range(self.H):
                V = np.where(valid, backup(V, self.slip)[np.arange(S), pick], 0.0)
            return float(V[valid].mean())
        for _ in range(self.H):
            Qt = backup(V, self.slip)
            if plan_slip is None:
                V = np.where(valid, Qt.max(-1), 0.0)
            else:
                Qp = backup(Vp, plan_slip)
                Vp = np.where(valid, Qp.max(-1), 0.0)
                V = np.where(valid, Qt[np.arange(S), Qp.argmax(-1)], 0.0)
        return float(V[valid].mean())


# ------------------------------------------------------------- algorithms
DEFAULTS = dict(
    beta_w=1.0,  # afterstate learners: step multiplier for negative TD errors (<1 = optimism over outcomes too)
    follow="none",  # afterstate learners: agent 1 answers agent 0's predicted effect ("mode" or "kl"); agent 0 stays optimistic
    drop=0.0,  # each agent skips a value update with this probability (makes the two tables differ)
    mate="max",  # afterstate learners: "max" over the teammate's effect (Friend) or "mean" under its observed frequencies (JAL)
    center=0.0,  # reward centering rate (0 = off): rbar += center * alpha * TD error
    own="freq",  # afterstate learners, own displacement: "freq" expectation over the counts; "mode" usual
    # displacement only; "sym" expectation, and the same execution noise assumed for the teammate
    kauto=False,  # ordered response: KL radius from the prediction's hit rate at s instead of a fixed kappa
    prior=0.0,  # ordered response: pseudo-count on the follower's own prediction of the leader (0 = history only)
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
    step="const",  # "initfree": alpha_N = max(1/N, alpha), the first sample overwrites the initial value
    kappa=None,  # KL budget (nats) of optimism about the teammate around its observed behaviour; None = max
    lam_b=0.05,  # forgetting rate of the recency-weighted belief over the teammate's effect
    kappa_backup=True,  # False: bootstrap with the plain max (stationary target), kappa only when acting
    feas="count",  # feasible (a, x') pairs: "count" = seen at least n_min times at s; "known" = kinematics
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
    # TFQ with init-free step sizes (ablation of the step rule alone)
    "tfq_if": {"tfq_if": ("joint", dict(xsrc="disp", n_min=1, step="initfree"))},
    # credible optimism: max over teammate-effect distributions within kappa nats of the belief
    "cred": {
        "cred_k0.69": ("joint", dict(xsrc="disp", n_min=1, step="initfree", kappa=0.693)),
        "cred_k1.6": ("joint", dict(xsrc="disp", n_min=1, step="initfree", kappa=1.609)),
        "cred_k0.2": ("joint", dict(xsrc="disp", n_min=1, step="initfree", kappa=0.2)),
        "cred_k0.69_const": ("joint", dict(xsrc="disp", n_min=1, kappa=0.693)),
        # stationary TFQ target (max backup); credibility only in the action rule
        "credact_k0.69": ("joint", dict(xsrc="disp", n_min=1, step="initfree", kappa=0.693, kappa_backup=False)),
        "credact_k0.2": ("joint", dict(xsrc="disp", n_min=1, step="initfree", kappa=0.2, kappa_backup=False)),
        "credact_k1.6": ("joint", dict(xsrc="disp", n_min=1, step="initfree", kappa=1.609, kappa_backup=False)),
    },
    # afterstate TFQ: one value per next configuration W(z), shared by every (s, a, x') leading to it
    "atfq": {
        "atfq": ("after", dict(xsrc="disp", n_min=1, step="initfree")),
        "atfq_const": ("after", dict(xsrc="disp", n_min=1)),
        "atfq_F": ("after", dict(xsrc="disp", step="initfree", feas="known")),  # known kinematics
    },
    "tfq_F": {
        "tfq_F": ("joint", dict(xsrc="disp", step="initfree", feas="known")),
    },
    "tfq": {
        "tfq": ("joint", dict(xsrc="disp", n_min=1)),
        "tfq_lex": ("joint", dict(xsrc="disp", n_min=1, lex=True, eta=0.05)),
        "tfq_lex_e0": ("joint", dict(xsrc="disp", n_min=1, lex=True, eta=0.0)),  # exact ties only
        "tfq_lex_e0.005": ("joint", dict(xsrc="disp", n_min=1, lex=True, eta=0.005)),
    },
}
ALGOS = {v: spec for vs in FAMILIES.values() for v, spec in vs.items()}


class Algo:
    def __init__(self, kind, S, hp, zt=None, fe=None, dk=None):
        self.kind, self.S, self.hp, self.zt, self.fe, self.dk = kind, S, hp, zt, fe, dk

    def init(self):
        return dict(self._init(), rbar=jnp.zeros(()))

    def _init(self):
        S = self.S
        q0 = self.hp["q_init"]
        if self.kind == "after":
            return dict(
                W=jnp.full((S,), q0),  # afterstate values
                Nw=jnp.zeros((S,), jnp.int32),
                B=jnp.zeros((S, NA)),  # recency-weighted counts of the teammate's effect at s
                N=jnp.zeros((S, NA, NA), jnp.int32),  # which (a, x') pairs were seen at s (gate)
                # how often each own displacement followed (s, a, x'): the agent's model of its own
                # kinematics. Deterministic moves give one-hot rows; with slip the value of an own
                # action is the expectation over its own displacement.
                D=jnp.zeros((S, NA, NA, NA), jnp.float32),
                **({"H": jnp.zeros((S, 2))} if self.hp["follow"] == "hit" else {}),
                # own execution noise, pooled over states: G[modal displacement, actual displacement]
                **({"G": jnp.zeros((NA, NA))} if self.hp["own"] == "sym" else {}),
            )
        if self.kind in ("joint", "jal"):
            st = dict(Q=jnp.full((S, NA, NA), q0), N=jnp.zeros((S, NA, NA), jnp.int32))
            if self.hp["kappa"] is not None or self.hp["follow"] != "none":
                # recency-weighted counts of the teammate's effect at s
                st["B"] = jnp.ones((S, NA)) * (self.hp["follow"] == "none")
            if self.hp["follow"] == "hit":
                st["H"] = jnp.zeros((S, 2))
            return st
        st = dict(Q=jnp.full((S, NA), q0))
        if self.kind == "lenient":
            st["T"] = jnp.full((S, NA), self.hp["temp_init"])
        if self.kind == "bql":
            st["Qe"] = jnp.zeros((S, NA))
        return st

    def _ok(self, N, mm, s=None, i=0):
        if self.hp["feas"] == "known":
            return self.fe[s, i]
        ok = N >= self.hp["n_min"]
        if self.hp["mask"] == "marginal":
            ok = ok & mm[None, :]
        if self.kind == "after":  # no pair known at s: handled by the callers (same rule for both agents)
            return ok
        return jnp.where(ok.any(), ok, True)

    def action_values(self, st, s, mm, backup=False, i=0):
        """(NA,) value of each own action for a joint learner: max over the teammate's
        effect (Friend-Q / TFQ), or the best expectation within kappa nats of the belief."""
        ok = self._ok(st["N"][s], mm, s, i)
        Q = st["Q"][s]
        if self.hp["kappa"] is None or self.hp["follow"] != "none" or (backup and not self.hp["kappa_backup"]):
            return jnp.where(ok, Q, -jnp.inf).max(-1)
        logw = jnp.log(st["B"][s])[None, :] + jnp.where(ok, 0.0, -jnp.inf)  # (own, x)
        return jax.vmap(_kl_optimistic, (0, 0, None))(logw, Q, self.hp["kappa"])

    def after_values(self, st, s, i, mm):
        """(NA,) max over the teammate's effect of the value of the resulting afterstate."""
        vals, _, ok = self.after_table(st, s, i, mm)
        if self.hp["mate"] == "mean":  # control: expectation under the teammate's observed effects at s
            w = jnp.where(ok, st["N"][s].sum(0)[None, :] + 1e-3, 0.0)
            return jnp.sum(w * jnp.where(ok, vals, 0.0), -1) / jnp.maximum(w.sum(-1), 1e-9) + jnp.where(ok.any(-1), 0.0, -jnp.inf)
        return vals.max(-1)

    def after_table(self, st, s, i, mm):
        """(NA, NA) afterstate value of each (own action, teammate effect), -inf where the pair
        is not in the feasible set; the afterstate indices; the feasibility mask."""
        ok = self._ok(st["N"][s], mm, s, i)
        if self.hp["feas"] == "known":
            z = self.zt[s, i, self.dk[s, i], jnp.arange(NA)[None, :]]  # (own action, x) -> afterstate
            return jnp.where(ok, st["W"][z], -jnp.inf), z, ok
        cnt = st["D"][s]  # (own action, x, own displacement)
        tot = cnt.sum(-1, keepdims=True)
        p = jnp.where(cnt == tot, 1.0, cnt / jnp.maximum(tot, 1.0))  # exact one-hot rows when deterministic
        Wd = st["W"][self.zt[s, i]]  # (own displacement, x)
        if self.hp["own"] == "mode":  # control: ignore own execution noise, use the usual displacement
            p = jax.nn.one_hot(jnp.argmax(cnt, -1), NA)
        vals = jnp.einsum("axd,dx->ax", p, Wd)
        if self.hp["own"] == "sym":
            # Be as realistic about the teammate's execution as about one's own: the teammate
            # is assumed to miss its intended effect x' the way this agent misses its own usual
            # displacement (homogeneous agents). U(a, x') = sum_x nu(x | x') vals(a, x) over the
            # effects x seen with a. Both agents then value a joint intent the same way.
            G = st["G"]
            nu = jnp.where(G.sum(-1, keepdims=True) > 0, G / jnp.maximum(G.sum(-1, keepdims=True), 1.0), jnp.eye(NA))
            w = nu[None, :, :] * ok[:, None, :]  # (a, intended x', actual x)
            mix = (w * jnp.where(ok, vals, 0.0)[:, None, :]).sum(-1) / jnp.maximum(w.sum(-1), 1e-9)
            vals = jnp.where(w.sum(-1) > 0, mix, vals)
        z = self.zt[s, i, jnp.argmax(cnt, -1), jnp.arange(NA)[None, :]]  # most frequent afterstate
        return jnp.where(ok, vals, -jnp.inf), z, ok

    def value(self, st, s, mm, i=0):
        """max_a' bootstrap value at s (mm: (NA,) marginal mask of the teammate's displacements)."""
        if self.kind == "after":
            return self.after_values(st, s, i, mm).max()
        if self.kind == "joint":
            return self.action_values(st, s, mm, backup=True, i=i).max()
        if self.kind == "jal":
            return _jal(st["Q"][s], st["N"][s]).max()
        return st["Q"][s].max()

    def _hit(self, st, s, x, vals):
        """Recency-weighted record at s of whether the teammate's observed effect x was the one
        this agent's own table predicted for it (hits, visits). The prediction is made with the
        values held at that moment, so a stale history is not mistaken for a disagreement."""
        col = vals.max(0)
        xhat = jnp.argmax(col >= col.max() - self.hp["eta"])
        add = jnp.stack([(x == xhat) * 1.0, 1.0]) * (col.max() > -jnp.inf)
        return st["H"].at[s].multiply(1.0 - self.hp["lam_b"]).at[s].add(add)

    def greedy(self, st, s, i, keys, mm):
        """keys: (NA, NA) global configuration key of (a0, a1) at s."""
        hp = self.hp
        if self.kind == "jal":
            return jnp.argmax(_jal(st["Q"][s], st["N"][s]))
        if self.kind in ("after", "joint") and hp["follow"] != "none":
            # ordered response: the agent with the smaller index leads with the plain optimistic
            # argmax; the other one answers the effect it predicts for the leader at s
            if self.kind == "after":
                vals, _, ok = self.after_table(st, s, i, mm)  # (own action, leader effect)
            else:
                ok = self._ok(st["N"][s], mm, s, i)
                vals = jnp.where(ok, st["Q"][s], -jnp.inf)
            # leader: first own action within eta of its best (eta = 0 is the plain argmax). The
            # threshold is private to the leader; nobody else has to agree on it.
            own = vals.max(-1)
            lead = jnp.argmax(own >= own.max() - hp["eta"])
            b = st["B"][s]
            kappa = hp["kappa"]
            if hp["prior"] > 0:
                # The follower first predicts the leader from its OWN table: the effect the leader
                # would produce if it held the same values. Observed effects (b) only correct that
                # prediction. Ties are broken by the smallest effect index on both sides, so the
                # leader picks, among its best actions, the one with the smallest own displacement.
                col = vals.max(0)  # best value reachable for each leader effect
                xhat = jnp.argmax(col >= col.max() - hp["eta"])
                if hp["follow"] != "hit":
                    b = b + hp["prior"] * (jnp.arange(NA) == xhat) * (col.max() > -jnp.inf)
                if hp["kauto"]:
                    # radius from how well the prediction has held at s: an effect keeps the
                    # follower's full hope only if it is at least as frequent as the prediction's
                    # misses. Prediction always right -> Friend; often wrong -> follow the history.
                    bt = (b + 0.2) / (b + 0.2).sum()
                    kappa = -jnp.log(jnp.maximum(1.0 - bt[xhat], 1e-6))
                if self.kind == "after":
                    # own displacement of every (own action, teammate effect) cell; the leader takes
                    # the action that can realise the smallest own displacement among its best cells
                    # (the same set of effects the follower ranks, when the two tables are equal)
                    if hp["feas"] == "known":
                        dcell = self.dk[s, i]
                    else:
                        dcell = jnp.argmax(st["D"][s], -1)
                    cand = vals >= vals.max() - hp["eta"]
                    lead = jnp.argmin(jnp.where(cand, dcell * NA + jnp.arange(NA)[:, None], BIG)) // NA
            if hp["follow"] == "hit":
                # Trust the own-table prediction as far as it has been right at s (rho), and the
                # observed history for the rest: p = rho * [x = xhat] + (1 - rho) * b_hist.
                h = st["H"][s]
                rho = (h[0] + hp["prior"]) / jnp.maximum(h[1] + hp["prior"], 1e-9)
                rho = jnp.where(b.sum() > 0, rho, 1.0)
                p = rho * (jnp.arange(NA) == xhat) + (1.0 - rho) * b / jnp.maximum(b.sum(), 1e-9)
                logw = jnp.log(p + 1e-4)[None, :] + jnp.where(ok, 0.0, -jnp.inf)
                if kappa:
                    v = jax.vmap(_kl_optimistic, (0, 0, None))(logw, jnp.where(ok, vals, 0.0), kappa)
                else:  # plain expectation under p over the effects possible with each own action
                    pw = jnp.where(ok, (p + 1e-4)[None, :], 0.0)
                    v = (pw * jnp.where(ok, vals, 0.0)).sum(-1) / jnp.maximum(pw.sum(-1), 1e-9)
                ans = jnp.argmax(jnp.where(ok.any(-1), v, -jnp.inf))
            elif hp["follow"] == "mode":
                resp = vals[:, jnp.argmax(b)]
                ans = jnp.where((b.sum() > 0) & (resp.max() > -jnp.inf), jnp.argmax(resp), lead)
            else:  # "kl": best expectation within kappa nats of the predicted distribution
                logw = jnp.log(b + 0.2)[None, :] + jnp.where(ok, 0.0, -jnp.inf)
                v = jax.vmap(_kl_optimistic, (0, 0, None))(logw, jnp.where(ok, vals, 0.0), kappa)
                ans = jnp.argmax(jnp.where(ok.any(-1), v, -jnp.inf))
            return jnp.where(i == 0, lead, ans)
        if self.kind == "after":
            if not hp["lex"]:
                return jnp.argmax(self.after_values(st, s, i, mm))
            # convention: among afterstates within eta of the best, aim at the one with the
            # smallest index (an afterstate index is the same number for both agents)
            vals, z, _ = self.after_table(st, s, i, mm)
            cand = vals >= vals.max() - hp["eta"]
            return jnp.argmin(jnp.where(cand, z, BIG).reshape(-1)) // NA
        if self.kind != "joint":
            return jnp.argmax(st["Q"][s])
        if not hp["lex"]:
            return jnp.argmax(self.action_values(st, s, mm, i=i))
        Qm = jnp.where(self._ok(st["N"][s], mm), st["Q"][s], -jnp.inf)  # (own, x)
        k = jnp.where(i == 0, keys, keys.T)  # (own, x)
        cand = Qm >= Qm.max() - hp["eta"]
        return jnp.argmin(jnp.where(cand, k, BIG).reshape(-1)) // NA

    def update(self, st, key, s, a, x, r, s2, mm2, i=0, dself=0, mm=None):
        """One TD update. With reward centering (Naik et al. 2024, value-based form) the agent
        subtracts its own running estimate rbar of the reward rate, which removes the common
        offset r/(1-gamma) from every value and leaves the greedy policy unchanged."""
        c = self.hp["center"]
        new, delta = self._update(st, key, s, a, x, r - st["rbar"] if c else r, s2, mm2, i, dself, mm)
        return dict(new, rbar=st["rbar"] + c * self.hp["alpha"] * delta)

    def _update(self, st, key, s, a, x, r, s2, mm2, i=0, dself=0, mm=None):
        hp, g = self.hp, self.hp["gamma"]
        if self.kind == "after":
            # writes before reads on N, D, Nw (see the note on table copies below)
            N = st["N"].at[s, a, x].add(1)
            D = st["D"].at[s, a, x, dself].add(1.0)
            z = self.zt[s, i, dself, x]
            Nw = st["Nw"].at[z].add(1)
            B = st["B"].at[s].multiply(1.0 - hp["lam_b"]).at[s, x].add(1.0)
            st = dict(st, N=N, D=D, Nw=Nw, B=B)
            if hp["own"] == "sym":  # cells seen at least 3 times: their usual displacement is reliable
                c = D[s, a, x]
                st["G"] = st["G"].at[jnp.argmax(c), dself].add((c.sum() >= 3) * 1.0)
            if hp["follow"] == "hit":  # counts of this step are already in (cheaper than copying the tables)
                st["H"] = self._hit(st, s, x, self.after_table(st, s, i, mm)[0])
            W = st["W"]
            v2 = self.value(st, s2, mm2, i)
            # nothing known at s2 yet: bootstrap from this afterstate's own value. The rule
            # uses no geometry and is the same for both agents, so their tables stay equal.
            y = r + g * jnp.where(v2 > -jnp.inf, v2, W[z])
            lr = hp["alpha"]
            if hp["step"] == "initfree":
                lr = jnp.maximum(1.0 / Nw[z], lr)
            lr = jnp.where(y < W[z], hp["beta_w"] * lr, lr)
            lr = jnp.where(jax.random.uniform(key) < hp["drop"], 0.0, lr)
            return dict(st, W=W.at[z].add(lr * (y - W[z]))), y - W[z]
        if self.kind in ("joint", "jal"):
            # count first, then read the counts: reading N before writing it
            # makes XLA copy the whole table every step (15x slower)
            N = st["N"].at[s, a, x].add(1)
            st = dict(st, N=N)
            if self.kind == "joint" and (hp["kappa"] is not None or hp["follow"] != "none"):
                st["B"] = st["B"].at[s].multiply(1.0 - hp["lam_b"]).at[s, x].add(1.0)
            if hp["follow"] == "hit":
                st["H"] = self._hit(st, s, x, jnp.where(self._ok(N[s], mm, s, i), st["Q"][s], -jnp.inf))
            y = r + g * self.value(st, s2, mm2, i)
            Q = st["Q"]
            lr = hp["alpha"]
            if hp["step"] == "initfree":
                lr = jnp.maximum(1.0 / N[s, a, x], lr)
            lr = jnp.where(jax.random.uniform(key) < hp["drop"], 0.0, lr)
            return dict(st, Q=Q.at[s, a, x].add(lr * (y - Q[s, a, x]))), y - Q[s, a, x]
        y = r + g * self.value(st, s2, mm2)
        Q = st["Q"]
        d = y - Q[s, a]
        if self.kind == "iql":
            return dict(Q=Q.at[s, a].add(hp["alpha"] * d)), d
        if self.kind == "hysteretic":
            return dict(Q=Q.at[s, a].add(jnp.where(d > 0, hp["alpha"], hp["beta"]) * d)), d
        if self.kind == "lenient":
            # decay first, then read (old T = new T / decay): read-before-write copies the table
            T = st["T"].at[s, a].multiply(hp["temp_decay"])
            len_ = 1.0 - jnp.exp(-hp["lenient_K"] * T[s, a] / hp["temp_decay"])
            take = (d > 0) | (jax.random.uniform(key) > len_)
            return dict(Q=Q.at[s, a].add(jnp.where(take, hp["alpha"] * d, 0.0)), T=T), d
        if self.kind == "bql":
            Qe = st["Qe"].at[s, a].add(hp["alpha_e"] * (y - st["Qe"][s, a]))
            gap = Qe[s, a] - Q[s, a]
            return dict(Q=Q.at[s, a].add(hp["bql_alpha"] * jnp.where(gap > 0, 1.0, hp["lam"]) * gap), Qe=Qe), d
        raise ValueError(self.kind)


def _kl_optimistic(logw, q, kappa, iters=24):
    """max_p E_p[q]  s.t.  KL(p || w) <= kappa, over the support of w (logw = -inf outside).

    The maximiser is the exponential tilt p ~ w exp(q / tau); tau is found by
    bisection. If moving all mass onto the best supported value costs at most
    kappa nats, the result is that value (Friend-Q on the support); kappa = 0
    gives the expectation under w (a joint-action learner).
    """
    supp = logw > -jnp.inf
    lw = jnp.where(supp, logw, 0.0)
    lw = lw - jax.nn.logsumexp(jnp.where(supp, lw, -jnp.inf))
    qs = jnp.where(supp, q, 0.0)
    m = jnp.where(supp, q, -jnp.inf).max()
    lo_q = jnp.where(supp, q, jnp.inf).min()
    top = supp & (q >= m - 1e-9)
    cost_top = -jax.nn.logsumexp(jnp.where(top, lw, -jnp.inf))
    scale = m - lo_q + 1e-6

    def tilt(logt):
        z = jnp.where(supp, lw + (qs - m) / (scale * jnp.exp(logt)), -jnp.inf)
        logp = z - jax.nn.logsumexp(z)
        p = jnp.where(supp, jnp.exp(logp), 0.0)
        kl = jnp.sum(p * jnp.where(supp, logp - lw, 0.0))
        return kl, jnp.sum(p * qs)

    def body(c, _):
        lo, hi = c
        mid = 0.5 * (lo + hi)
        kl, _ = tilt(mid)
        return (jnp.where(kl > kappa, mid, lo), jnp.where(kl > kappa, hi, mid)), None

    (lo, hi), _ = jax.lax.scan(body, (jnp.array(-7.0), jnp.array(7.0)), None, length=iters)
    v = tilt(hi)[1]
    v = jnp.where(cost_top <= kappa, m, v)
    return jnp.where(supp.any(), v, -jnp.inf)


def _jal(Qs, Ns):
    f = Ns.sum(0).astype(jnp.float32)
    f = jnp.where(f.sum() > 0, f / jnp.maximum(f.sum(), 1.0), 1.0 / NA)
    return Qs @ f


# --------------------------------------------------------------- simulation
def build_runner(
    world: World, algo: Algo, keytab, mmtab, n_episodes, eps_start, eps_finish, eps_frac, n_evals, n_test, return_state=False
):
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

    def central(st, s):
        """Diagnostic: both predators execute agent 0's best joint pair (its own action and
        the teammate effect it hopes for). Measures agent 0's plan without miscoordination."""
        ok = algo._ok(st["N"][0][s], mmtab[s][0], s, 0)
        if algo.kind == "after":
            vals = algo.after_table(jax.tree_util.tree_map(lambda t: t[0], st), s, 0, mmtab[s][0])[0]
        else:
            vals = st["Q"][0][s]
        flat = jnp.argmax(jnp.where(ok, vals, -jnp.inf).reshape(-1))
        return jnp.stack([flat // NA, flat % NA])

    def rollout(st, key, eps, learn, cen=False):
        def step(c, _):
            st, pos, key, ret, caps, soles = c
            key, ka, ke, ku = jax.random.split(key, 4)
            s = world.index(pos)
            acts = central(st, s) if cen else choose(st, s, ka, eps)
            pos2, r, disp, cap, sole = world.step(ke, pos, acts)
            s2 = world.index(pos2)
            if learn:
                x = (acts if xsrc == "act" else disp)[::-1]  # teammate's action / effect
                st = jax.vmap(algo.update, (0, 0, None, 0, 0, None, None, 0, 0, 0, 0))(
                    st, jax.random.split(ku, 2), s, acts, x, r, s2, mmtab[s2], agents, disp, mmtab[s]
                )
            return (st, pos2, key, ret + r - world.shift, caps + cap, soles + sole), None

        k0, key = jax.random.split(key)
        (st, _, _, ret, caps, soles), _ = jax.lax.scan(step, (st, world.reset(k0), key, 0.0, 0, 0), None, length=H)
        return st, ret, caps, soles

    def evaluate(st, key):
        keys = jax.random.split(key, n_test)
        _, ret, caps, soles = jax.vmap(lambda k: rollout(st, k, 0.0, False))(keys)
        cen = jnp.nan
        if algo.kind in ("joint", "after"):
            cen = jax.vmap(lambda k: rollout(st, k, 0.0, False, True))(keys)[1].mean()
        return jnp.stack([ret.mean(), caps.mean(), soles.mean(), cen])

    def episode(carry, ep):
        st, key = carry
        key, k1, k2 = jax.random.split(key, 3)
        eps = eps_start + jnp.minimum(ep / decay, 1.0) * (eps_finish - eps_start)
        st, ret, _, _ = rollout(st, k1, eps, True)
        ev = jax.lax.cond((ep + 1) % every == 0, lambda: evaluate(st, k2), lambda: jnp.full((4,), jnp.nan))
        return (st, key), (ret, ev)

    def run(key):
        st = jax.vmap(lambda _: algo.init())(agents)
        (st, _), (train, ev) = jax.lax.scan(episode, (st, key), jnp.arange(n_episodes))
        if return_state:  # final tables, for diagnostics
            return train, ev[every - 1 :: every], st
        return train, ev[every - 1 :: every]

    return jax.jit(jax.vmap(run))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map_size", type=int, default=4)
    ap.add_argument("--penalty", type=float, default=1.0)
    ap.add_argument("--episode_limit", type=int, default=100)
    ap.add_argument("--dynamics", default="D", choices=["D", "std"])
    ap.add_argument("--reward_shift", type=float, default=0.0, help="constant added to every step's reward")
    ap.add_argument("--slip", type=float, default=0.0, help="probability that a predator's move is replaced by STAY")
    ap.add_argument("--hp", default="", help="overrides for every selected algorithm, e.g. center=1.0,alpha=0.02")
    ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0, help="base PRNG seed (non-zero: a separate result folder)")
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

    world = World(args.map_size, args.penalty, args.episode_limit, args.dynamics, args.reward_shift, args.slip)
    tag = f"mpp{args.dynamics}_m{args.map_size}_P{args.penalty}_H{args.episode_limit}"
    if args.reward_shift:
        tag += f"_shift{args.reward_shift}"
    if args.slip:
        tag += f"_slip{args.slip}"
    if args.seed:
        tag += f"_seed{args.seed}"
    out = Path(args.out) / tag
    out.mkdir(parents=True, exist_ok=True)

    conf = world.config_table()  # (S, A, A, 2)
    keytab = jnp.asarray(conf[..., 0] * world.C + conf[..., 1], jnp.int32)
    mmtab = jnp.asarray(world.marginal_mask(conf))
    zt = jnp.asarray(world.afterstate_table())
    fe, dk = (jnp.asarray(t) for t in world.kinematics_tables(conf))
    # returns are reported WITHOUT the shift (it adds H * shift to every return and
    # does not change the optimal policy), so numbers are comparable across shifts
    opt = world.optimum(conf) if args.dynamics == "D" else float("nan")
    print(f"{tag}: team optimum (finite-horizon VI) = {opt:.3f}", flush=True)

    asel = list(ALGOS) if args.algos == "all" else args.algos.split(",")
    results = dict(optimum=opt, args=vars(args), defaults=DEFAULTS, algos={})
    if args.resume and (out / "results.json").exists():
        results["algos"] = json.loads((out / "results.json").read_text())["algos"]
    extra = {}
    for kv in filter(None, args.hp.split(",")):
        k, v = kv.split("=")
        d = DEFAULTS[k]
        extra[k] = (v == "True") if isinstance(d, bool) else type(d)(v) if isinstance(d, (int, float)) else float(v) if d is None else v
    tag = "@" + args.hp if args.hp else ""
    for base in asel:
        name = base + tag
        if name in results["algos"]:
            print(f"{name:15s} (kept from results.json)", flush=True)
            continue
        kind, over = ALGOS[base]
        hp = {**DEFAULTS, **over, **extra}
        algo = Algo(kind, world.S, hp, zt, fe, dk)
        runner = build_runner(
            world, algo, keytab, mmtab, args.episodes, args.eps_start, args.eps_finish, args.eps_frac, args.evals, args.test
        )
        t0 = time.time()
        train, ev = jax.block_until_ready(runner(jax.random.split(jax.random.PRNGKey(args.seed), args.seeds)))
        ev = np.asarray(ev)  # (seeds, evals, 3)
        fin = ev[:, -1]
        results["algos"][name] = dict(
            hp=hp,
            final_return=float(fin[:, 0].mean()),
            final_return_se=float(fin[:, 0].std(ddof=1) / np.sqrt(len(fin))),
            final_captures=float(fin[:, 1].mean()),
            final_sole_hunts=float(fin[:, 2].mean()),
            final_central=float(fin[:, 3].mean()),  # agent 0's joint plan executed by both (joint learners)
            frac_of_opt=float(fin[:, 0].mean() / opt) if opt == opt else None,
            auc_return=float(ev[:, :, 0].mean()),
            curve=ev[:, :, 0].mean(0).tolist(),
            seeds_final=fin[:, 0].tolist(),
            seeds_last5=ev[:, -5:, 0].mean(1).tolist(),  # per seed: mean of the last 5 evaluations
            seeds_auc=ev[:, :, 0].mean(1).tolist(),
            seconds=time.time() - t0,
        )
        r = results["algos"][name]
        print(
            f"{name:15s} final {r['final_return']:7.2f} ± {r['final_return_se']:.2f}  AUC {r['auc_return']:7.2f}"
            f"  caps {r['final_captures']:5.1f}  sole {r['final_sole_hunts']:5.1f}"
            f"  central {r['final_central']:6.2f}  ({r['seconds']:.0f}s)",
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
