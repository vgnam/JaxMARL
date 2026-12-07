"""LPCQ verification checks (SMAX unit-list adapter).

    python baselines/QLearning/scripts/verify_lpcq.py [--weights STEM] [overrides]

STEM is ``<dir>/<name>`` of saved inference weights (``<STEM>.safetensors`` and
``<STEM>_config.yaml``); without it the checks run on randomly initialised
weights from the lpcq_rnn_smax preset (plus dotlist overrides). Each check prints
PASS/FAIL; the exit code is the number of failures.

  1 mapping     synthetic attack features and a controlled SMAX step decode
                to the right ally attack class; invisible slots are unlabelled
  2 causality   changing a future reward / observation leaves every earlier
                context, Q value and greedy action identical
  3 replay      acting-time contexts and Q (rollout) equal the replay pass on
                the same trajectory, including episode resets and deaths
  4 reload      save -> load of the inference weights reproduces the replay
  5 locality    perturbing other agents' private replay fields leaves the
                focal agent's context, Q and auxiliary labels identical
  6 masks       terminal rewards, focal death, empty masks (zero loss and
                gradient), invisibility (parallel mode: needs a target adapter)
  7 latent      c_t(b) is a distribution; one-hot c selects branch b; the
                acting value is sum_b c(b) Q_b; branches equal at init (IQL);
                posterior sums to 1 and equals the prior without outcomes;
                outcome masks; empty masks give zero model loss and gradient
"""

import argparse
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
QL = os.path.dirname(HERE)
sys.path.insert(0, QL)
sys.path.insert(0, HERE)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import lpcq_rnn  # noqa: E402
from run_lpcq import load_config  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def maxdiff(a, b):
    return float(jnp.max(jnp.abs(jnp.asarray(a, jnp.float32) - jnp.asarray(b, jnp.float32))))


# --------------------------------------------------------------------------- #
def check_mapping(agent, env):
    tg = agent.targets
    base = env._env  # HeuristicEnemySMAX (under the log wrapper)
    smax = base._env
    # 1a: every discrete ally action -> stored attack action -> public feature -> class
    acts = jnp.arange(smax.num_ally_actions)
    _, stored = smax._decode_discrete_actions(acts)
    feat = stored.astype(jnp.float32) / float(smax.num_ally_actions - 1)
    cls = tg.attack_class(feat)
    expect = jnp.where(acts >= tg.n_move, acts - tg.n_move + 1, 0)
    check("mapping/synthetic: action -> attack class", bool((cls == expect).all()),
          f"actions {np.asarray(acts).tolist()} -> classes {np.asarray(cls).tolist()}")

    # 1b: a controlled step. Allies 0-3 together, ally 4 out of ally 0's sight;
    # enemies within attack range of allies 1-4.
    key = jax.random.PRNGKey(3)
    obs, state = base.reset(key)
    s = state.state
    na, ne = smax.num_allies, smax.num_enemies
    ally_pos = jnp.array([[16.0, 16.0], [16.0, 17.0], [16.0, 15.0], [15.5, 16.5], [16.0, 26.5]])
    enemy_pos = jnp.stack([jnp.full((ne,), 19.0), 14.5 + jnp.arange(ne) * 0.6], -1)
    s = s.replace(unit_positions=jnp.concatenate([ally_pos, enemy_pos]),
                  unit_weapon_cooldowns=jnp.zeros_like(s.unit_weapon_cooldowns))
    state = state.replace(state=s)
    o_t = base.get_obs(state)["ally_0"]
    # ally_0 stop, ally_1 attack enemy 2, ally_2 move, ally_3 attack enemy 5, ally_4 attack enemy 0
    a = {"ally_0": 4, "ally_1": tg.n_move + 2, "ally_2": 0, "ally_3": tg.n_move + 5, "ally_4": tg.n_move + 0}
    o_n, state2, _, _, _ = base.step_env(jax.random.PRNGKey(4), state, {k: jnp.int32(v) for k, v in a.items()})
    lab = tg.labels(o_t, o_n["ally_0"])
    got = np.asarray(lab["mate_cls"]).tolist()
    vis = np.asarray(lab["mate_vis"]).tolist()
    check("mapping/env step: visible allies' attack classes", got[:3] == [3, 0, 6] and vis[:3] == [True] * 3,
          f"classes {got}, visible {vis} (expect [3, 0, 6, *], [T, T, T, F])")
    check("mapping/env step: out-of-sight ally is unlabelled", vis[3] is False,
          f"slot 3 feature row is {'zero' if float(jnp.abs(tg.slots(o_n['ally_0'])[3]).sum()) == 0 else 'non-zero'}")
    # stable slots: ally j's slot in ally 0's obs is ally j + 1
    check("mapping/env step: stop and move are no-attack", got[1] == 0)


# --------------------------------------------------------------------------- #
def collect(agent, manager, params, rng, T, eps):
    roll = lpcq_rnn.make_rollout(agent, manager, agent.config.get("REW_SCALE", 1))
    f = jax.jit(lambda p, k, e: roll(p, k, T, e))
    ts, infos, ex = f(params, rng, eps)
    # (T, E, ...) -> replay layout (N, T, B, ...)
    batch = lpcq_rnn.batch_from_timesteps(agent, ts)
    ex = {k: (jnp.moveaxis(v, 0, 1) if v.ndim >= 3 else v) for k, v in ex.items()}
    return batch, ex


def replay(agent, params, batch):
    return jax.jit(lambda p, b: lpcq_rnn.replay_forward(agent, p, b))(params, batch)


def check_causality(agent, params, batch):
    c0, q0, masks = replay(agent, params, batch)
    T = batch["actions"].shape[1]
    g0 = lpcq_rnn.greedy(q0, batch["avail"])
    worst_c, worst_q, flips = 0.0, 0.0, 0
    for k in (5, T // 2, T - 3):
        # a future reward r_k (seen by the context from c_{k+1} on)
        b = {**batch, "rewards": batch["rewards"].at[:, k].add(7.0)}
        c1, q1, _ = replay(agent, params, b)
        worst_c = max(worst_c, maxdiff(c0[:, : k + 1], c1[:, : k + 1]))
        worst_q = max(worst_q, maxdiff(q0[:, : k + 1], q1[:, : k + 1]))
        flips += int((lpcq_rnn.greedy(q1, batch["avail"])[:, : k + 1] != g0[:, : k + 1]).sum())
        # a future observation o_{k+1} (raw obs and the Q input)
        noise = jax.random.normal(jax.random.PRNGKey(k), batch["obs"][:, k + 1].shape)
        obs = batch["obs"].at[:, k + 1].add(noise)
        b = {**batch, "obs": obs, "core": obs[..., : agent.core_dim]}
        c1, q1, _ = replay(agent, params, b)
        worst_c = max(worst_c, maxdiff(c0[:, : k + 1], c1[:, : k + 1]))
        worst_q = max(worst_q, maxdiff(q0[:, : k + 1], q1[:, : k + 1]))
        flips += int((lpcq_rnn.greedy(q1, batch["avail"])[:, : k + 1] != g0[:, : k + 1]).sum())
    changed = maxdiff(c0[:, T - 2 :], c1[:, T - 2 :]) if agent.use_context else 1.0
    check("causality: earlier contexts unchanged", worst_c == 0.0, f"max |dc| = {worst_c:.3g}")
    check("causality: earlier Q and greedy actions unchanged", worst_q == 0.0 and flips == 0,
          f"max |dQ| = {worst_q:.3g}, flips = {flips}")
    check("causality: the perturbation does reach later contexts", changed > 0, f"{changed:.3g}")


def check_replay(agent, params, batch, ex, tol=1e-4):
    c, q, masks = replay(agent, params, batch)
    n_reset = int(batch["ep_start"][1:].sum())
    dead = masks["resets"] & ~jnp.broadcast_to(batch["ep_start"][None], masks["resets"].shape)
    n_death = int((dead[:, 1:] & ~dead[:, :-1]).sum())
    dc, dq = maxdiff(c, ex["c"]), maxdiff(q, ex["q"])
    g_roll = ex["greedy"]
    g_rep = lpcq_rnn.greedy(q, batch["avail"])
    agree = float((g_roll == g_rep).mean())
    check("replay: rollout and replay contexts agree", dc < tol,
          f"max |dc| = {dc:.2e} over {n_reset} episode starts, {n_death} deaths")
    check("replay: rollout and replay Q agree", dq < tol * 10, f"max |dQ| = {dq:.2e}")
    check("replay: greedy actions agree", agree == 1.0, f"agreement {agree:.6f}")
    if agent.latent:  # c = prior of the zero memory
        c0 = jnp.exp(agent.log_prior(params["ctx"], jnp.zeros(c.shape[:-1] + (agent.ctx_dim,))))
        zero = float(jnp.abs(jnp.where(masks["resets"][..., None], c - c0, 0.0)).max())
    else:
        zero = float(jnp.abs(jnp.where(masks["resets"][..., None], c, 0.0)).max())
    check("replay: memory is zero at episode starts and while dead", zero == 0.0)
    check("replay: data contains episode resets", n_reset > 0,
          f"{n_reset} resets, {n_death} deaths (none in envs without unit death, e.g. LBF)")
    return c, q


def check_reload(agent, params, batch, c, q, config):
    with tempfile.TemporaryDirectory() as d:
        lpcq_rnn.save_inference(d, "w", params, config, agent)
        p2, cfg2 = lpcq_rnn.load_inference(os.path.join(d, "w"))
    c2, q2, _ = replay(agent, p2, batch)
    check("reload: contexts and Q identical after save/load", maxdiff(c, c2) == 0 and maxdiff(q, q2) == 0,
          f"|dc| {maxdiff(c, c2):.2e}, |dQ| {maxdiff(q, q2):.2e}")
    check("reload: config round trip", cfg2.get("LPCQ_CTX_DIM") == config.get("LPCQ_CTX_DIM"))


def check_locality(agent, params, batch, focal=0):
    N = agent.n_agents
    others = jnp.arange(N) != focal
    rng = jax.random.PRNGKey(11)
    k1, k2, k3, k4 = jax.random.split(rng, 4)

    def perturb(x, noise):
        sel = others.reshape((N,) + (1,) * (x.ndim - 1))
        return jnp.where(sel, noise, x)

    obs = perturb(batch["obs"], batch["obs"] + jax.random.normal(k1, batch["obs"].shape))
    b = {
        **batch,
        "obs": obs,
        "core": obs[..., : agent.core_dim],
        "actions": perturb(batch["actions"], jax.random.randint(k2, batch["actions"].shape, 0, agent.n_actions)),
        "rewards": perturb(batch["rewards"], jax.random.normal(k3, batch["rewards"].shape)),
        "dones_i": perturb(batch["dones_i"], jax.random.bernoulli(k4, 0.2, batch["dones_i"].shape)),
        "avail": perturb(batch["avail"], jnp.ones_like(batch["avail"])),
    }
    c0, q0, m0 = replay(agent, params, batch)
    c1, q1, m1 = replay(agent, params, b)
    check("locality: focal context unchanged by others' private fields", maxdiff(c0[focal], c1[focal]) == 0)
    check("locality: focal Q unchanged by others' private fields", maxdiff(q0[focal], q1[focal]) == 0)
    if agent.targets is not None:
        l0 = agent.labels(batch["core"], batch["rewards"], m0)
        l1 = agent.labels(b["core"], b["rewards"], m1)
        same = all(maxdiff(l0[k][focal], l1[k][focal]) == 0 for k in l0)
        check("locality: focal auxiliary labels and masks unchanged", same)
    if agent.latent:
        g0 = agent.replay_memory(params["ctx"], batch["core"], batch["actions"], batch["rewards"], m0["resets"])
        g1 = agent.replay_memory(params["ctx"], b["core"], b["actions"], b["rewards"], m1["resets"])
        _, w0, _ = agent.latent_model_loss(params, batch, g0, agent.log_prior(params["ctx"], g0), m0)
        _, w1, _ = agent.latent_model_loss(params, b, g1, agent.log_prior(params["ctx"], g1), m1)
        check("locality: focal posterior w(b) unchanged by others' private fields", maxdiff(w0[focal], w1[focal]) == 0)
    check("locality: the perturbation does change the others", maxdiff(q0[1:], q1[1:]) > 0)


def check_masks(agent, params, batch):
    if agent.targets is None:
        print("[SKIP] masks: no target adapter")
        return
    c, q, masks = replay(agent, params, batch)
    lab = agent.labels(batch["core"], batch["rewards"], masks)
    ep = batch["ep_start"]
    # terminal transitions: t with ep_start[t + 1], focal alive at t
    term = jnp.concatenate([ep[1:], jnp.zeros_like(ep[:1])], 0)[None] & masks["alive"]
    n_term = int(term.sum())
    ok = bool(lab["m_reward"][term].all()) and not bool(lab["m_health"][term].any()) \
        and not bool(lab["m_vis"][..., 0][term].any()) and not bool(lab["m_mate"][term].any())
    check("masks: terminal reward labelled, reset obs never a next-obs label", ok and n_term > 0,
          f"{n_term} terminal transitions, terminal reward mean {float(batch['rewards'][term].mean()):.3f}")
    check("masks: TD does not bootstrap through terminal", bool(masks["term_next"][term[:, :-1]].all()))
    # focal death at t + 1 (mid-episode)
    dead = masks["resets"] & ~jnp.broadcast_to(ep[None], masks["resets"].shape)
    dies = jnp.concatenate([dead[:, 1:] & ~dead[:, :-1], jnp.zeros_like(dead[:, :1])], 1)
    n_dies = int(dies.sum())
    hd = lab["health_delta"][dies]
    h_t = agent.targets.own_health(batch["core"])[dies]
    ok = bool(lab["m_reward"][dies].all()) and bool(lab["m_health"][dies].all()) \
        and not bool(lab["m_vis"][..., 0][dies].any()) and maxdiff(hd, -h_t) < 1e-6
    check("masks: death transition keeps reward and health (-> 0), drops visibility", ok and n_dies > 0,
          f"{n_dies} deaths")
    post = dead
    ok = not bool(lab["m_reward"][post].any()) and not bool(lab["m_mate"][post].any()) \
        and not bool(masks["alive"][post].any())
    check("masks: post-death steps excluded from TD and auxiliary losses", ok)
    # invisibility
    vis_t = agent.targets.visible(batch["core"])[..., : agent.targets.n_mates]
    nxt = jnp.concatenate([batch["core"][:, 1:], batch["core"][:, -1:]], 1)
    vis_n = agent.targets.visible(nxt)[..., : agent.targets.n_mates]
    leak = lab["m_mate"] & ~(vis_t & vis_n)
    n_inv = int((masks["alive"][..., None] & masks["alive_next"][..., None] & ~(vis_t & vis_n)).sum())
    check("masks: invisible teammate slots never labelled", not bool(leak.any()),
          f"{n_inv} live invisible slot-steps masked")
    # empty masks: zero loss and zero gradient
    empty = {**lab, **{k: jnp.zeros_like(v) for k, v in lab.items() if k.startswith("m_")}}

    def f(p):
        cc = agent.replay_contexts(p.get("ctx"), batch["core"], batch["actions"], batch["rewards"], masks["resets"])
        return agent.aux_losses(p, batch["core"], batch["actions"], cc, empty)[0]

    loss, g = jax.value_and_grad(f)(params)
    gmax = max(float(jnp.abs(x).max()) for x in jax.tree.leaves(g))
    check("masks: empty masks give zero loss and zero gradient", float(loss) == 0.0 and gmax == 0.0,
          f"loss {float(loss)}, max |grad| {gmax}")


def check_latent(agent, params, batch, random_weights):
    c, q, masks = replay(agent, params, batch)
    K = agent.K
    check("latent: c_t(b) is a distribution", float(c.min()) >= 0 and maxdiff(c.sum(-1), 1.0) < 1e-5,
          f"min {float(c.min()):.3g}, max |sum - 1| {maxdiff(c.sum(-1), 1.0):.2e}")
    q_b = agent.q_branches(params["q"], batch["obs"], batch["actions"], masks["resets"])
    worst = 0.0
    for b in range(K):
        oh = jnp.broadcast_to(jax.nn.one_hot(b, K), c.shape)
        worst = max(worst, maxdiff(agent.replay_q(params["q"], batch["obs"], batch["actions"], masks["resets"], oh),
                                   q_b[..., b, :]))
    if agent.act_mode == "expect":
        check("latent: one-hot c(b) selects branch b", worst < 1e-4, f"max |dQ| {worst:.2e}")
        mix = jnp.einsum("ntbk,ntbka->ntba", c, q_b)
        check("latent: acting value = sum_b c(b) Q_b", maxdiff(q, mix) < 1e-4, f"{maxdiff(q, mix):.2e}")
    if random_weights:
        spread = float((q_b.max(-2) - q_b.min(-2)).max())
        check("latent: zero-delta head, all branches equal at init (= IQL)", spread < 1e-5, f"{spread:.2e}")

    def model(p, m):
        g = agent.replay_memory(p["ctx"], batch["core"], batch["actions"], batch["rewards"], m["resets"])
        return agent.latent_model_loss(p, batch, g, agent.log_prior(p["ctx"], g), m)

    _, w, st = model(params, masks)
    step = masks["alive"]
    check("latent: posterior is a distribution, = prior where no outcome is valid",
          maxdiff(w.sum(-1), 1.0) < 1e-5 and maxdiff(jnp.where(step[..., None], 0.0, w - c), 0.0) < 1e-6,
          f"post entropy {float(st['lpcq_latent_post_entropy']):.3f}, prior entropy {float(st['lpcq_latent_prior_entropy']):.3f}")
    y, ymask = agent.latent_outcomes(batch, masks)
    ep = batch["ep_start"]
    term = jnp.concatenate([ep[1:], jnp.zeros_like(ep[:1])], 0)[None] & masks["alive"]
    ok = bool(ymask[..., 0][term].all()) and not bool(ymask[..., 1:][term].any())         and not bool(ymask[~masks["alive"]].any())
    check("latent: terminal reward is an outcome, reset obs / post-death never are", ok and int(term.sum()) > 0,
          f"{int(term.sum())} terminal transitions")
    empty = {**masks, "alive": jnp.zeros_like(masks["alive"]), "alive_next": jnp.zeros_like(masks["alive_next"])}
    (loss, g) = jax.value_and_grad(lambda p: model(p, empty)[0])(params)
    gmax = max(float(jnp.abs(x).max()) for x in jax.tree.leaves(g))
    check("latent: empty masks give zero model loss and zero gradient", float(loss) == 0.0 and gmax == 0.0,
          f"loss {float(loss)}, max |grad| {gmax}")
    print(f"         nll {float(st['lpcq_latent_nll']):.2f}, uniform {float(st['lpcq_latent_nll_uniform']):.2f}, "
          f"marginal {float(st['lpcq_latent_nll_marginal']):.2f}, usage max {float(st['lpcq_latent_usage_max']):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--preset", default="lpcq_rnn_smax", help="preset for random weights")
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--eps", type=float, default=0.3)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    if args.weights:
        params, config = lpcq_rnn.load_inference(args.weights)
    else:
        config = load_config(args.preset, args.overrides)
        params = None
    agent, manager, env = lpcq_rnn.build_agent(config, args.envs)
    if params is None:
        params = agent.init_params(jax.random.PRNGKey(0))
    print(f"[verify_lpcq] arm={agent.arm} env={env.name} N={agent.n_agents} A={agent.n_actions} "
          f"core={agent.core_dim} C={agent.ctx_dim} Cq={agent.q_ctx_dim} weights={'random' if not args.weights else args.weights}")

    if agent.targets is not None:
        check_mapping(agent, env)
    batch, ex = collect(agent, manager, params, jax.random.PRNGKey(1), args.steps, args.eps)
    check_causality(agent, params, batch)
    c, q = check_replay(agent, params, batch, ex)
    check_reload(agent, params, batch, c, q, config)
    check_locality(agent, params, batch)
    check_masks(agent, params, batch)
    if agent.latent:
        check_latent(agent, params, batch, random_weights=not args.weights)
    print(f"[verify_lpcq] {len(FAILS)} failure(s)" + (": " + ", ".join(FAILS) if FAILS else ""))
    sys.exit(len(FAILS))


if __name__ == "__main__":
    main()
