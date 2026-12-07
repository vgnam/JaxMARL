"""LPCQ held-out evaluation: predictive benefit of c and its effect on control.

    python baselines/QLearning/scripts/eval_lpcq.py --weights STEM [STEM ...] \
        [--episodes 256] [--seed 12345] [--out results/lpcq/eval.json]

One STEM per training seed (``<dir>/<name>`` of saved inference weights).
Per seed, on fresh episodes from ``--seed`` (identical across conditions):

  1 decoders   held-out losses/accuracies of the context decoders vs the
               equally trained context-free (o, a) decoders on identical masks,
               the context decoders with c zeroed at test only (diagnostic) and,
               for the teammate head, the persistence baseline (last visible
               command).
  2 flips      freeze the policy; on identical local histories replace the
               focal agent's c_t by a same-agent donor context from a different
               live episode at the same episode age; greedy-action flip rate
               (all live steps, and steps with >= 2 legal attack targets).
               Identity swap (donor = own) must give 0 flips.
  latent mode: held-out NLL of the outcome model under c_t vs uniform c vs
               the mean c, mode usage, one-hot c = e_b flip rates; the "zero"
               condition uses uniform c (the uninformative context).
  3 control    paired first-episode win rate from identical reset/step keys:
               own context vs donor context for one focal agent at a time (and
               zeroed focal context as a diagnostic). Identity swap must
               reproduce the baseline exactly. Paired uncertainty over episodes
               is reported per seed; variability over seeds separately.

A single-seed smoke run is a pipeline check, not evidence.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
QL = os.path.dirname(HERE)
sys.path.insert(0, QL)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import lpcq_rnn  # noqa: E402
import lpcq_targets  # noqa: E402

N_DONOR_SHIFTS = 16


def paired(diff):
    d = np.asarray(diff, np.float64)
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return {"mean": float(d.mean()), "se": float(se), "ci95": [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)], "n": int(len(d))}


def first_episode_outcome(infos):
    """(won (E,), length (E,)) of the first episode of every env."""
    ret = np.asarray(infos["returned_episode"])[..., 0]  # (T, E)
    won = np.asarray(infos["returned_won_episode"])[..., 0]
    t_end = ret.argmax(0)
    done = ret.any(0)
    E = ret.shape[1]
    return np.where(done, won[t_end, np.arange(E)], np.nan), np.where(done, t_end + 1, np.nan)


def evaluate(stem, episodes, seed):
    params, config = lpcq_rnn.load_inference(stem)
    agent, manager, env = lpcq_rnn.build_agent(config, episodes)
    if not agent.use_context:
        print(f"[eval_lpcq] {stem}: no-context arm, only the win rate is reported")
    T = int(getattr(env, "max_steps", config["TEST_NUM_STEPS"])) + 1
    roll = lpcq_rnn.make_rollout(agent, manager, config.get("REW_SCALE", 1))
    run = jax.jit(lambda p, k, data: roll(p, k, T, 0.0, ctx_fn=ctx_fn, ctx_data=data))
    run_own = jax.jit(lambda p, k: roll(p, k, T, 0.0))
    key = jax.random.PRNGKey(seed)
    N, E = agent.n_agents, episodes
    out = {"stem": stem, "arm": agent.arm, "episodes": E, "steps": T}

    # ---- own-context rollout (the held-out data and the paired baseline)
    ts, infos, ex = run_own(params, key)
    won_own, len_own = first_episode_outcome(infos)
    out["win_rate_own"] = float(np.nanmean(won_own))
    out["first_episode_len"] = float(np.nanmean(len_own))
    batch = lpcq_rnn.batch_from_timesteps(agent, ts)
    c, q, masks = jax.jit(lambda p, b: lpcq_rnn.replay_forward(agent, p, b))(params, batch)
    if not agent.use_context:
        return out

    # ---- 1 decoders on held-out data
    if agent.targets is not None and (agent.lili or agent.liam):
        lab = agent.labels(batch["core"], batch["rewards"], masks)
        _, m = agent.aux_losses(params, batch["core"], batch["actions"], c, lab)
        _, m0 = agent.aux_losses(params, batch["core"], batch["actions"], jnp.zeros_like(c), lab)
        dec = {k.replace("lpcq_", ""): float(v) for k, v in m.items()}
        dec.update({k.replace("lpcq_", "") + "_zero_c": float(v) for k, v in m0.items()
                    if "_base_" not in k and "persist" not in k and "_n_" not in k})
        out["decoders"] = dec

    # ---- 1b latent model on held-out data: NLL of the outcome mixture under
    # c_t vs Uniform(K) vs the agent's mean c, and mode usage
    if agent.latent:
        g = agent.replay_memory(params["ctx"], batch["core"], batch["actions"], batch["rewards"], masks["resets"])
        _, _, st = agent.latent_model_loss(params, batch, g, agent.log_prior(params["ctx"], g), masks)
        out["latent_model"] = {k.replace("lpcq_latent_", ""): float(v) for k, v in st.items()}

    # ---- donor table: c_t of every agent in the first episode of every env, by age
    age = np.asarray(ex["age"])  # (T, E)
    first = age == np.arange(T)[:, None]  # (T, E): step t lies in the first episode
    alive = np.asarray(masks["alive"])  # (N, T, E)
    valid_own = alive & first[None]
    # acting-time contexts of the own rollout (bit-identical to what was played)
    c_np = np.asarray(jnp.moveaxis(ex["c"], 0, 1))  # (N, T, E, C)
    donor = np.zeros_like(c_np)
    donor_ok = np.zeros(valid_own.shape, bool)
    for s in range(N_DONOR_SHIFTS, 0, -1):  # the smallest valid shift wins
        idx = (np.arange(E) + s) % E
        ok = valid_own[:, :, idx]
        donor = np.where(ok[..., None], c_np[:, :, idx], donor)
        donor_ok = donor_ok | ok
    donor_ok &= valid_own  # only where the focal agent itself is live in its first episode

    # ---- 2 greedy-action flips on identical local histories
    avail = batch["avail"]
    layout = agent.targets or lpcq_targets.make_adapter(env)  # action layout only
    n_move = layout.n_move if layout is not None else agent.n_actions
    multi = np.asarray(avail[..., n_move:].sum(-1) >= 2)
    g_own = np.asarray(lpcq_rnn.greedy(q, avail))

    def flips(c_alt, where):
        q_alt = agent.replay_q(params["q"], batch["obs"], batch["actions"], masks["resets"], c_alt)
        g_alt = np.asarray(lpcq_rnn.greedy(q_alt, avail))
        f = (g_alt != g_own) & where
        return {"rate": float(f.sum() / max(where.sum(), 1)),
                "rate_multi_target": float((f & multi).sum() / max((where & multi).sum(), 1)),
                "n": int(where.sum()), "n_multi_target": int((where & multi).sum())}

    out["flips_donor"] = flips(jnp.where(donor_ok[..., None], donor, c_np), donor_ok)
    out["flips_identity"] = flips(c_np, donor_ok)
    null = np.asarray(agent.null_context(c_np.shape[:-1]))  # zero c, or uniform c(b) in latent mode
    out["flips_zero"] = flips(jnp.where(donor_ok[..., None], null, c_np), donor_ok)
    if agent.latent:  # one-hot interventions c = e_b on identical histories
        out["flips_onehot"] = {
            str(b): flips(jnp.where(donor_ok[..., None], np.eye(agent.K)[b], c_np), donor_ok)
            for b in range(agent.K)
        }
    out["donor_coverage"] = float(donor_ok.sum() / max(valid_own.sum(), 1))

    # ---- 3 paired end-to-end win rate, one focal agent at a time
    table = jnp.asarray(donor)
    table_ok = jnp.asarray(donor_ok)
    own_table = jnp.asarray(c_np)
    control = {}
    for i in range(N):
        focal = jnp.arange(N) == i
        res = {}
        for name, tab, ok in (
            ("donor", table, table_ok),
            ("identity", own_table, jnp.asarray(valid_own)),
            ("zero", jnp.asarray(null), jnp.asarray(valid_own)),
        ):
            _, inf_i, ex_i = run(params, key, {"table": tab, "ok": ok, "focal": focal})
            won_i, _ = first_episode_outcome(inf_i)
            both = ~np.isnan(won_i) & ~np.isnan(won_own)
            res[name] = {
                "win_rate": float(np.nanmean(won_i)),
                "paired_diff": paired(won_i[both] - won_own[both]),
            }
            if name == "identity":
                same = bool(np.array_equal(np.asarray(ex_i["greedy"]), np.asarray(ex["greedy"])))
                res[name]["identical_actions"] = same
        control[env.agents[i]] = res
    out["control"] = control
    return out


def ctx_fn(c, age, t, data):
    """Replace the focal agent's context by the table entry at its episode age,
    in the first episode only (age == t) and where the table is valid."""
    T = data["table"].shape[1]
    a = jnp.clip(age, 0, T - 1)
    E = c.shape[1]
    alt = data["table"][:, a, jnp.arange(E)]  # (N, E, C)
    ok = data["ok"][:, a, jnp.arange(E)] & data["focal"][:, None] & (age == t)[None] & (age < T)[None]
    return jnp.where(ok[..., None], alt, c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--episodes", type=int, default=256)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    results = [evaluate(w, args.episodes, args.seed) for w in args.weights]
    for r in results:
        print(f"\n=== {r['stem']} (arm {r['arm']}, {r['episodes']} held-out episodes)")
        print(f"win rate (own context, greedy): {r['win_rate_own']:.3f}, first-episode length {r['first_episode_len']:.1f}")
        if "decoders" in r:
            d = r["decoders"]
            for k in ("lili_reward", "lili_health", "lili_vis", "lili_vis_acc", "liam_mate", "liam_mate_acc",
                      "liam_mate_acc_attack", "liam_mate_acc_macro"):
                if k in d:
                    base = d.get(k.replace("lili_", "lili_base_").replace("liam_", "liam_base_"), float("nan"))
                    print(f"  {k:24s} ctx {d[k]:.4f} | (o,a) only {base:.4f} | c zeroed {d.get(k + '_zero_c', float('nan')):.4f}")
            if "liam_persist_acc" in d:
                print(f"  persistence baseline acc {d['liam_persist_acc']:.4f}, attack-conditional {d['liam_persist_acc_attack']:.4f}")
        if "latent_model" in r:
            d = r["latent_model"]
            print(f"  latent NLL c_t {d['nll']:.3f} | uniform {d['nll_uniform']:.3f} | mean c {d['nll_marginal']:.3f}"
                  f" (gain {d['gain']:.3f}); usage max {d['usage_max']:.3f}, H(c) {d['prior_entropy']:.3f}")
        if "flips_onehot" in r:
            print("  one-hot c=e_b flip rate: " + " ".join(f"b{b} {f['rate']:.3f}" for b, f in r["flips_onehot"].items()))
        if "flips_donor" in r:
            for k in ("flips_identity", "flips_donor", "flips_zero"):
                f = r[k]
                print(f"  {k:15s} rate {f['rate']:.4f} (n {f['n']}), >=2 attack targets {f['rate_multi_target']:.4f} (n {f['n_multi_target']})")
            print(f"  donor coverage {r['donor_coverage']:.3f}")
            for agent, res in r["control"].items():
                line = " | ".join(
                    f"{n} {v['win_rate']:.3f} (d {v['paired_diff']['mean']:+.3f} +- {1.96 * v['paired_diff']['se']:.3f})"
                    for n, v in res.items()
                )
                print(f"  focal {agent}: {line}; identity reproduces actions: {res['identity']['identical_actions']}")
    if len(results) > 1:
        w = np.array([r["win_rate_own"] for r in results])
        print(f"\nacross {len(w)} training seeds: win rate {w.mean():.3f} +- {w.std(ddof=1):.3f} (std)")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[eval_lpcq] -> {args.out}")


if __name__ == "__main__":
    main()
