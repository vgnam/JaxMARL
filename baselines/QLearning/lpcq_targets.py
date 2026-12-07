"""Local auxiliary targets for LPCQ (``lpcq_rnn.py``), kept apart from the learner.

An adapter turns a pair of the focal agent's own raw local observations
(o_t, o_{t+1}) -- the observation vector the environment hands to that agent,
without the wrapper-added agent id -- into prediction targets. It never reads
the simulator state, another agent's observation or another agent's action:
everything it returns is a function of the focal agent's own data.

The learner decides which transitions are valid (episode boundary, focal
death, end of the stored window); the adapter only adds the masks that depend
on the content of the observations (here: slot visibility).

Adapters
--------
``SMAXUnitListTargets``  JAX SMAX, discrete actions, ``observation_type=unit_list``
                         (also through ``HeuristicEnemySMAX``).

MATE 4v2-9 cameras (not implemented here: the wrapper lives in the separate
RAC checkout, ``RAC_code/src/envs/mate_env/mate.py``). The intended mapping,
to be ported next to that wrapper, is documented in ``LPCQ.md``.
"""

import jax.numpy as jnp


class SMAXUnitListTargets:
    """SMAX unit-list targets for an allied (learning) agent.

    Observation layout of ally i (``SMAX.get_obs_unit_list``), U unit features
    per slot and the own features at the end:

        [ally slots 0 .. n_allies-2 | enemy slots 0 .. n_enemies-1 | own]

    Ally slot j is the j-th other ally in increasing unit index (the focal unit
    skipped), enemy slot k is enemy k: both orders are stable over an episode.
    A slot is all zeros unless the unit is alive, the focal unit is alive and
    the unit is within the focal unit's sight range; when it is filled exactly
    one unit-type bit is 1, so ``any(type bits)`` is the presence mask.

    Unit features: 0 health / max, 1-2 relative position / sight range,
    3-4 last movement vector, 5 last attack action / (num_ally_actions - 1),
    6 weapon cooldown, 7.. unit-type one-hot.
    Own features: 0 health / max, 1-2 position / map size, 3 cooldown, 4.. type.

    Discrete ally actions: 0-3 move, 4 stop, 5 + k attack enemy k
    (``SMAX._decode_discrete_actions`` keeps the raw action as the attack action
    when action > 4 and stores 0 otherwise, so movement and stop both become
    attack action 0). Ally j's feature 5 at o_{t+1} therefore records the
    command j issued at t:  idx = round(f5 * (num_ally_actions - 1)),
    class 0 = no attack (idx 0), class k + 1 = attack enemy k (idx 5 + k).
    The label is the issued command, not proof that a hit landed.

    Targets (``labels``):
      health_delta (...,)          own health_{t+1} - health_t (fraction of max)
      enemy_vis    (..., n_enemies) enemy slot k visible at t+1 (0/1)
      mate_cls     (..., n_mates)   ally j's attack class at t (from o_{t+1})
      mate_prev    (..., n_mates)   ally j's attack class at t-1 (from o_t):
                                    the persistence baseline
      mate_vis     (..., n_mates)   ally j visible at both t and t+1 (the mask;
                                    invisible slots are never labelled)
    """

    name = "smax_unit_list"
    attack_feature = 5
    type_offset = 7

    def __init__(self, env):
        if getattr(env, "observation_type", "unit_list") != "unit_list":
            raise ValueError("LPCQ's SMAX adapter needs observation_type=unit_list.")
        if getattr(env, "action_type", "discrete") != "discrete":
            raise ValueError("LPCQ's SMAX adapter needs action_type=discrete.")
        self.n_allies = int(env.num_allies)
        self.n_enemies = int(env.num_enemies)
        self.n_mates = self.n_allies - 1
        self.U = len(env.unit_features)
        self.n_own = len(env.own_features)
        self.n_type = int(env.unit_type_bits)
        self.n_move = int(env.num_movement_actions)  # 4 moves + stop
        self.max_ally_action = int(env.num_ally_actions) - 1
        self.own_start = (self.n_mates + self.n_enemies) * self.U
        self.obs_dim = self.own_start + self.n_own
        if not bool(getattr(env, "see_enemy_actions", True)):
            # allies' actions stay visible to allies either way; nothing to do
            pass
        # head sizes used by the learner
        self.n_cont = 1  # health_delta
        self.n_bin = self.n_enemies  # enemy visibility bits
        self.n_classes = self.n_enemies + 1  # no-attack + one per enemy

    # ------------------------------------------------------------------ slots
    def slots(self, obs):
        """obs (..., D) -> (..., n_mates + n_enemies, U)."""
        units = obs[..., : self.own_start]
        return units.reshape(units.shape[:-1] + (self.n_mates + self.n_enemies, self.U))

    def visible(self, obs):
        """Presence of every other-unit slot, (..., n_mates + n_enemies) bool."""
        bits = self.slots(obs)[..., self.type_offset : self.type_offset + self.n_type]
        return bits.sum(-1) > 0.5

    def own_health(self, obs):
        return obs[..., self.own_start]

    def attack_class(self, feature):
        """Public attack feature -> class: 0 no attack, k + 1 attack enemy k."""
        idx = jnp.round(feature * self.max_ally_action).astype(jnp.int32)
        cls = jnp.where(idx >= self.n_move, idx - self.n_move + 1, 0)
        return jnp.clip(cls, 0, self.n_enemies)

    def mate_classes(self, obs):
        feats = self.slots(obs)[..., : self.n_mates, self.attack_feature]
        return self.attack_class(feats)

    # ----------------------------------------------------------------- labels
    def labels(self, obs, next_obs):
        """Targets of the transition o_t -> o_{t+1} (raw local observations)."""
        obs = obs[..., : self.obs_dim]
        next_obs = next_obs[..., : self.obs_dim]
        vis_t = self.visible(obs)
        vis_n = self.visible(next_obs)
        return {
            "health_delta": self.own_health(next_obs) - self.own_health(obs),
            "enemy_vis": vis_n[..., self.n_mates :].astype(jnp.float32),
            "mate_cls": self.mate_classes(next_obs),
            "mate_prev": self.mate_classes(obs),
            "mate_vis": vis_t[..., : self.n_mates] & vis_n[..., : self.n_mates],
        }

    def action_layout(self):
        return {
            "adapter": self.name,
            "n_allies": self.n_allies,
            "n_enemies": self.n_enemies,
            "num_movement_actions": self.n_move,
            "attack_offset": self.n_move,
            "max_ally_action": self.max_ally_action,
            "unit_features": self.U,
            "own_features": self.n_own,
            "obs_dim": self.obs_dim,
        }


def make_adapter(env):
    """The target adapter for ``env`` (None if LPCQ has none for it)."""
    name = getattr(env, "name", "").lower()
    if "smax" in name and hasattr(env, "unit_features"):
        return SMAXUnitListTargets(env)
    return None
