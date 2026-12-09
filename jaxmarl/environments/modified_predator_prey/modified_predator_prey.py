"""Modified predator-prey of QTRAN (Son et al., ICML 2019), env id "ModifiedPredatorPrey".

The benchmark DAC (Li et al. 2025, "Fully Decentralized Cooperative MARL is A
Context Modeling Problem") uses to measure relative overgeneralisation: two
predators must hunt one randomly moving prey together, and a predator that
hunts alone is punished with ``-penalty`` (DAC's P; QTRAN's ``--penalty`` flag
is 10 P). Ported from ``Predator-Prey/envs`` of github.com/Sonkyunghwan/QTRAN
(scenario ``endless3``, prey type ``prey2``):

World: a ``map_size`` x ``map_size`` grid without inner walls, ``n_predators``
predators and ``n_prey`` prey on distinct cells, placed uniformly at random
(predators first).

Step:

1. Every entity (predators, then prey) picks a move; the prey's move is uniform
   over the five actions (QTRAN's ``ActiveAgent``, which always acts at
   random). Entities are then processed one after the other in that order.
   An entity whose target cell holds an entity not processed yet lets that
   one move first (recursively); it moves if its target is then free and is
   blocked otherwise (by a wall, an already processed or staying entity, or
   a cycle such as two entities swapping cells).
2. For every prey, count the predators on its four orthogonal neighbours:
   two or more pay ``reward_capture`` (+1), exactly one pays ``-penalty``.
   The team reward is the sum over prey, given to every predator (QTRAN pays
   each predator reward / n_predators and trains on the sum).
3. A captured prey (two or more neighbouring predators) respawns on a random
   free cell. The episode only ends after ``episode_limit`` steps (QTRAN's
   ``--max_step 100``).

``respawn_on_capture=False`` is a variant, not QTRAN's rule: a captured prey
stays where it is, so predators that keep it surrounded are paid every step.
Under QTRAN's rule a scripted pair of predators makes about 30 captures per
100 steps, which cannot reach the returns of about 85 that DAC reports at
P = 0; without respawn the same pair collects about 95. DAC's code is not
public, so this variant is a hypothesis about their environment.

Observation (``obs_type``):

* ``"dac"`` (default): DAC's description, the predator's own coordinates and
  the coordinates of every prey relative to it, as QTRAN normalises them,
  ``(pos - map_size / 2) / map_size`` and ``(prey - pos) / map_size``. DAC also
  lists the agent ID, which ``CTRolloutManager`` appends.
* ``"state"``: QTRAN's own input, the normalised positions of every predator
  and prey (the same for all predators).

Actions: 0 up, 1 left, 2 stay, 3 right, 4 down (QTRAN's N, E, O, W, S, which
move by (row, col) = (-1, 0), (0, -1), (0, 0), (0, 1), (1, 0)). All actions are
always available. Positions are (row, column).

QTRAN runs: 2 predators / 1 prey / 5x5 (``--penalty 5``, P = 0.5) and
4 predators / 2 prey / 7x7. DAC: 2 / 1 / 5x5 with P in {0.0, 0.3, 0.5, 1.0}.
"""

from typing import Tuple

import chex
import jax
import jax.numpy as jnp
from flax import struct
from jaxtyping import PRNGKeyArray

from jaxmarl.environments.multi_agent_env import (
    Actions,
    Dones,
    Infos,
    MultiAgentEnv,
    Observations,
    Rewards,
)
from jaxmarl.environments.multi_agent_env import State as BaseState
from jaxmarl.environments.spaces import Box, Discrete

UP, LEFT, STAY, RIGHT, DOWN = range(5)
_MOVES = jnp.array([[-1, 0], [0, -1], [0, 0], [0, 1], [1, 0]], dtype=jnp.int32)
_NEIGHBOURS = jnp.array([[-1, 0], [0, -1], [0, 1], [1, 0]], dtype=jnp.int32)

# chain resolution status
_SEARCH, _MOVE, _BLOCK = 0, 1, 2


@struct.dataclass
class State(BaseState):
    """From BaseState: done (bool), step (int)."""

    pos: chex.Array  # (n_predators + n_prey, 2) int32, predators first
    ep_captures: chex.Array  # () float32, captures so far this episode
    ep_sole_hunts: chex.Array  # () float32, sole-hunt steps so far this episode


class ModifiedPredatorPrey(MultiAgentEnv):
    def __init__(
        self,
        n_predators: int = 2,
        n_prey: int = 1,
        map_size: int = 5,
        penalty: float = 0.5,
        reward_capture: float = 1.0,
        episode_limit: int = 100,
        obs_type: str = "dac",
        respawn_on_capture: bool = True,
    ):
        """Defaults are QTRAN's / DAC's 2 predators, 1 prey, 5x5, P = 0.5."""
        super().__init__(num_agents=n_predators)
        self.n_predators, self.n_prey = int(n_predators), int(n_prey)
        self.n_entities = self.n_predators + self.n_prey
        self.map_size = int(map_size)
        assert self.n_predators >= 1 and self.n_prey >= 1
        assert self.n_entities <= self.map_size**2, "Too many entities for the map."
        self.penalty = float(penalty)
        self.reward_capture = float(reward_capture)
        self.episode_limit = int(episode_limit)
        self.respawn_on_capture = bool(respawn_on_capture)
        assert obs_type in ("dac", "state"), f"Unknown obs_type {obs_type!r}."
        self.obs_type = obs_type

        self.agents = [f"agent_{i}" for i in range(self.n_predators)]
        self.n_actions = 5
        self.obs_dim = 2 + 2 * self.n_prey if obs_type == "dac" else 2 * self.n_entities
        self.observation_spaces = {
            a: Box(-1.0, 1.0, (self.obs_dim,), jnp.float32) for a in self.agents
        }
        self.action_spaces = {a: Discrete(self.n_actions) for a in self.agents}

    # ----------------------------------------------------------------- grid
    def _inside(self, p):
        return jnp.all((p >= 0) & (p < self.map_size), axis=-1)

    def _free(self, pos):
        free = jnp.ones((self.map_size, self.map_size), bool)
        return free.at[pos[:, 0], pos[:, 1]].set(False)

    def _sample_cell(self, key, free):
        """A uniformly random cell among the True cells of ``free``."""
        logits = jnp.where(free.reshape(-1), 0.0, -jnp.inf)
        idx = jax.random.categorical(key, logits)
        return jnp.array([idx // self.map_size, idx % self.map_size], jnp.int32)

    # ---------------------------------------------------------------- reset
    def reset(self, key: PRNGKeyArray) -> Tuple[Observations, State]:
        free = jnp.ones((self.map_size, self.map_size), bool)
        positions = []
        for k in jax.random.split(key, self.n_entities):
            p = self._sample_cell(k, free)
            free = free.at[p[0], p[1]].set(False)
            positions.append(p)
        state = State(
            done=jnp.array(False),
            step=jnp.array(0, jnp.int32),
            pos=jnp.stack(positions),
            ep_captures=jnp.array(0.0, jnp.float32),
            ep_sole_hunts=jnp.array(0.0, jnp.float32),
        )
        return self.get_obs(state), state

    # ----------------------------------------------------------------- step
    def _move_all(self, pos, acts):
        """QTRAN's ``World.step``: sequential moves, an occupied target first
        lets its occupant move (recursively). Following the occupants from an
        entity gives a chain; the whole chain moves if its last entity's target
        is free, and is blocked otherwise (wall, stay, processed entity, cycle)."""
        E = self.n_entities
        targets_of = lambda p: p + _MOVES[acts]  # noqa: E731

        def resolve(i, carry):
            pos, resolved = carry
            target = targets_of(pos)

            def search(c):
                cur, chain, status = c
                t = target[cur]
                occ = jnp.all(pos == t[None], axis=-1)  # (E,)
                has_occ = occ.any()
                o = jnp.argmax(occ)
                blocked = (
                    (acts[cur] == STAY)
                    | ~self._inside(t)
                    | (has_occ & (resolved[o] | chain[o]))
                )
                status = jnp.where(blocked, _BLOCK, jnp.where(has_occ, _SEARCH, _MOVE))
                chain = jnp.where(status == _SEARCH, chain.at[o].set(True), chain)
                cur = jnp.where(status == _SEARCH, o, cur)
                return cur, chain, status

            chain0 = jnp.zeros((E,), bool).at[i].set(True)
            _, chain, status = jax.lax.while_loop(
                lambda c: c[2] == _SEARCH, search, (i, chain0, jnp.array(_SEARCH))
            )
            go = chain & (status == _MOVE) & ~resolved[i]
            pos = jnp.where(go[:, None], target, pos)
            resolved = resolved | (chain & ~resolved[i])
            return pos, resolved

        pos, _ = jax.lax.fori_loop(0, E, resolve, (pos, jnp.zeros((E,), bool)))
        return pos

    def _neighbour_counts(self, pos):
        """(n_prey,) number of predators orthogonally adjacent to each prey."""
        pred, prey = pos[: self.n_predators], pos[self.n_predators :]
        nbrs = prey[:, None, :] + _NEIGHBOURS[None]  # (P, 4, 2)
        hit = jnp.all(pred[:, None, None, :] == nbrs[None], axis=-1)  # (N, P, 4)
        return hit.any(-1).sum(0)

    def step_env(
        self, key: PRNGKeyArray, state: State, actions: Actions
    ) -> Tuple[Observations, State, Rewards, Dones, Infos]:
        k_prey, k_respawn = jax.random.split(key)
        pred_acts = jnp.array([actions[a] for a in self.agents]).reshape(-1)
        prey_acts = jax.random.randint(k_prey, (self.n_prey,), 0, self.n_actions)
        acts = jnp.concatenate([pred_acts.astype(jnp.int32), prey_acts.astype(jnp.int32)])
        pos = self._move_all(state.pos, acts)

        counts = self._neighbour_counts(pos)
        captured = counts >= 2
        reward = jnp.sum(
            jnp.where(captured, self.reward_capture, jnp.where(counts == 1, -self.penalty, 0.0))
        ).astype(jnp.float32)

        # captured prey respawn one after the other on a random free cell
        def respawn(j, pos):
            e = self.n_predators + j
            free = self._free(pos)
            new = self._sample_cell(jax.random.fold_in(k_respawn, j), free)
            return pos.at[e].set(jnp.where(captured[j], new, pos[e]))

        if self.respawn_on_capture:
            pos = jax.lax.fori_loop(0, self.n_prey, respawn, pos)

        step = state.step + 1
        done = step >= self.episode_limit
        ep_captures = state.ep_captures + captured.sum()
        ep_sole_hunts = state.ep_sole_hunts + (counts == 1).sum()
        state = state.replace(
            pos=pos,
            step=step,
            done=done,
            ep_captures=ep_captures,
            ep_sole_hunts=ep_sole_hunts,
        )
        rewards = {a: reward for a in self.agents}
        dones = {a: done for a in self.agents}
        dones["__all__"] = done
        # episode totals so far (the loggers read them at the last step), as
        # per-agent arrays like the logging wrappers expect
        n = self.n_predators
        infos = {
            "captures": jnp.full((n,), ep_captures, jnp.float32),
            "sole_hunts": jnp.full((n,), ep_sole_hunts, jnp.float32),
        }
        return (
            jax.lax.stop_gradient(self.get_obs(state)),
            jax.lax.stop_gradient(state),
            rewards,
            dones,
            infos,
        )

    # ------------------------------------------------------------------ obs
    def get_obs(self, state: State) -> Observations:
        m = float(self.map_size)
        pos = state.pos.astype(jnp.float32)
        if self.obs_type == "state":
            s = ((pos - m / 2.0) / m).reshape(-1)
            return {a: s for a in self.agents}
        pred, prey = pos[: self.n_predators], pos[self.n_predators :]
        own = (pred - m / 2.0) / m  # (N, 2)
        rel = (prey[None] - pred[:, None]) / m  # (N, P, 2)
        obs = jnp.concatenate([own, rel.reshape(self.n_predators, -1)], axis=-1)
        return {a: obs[i] for i, a in enumerate(self.agents)}

    @property
    def name(self) -> str:
        return "ModifiedPredatorPrey"

    @property
    def agent_classes(self) -> dict:
        return {"agents": self.agents}
