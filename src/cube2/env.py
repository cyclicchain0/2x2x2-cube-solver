"""A reinforcement-learning environment for the 2x2 cube.

Follows the Gymnasium API (reset / step / render). If gymnasium is installed the
class is a real ``gymnasium.Env`` with observation and action spaces; otherwise
it has no dependencies beyond numpy.

- Actions: the 9 moves that keep the DBL corner fixed (U U' U2 R R' R2 F F' F2).
  They reach every state, and the cube never rotates as a whole, so equal states
  always give equal observations.
- Observation: one-hot stickers, float32 of shape (144,) = 24 stickers x 6 colours.
- Reward: -1 per move. The episode ends (terminated) when solved, or is
  truncated after ``max_steps`` moves.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .bfs import BFSSolver
from .coords import decode, normalize
from .cube import FIXED_CORNER_MOVES, FIXED_CORNER_TABLE, MOVES, is_solved, net, parse_algorithm, solved_state

try:
    import gymnasium as gym
    _Base: type = gym.Env
except ImportError:  # gymnasium is optional
    gym = None
    _Base = object

ACTIONS = FIXED_CORNER_MOVES
N_ACTIONS = len(ACTIONS)
OBS_SIZE = 24 * 6


def one_hot(states: np.ndarray) -> np.ndarray:
    """(..., 24) colour indices -> (..., 144) float32 one-hot."""
    return np.eye(6, dtype=np.float32)[states].reshape(*states.shape[:-1], OBS_SIZE)


class Cube2Env(_Base):
    """
    Args:
        scramble_depth: moves per scramble, or (lo, hi) to pick uniformly per episode.
        exact_depth: start exactly ``scramble_depth`` moves from solved, chosen uniformly
            among all such states (needs the BFS table; good for curriculum learning).
            Otherwise scramble with random moves, which often lands closer than its length.
        max_steps: truncate the episode after this many moves.
        solver: a BFSSolver to reuse. Built on demand if exact_depth is set. When there is
            one, ``info["distance"]`` gives the optimal moves left after every reset and step.
        seed: seed for the environment's random generator.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, scramble_depth: int | tuple[int, int] = 11, exact_depth: bool = False,
                 max_steps: int = 50, solver: BFSSolver | None = None, seed: int | None = None,
                 render_mode: str | None = None) -> None:
        self.scramble_depth = scramble_depth
        self.exact_depth = exact_depth
        self.max_steps = max_steps
        self.solver = solver if solver is not None else (BFSSolver() if exact_depth else None)
        self.render_mode = render_mode
        self._rng = np.random.default_rng(seed)
        self.state = solved_state()
        self.steps = 0
        if gym is not None:
            self.observation_space = gym.spaces.Box(0.0, 1.0, (OBS_SIZE,), np.float32)
            self.action_space = gym.spaces.Discrete(N_ACTIONS)

    # ------------------------------------------------------------------ API

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """options: {"depth": k} for this episode's scramble depth,
        {"scramble": "R U F'"} for a given scramble, or {"state": array} to start anywhere."""
        if gym is not None:
            super().reset(seed=seed)              # gymnasium's own seeding bookkeeping
            if seed is not None:
                self._rng = self.np_random
        elif seed is not None:
            self._rng = np.random.default_rng(seed)
        options = options or {}
        if "state" in options:
            self.state = normalize(np.asarray(options["state"], dtype=np.uint8))
        elif "scramble" in options:
            self.state = normalize(self._apply_all(solved_state(), parse_algorithm(options["scramble"])))
        else:
            self.state = self._scramble(options.get("depth", self.scramble_depth))
        self.steps = 0
        return one_hot(self.state), self._info()

    def step(self, action: int):
        self.state = self.state[FIXED_CORNER_TABLE[int(action)]]
        self.steps += 1
        terminated = is_solved(self.state)
        truncated = not terminated and self.steps >= self.max_steps
        return one_hot(self.state), -1.0, terminated, truncated, self._info()

    def render(self) -> str:
        return net(self.state)

    # ------------------------------------------------------------------ helpers

    def _info(self) -> dict[str, Any]:
        info: dict[str, Any] = {"solved": is_solved(self.state), "steps": self.steps}
        if self.solver is not None:
            info["distance"] = self.solver.distance(self.state)
        return info

    @staticmethod
    def _apply_all(state, names):
        for n in names:
            state = state[MOVES[n].src]
        return state

    def _scramble(self, depth: int | tuple[int, int]) -> np.ndarray:
        if isinstance(depth, tuple):
            depth = int(self._rng.integers(depth[0], depth[1] + 1))
        if self.exact_depth:
            pool = self.solver.states_at_depth(depth)
            if pool.size == 0:
                raise ValueError(f"No states at depth {depth} (max is 11)")
            return decode(int(self._rng.choice(pool)))
        state, last_axis = solved_state(), -1
        for _ in range(depth):
            a = int(self._rng.integers(N_ACTIONS))
            while a // 3 == last_axis:           # actions come in groups of 3 per face
                a = int(self._rng.integers(N_ACTIONS))
            state, last_axis = state[FIXED_CORNER_TABLE[a]], a // 3
        return state
