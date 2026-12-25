"""Breadth-first search over the whole 2x2 state space (twin of web/js/solver/bfs.js).

BFS from the solved state gives the exact distance (half-turn metric: U, U' and
U2 each count as one move) of all 3,674,160 states. Solving is then a walk
downhill: from any state, some move leads to a state one closer.
"""

from __future__ import annotations

import time

import numpy as np

from .coords import N_STATES, N_TWIST, build_move_tables, encode
from .cube import FIXED_CORNER_MOVES, solved_state

UNVISITED = 255


class BFSSolver:
    """Distance table for every state, plus optimal solving.

    >>> solver = BFSSolver()          # runs the BFS (well under a second with numpy)
    >>> solver.distance(state)        # exact moves-to-solve, also works on (B, 24) batches
    >>> solver.solve(state)           # e.g. ["U", "R2", "F'"]
    """

    moves = FIXED_CORNER_MOVES

    def __init__(self) -> None:
        t0 = time.perf_counter()
        self.perm_table, self.twist_table = build_move_tables(self.moves)
        self.dist, self.layers = self._bfs()
        self.seconds = time.perf_counter() - t0
        self._by_depth: dict[int, np.ndarray] = {}

    def _bfs(self) -> tuple[np.ndarray, list[int]]:
        dist = np.full(N_STATES, UNVISITED, dtype=np.uint8)
        start = encode(solved_state())
        dist[start] = 0
        frontier = np.array([start], dtype=np.int64)
        layers = [1]
        depth = 0
        while True:
            depth += 1
            children = self.neighbours(frontier).ravel()
            dist[children[dist[children] == UNVISITED]] = depth   # duplicates just write twice
            frontier = np.flatnonzero(dist == depth)               # cheaper than np.unique
            if frontier.size == 0:
                return dist, layers
            layers.append(int(frontier.size))

    def neighbours(self, index: np.ndarray) -> np.ndarray:
        """Indices reached by each of the 9 moves: (B,) -> (B, 9), columns in ``self.moves`` order."""
        index = np.asarray(index, dtype=np.int64)
        return self.perm_table[index // N_TWIST] * N_TWIST + self.twist_table[index % N_TWIST]

    def distance(self, state: np.ndarray) -> int | np.ndarray:
        """Exact number of moves to solve a state (24,) or each state in a batch (B, 24)."""
        d = self.dist[encode(state)]
        return int(d) if np.ndim(d) == 0 else d

    def solve(self, state: np.ndarray) -> list[str]:
        """An optimal solution. At each step takes the first move (in ``self.moves`` order)
        that lowers the distance, so it gives the same answer as the web solver."""
        idx = encode(state)
        d = int(self.dist[idx])
        out = []
        while d > 0:
            nbrs = self.neighbours(np.array([idx]))[0]
            m = int(np.flatnonzero(self.dist[nbrs] == d - 1)[0])
            out.append(self.moves[m])
            idx, d = int(nbrs[m]), d - 1
        return out

    def states_at_depth(self, depth: int) -> np.ndarray:
        """All state indices exactly ``depth`` moves from solved (cached)."""
        if depth not in self._by_depth:
            self._by_depth[depth] = np.flatnonzero(self.dist == depth)
        return self._by_depth[depth]
