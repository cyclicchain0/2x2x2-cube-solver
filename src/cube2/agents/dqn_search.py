"""DQN-guided best-first search: the network picks what to explore, a visited set guarantees progress.

Plain greedy play can loop forever: the network keeps choosing the same moves. Here the
Q-values are only used to *order* a search that remembers every position it has seen.

- Each position is generated once (a repeat is skipped), so the search can never loop.
- There are only 3,674,160 positions and every one is reachable from every other, so the
  search is complete: given enough time it reaches the solved cube from anywhere.
- Q(s, a) ~ -(1 + moves left after a), so it doubles as a distance estimate for the child.
  Priority = weight * g - Q(s, a), where g is the path length so far. weight = 0 is greedy
  best-first (finds a solution fast but a long one); weight > 0 trades a little search
  for much shorter solutions (weighted A*).

The network is a heuristic, not an oracle: a bad one makes the search slower, not wrong.

    python -m cube2.agents.dqn_search bench      # score it on the shared benchmark
    python -m cube2.agents.dqn_search solve "R U F' D2"
"""

from __future__ import annotations

import argparse
import heapq
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..bench import evaluate, make_test_set
from ..bfs import BFSSolver
from ..coords import encode
from ..cube import FIXED_CORNER_MOVES, FIXED_CORNER_TABLE, apply_moves, is_solved, parse_algorithm, solved_state
from ..qnet import QNet

DEFAULT_WEIGHT = 0.5   # keep in sync with web/js/solver/search.js


class QFunction(Protocol):
    def q(self, states: np.ndarray) -> np.ndarray: ...


@dataclass
class SearchResult:
    moves: list[str] | None    # None: stopped by the budget before finding a solution
    expansions: int            # positions the network was asked about


def best_first_search(qnet: QFunction, state: np.ndarray, weight: float = DEFAULT_WEIGHT,
                      budget: int | None = None) -> SearchResult:
    """Search from `state` (any orientation) to a solved cube. `budget` caps expansions."""
    if is_solved(state):
        return SearchResult([], 0)
    start = int(encode(state))
    seen = {start}
    parent: dict[int, tuple[int, int]] = {}        # index -> (parent index, action)
    states = {start: np.asarray(state)}
    depth = {start: 0}
    heap: list[tuple[float, int, int]] = []         # (priority, tie-break counter, index)
    tick = 0
    expansions = 0

    def expand(idx: int) -> None:
        nonlocal tick, expansions
        s = states[idx]
        q = qnet.q(s)
        expansions += 1
        children = s[FIXED_CORNER_TABLE]            # (9, 24)
        child_idx = encode(children)
        g = depth[idx] + 1
        for a in range(len(FIXED_CORNER_MOVES)):
            ci = int(child_idx[a])
            if ci in seen:
                continue
            seen.add(ci)
            parent[ci] = (idx, a)
            states[ci] = children[a]
            depth[ci] = g
            heapq.heappush(heap, (weight * g - float(q[a]), tick, ci))
            tick += 1

    expand(start)
    while heap:
        if budget is not None and expansions >= budget:
            return SearchResult(None, expansions)
        _, _, idx = heapq.heappop(heap)
        if is_solved(states[idx]):
            path = []
            while idx != start:
                idx, a = parent[idx]
                path.append(FIXED_CORNER_MOVES[a])
            return SearchResult(path[::-1], expansions)
        expand(idx)
    raise AssertionError("search space exhausted without reaching solved: cannot happen")


def bench(per_depth: int = 200, weight: float = DEFAULT_WEIGHT, name: str = "dqn-search") -> None:
    qnet = QNet.from_web("dqn")
    test = make_test_set(BFSSolver(), per_depth)
    expansions: list[int] = []

    def solve_batch(states):
        out = []
        for s in states:
            r = best_first_search(qnet, s, weight)
            expansions.append(r.expansions)
            out.append(r.moves)
        return out

    r = evaluate(name, solve_batch, test, {
        "weight": weight, "network": "dqn", "policy": "weighted best-first search with visited set"})
    r.config |= {"mean_expansions": float(np.mean(expansions)), "max_expansions": int(np.max(expansions))}
    r.save()
    print(f"Benchmark saved for {r.name}")
    print(f"solve rate {100 * r.solve_rate:.1f}%, optimal {100 * r.optimal_rate:.1f}%, "
          f"mean extra moves {r.mean_excess:.2f}, expansions mean {np.mean(expansions):.0f} max {np.max(expansions)}, "
          f"{r.seconds:.0f} s")


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m cube2.agents.dqn_search")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--per-depth", type=int, default=200)
    b.add_argument("--weight", type=float, default=DEFAULT_WEIGHT)
    s = sub.add_parser("solve")
    s.add_argument("scramble")
    s.add_argument("--weight", type=float, default=DEFAULT_WEIGHT)
    args = p.parse_args()
    if args.cmd == "bench":
        bench(args.per_depth, args.weight)
    else:
        state = apply_moves(solved_state(), parse_algorithm(args.scramble))
        r = best_first_search(QNet.from_web("dqn"), state, args.weight)
        print(f"{len(r.moves)} moves after {r.expansions} expansions: {' '.join(r.moves) or '(already solved)'}")


if __name__ == "__main__":
    main()
