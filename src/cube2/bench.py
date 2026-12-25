"""Shared benchmark for 2x2 solvers, so different approaches are scored the same way.

- Test set: ``per_depth`` states at each exact distance 1..11 from solved, drawn
  uniformly from the BFS table with a fixed seed (identical on every machine).
- An agent is a function ``solve_batch(states) -> list[list[str] | None]``: a move
  list per state (None = gave up). Every returned solution is replayed and checked.
- Metrics per depth: solve rate, mean solution length vs optimal, share of solves
  that are optimal, and wall time.

CLI:
    python -m cube2.bench baselines     # random-move and BFS reference results
    python -m cube2.bench report        # compare everything in bench/results/
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .bfs import BFSSolver
from .coords import decode
from .cube import FIXED_CORNER_MOVES, FIXED_CORNER_TABLE, MOVES, is_solved

RESULTS_DIR = Path(__file__).resolve().parents[2] / "bench" / "results"
MAX_DEPTH = 11

SolveBatch = Callable[[np.ndarray], Sequence[Sequence[str] | None]]
Policy = Callable[[np.ndarray], np.ndarray]   # (B, 24) states -> (B,) action indices into FIXED_CORNER_MOVES


@dataclass
class TestSet:
    __test__ = False        # not a pytest test class
    states: np.ndarray      # (N, 24) uint8, in the fixed-DBL frame
    depths: np.ndarray      # (N,) optimal distance of each state


def make_test_set(solver: BFSSolver, per_depth: int = 200, seed: int = 0) -> TestSet:
    rng = np.random.default_rng(seed)
    idx, depths = [], []
    for d in range(1, MAX_DEPTH + 1):
        pool = solver.states_at_depth(d)
        pick = rng.choice(pool, size=min(per_depth, pool.size), replace=False)
        idx.append(np.sort(pick))
        depths.append(np.full(pick.size, d))
    return TestSet(decode(np.concatenate(idx)), np.concatenate(depths))


def rollout(policy: Policy, states: np.ndarray, max_moves: int = 30) -> list[list[str] | None]:
    """Run a policy on all states in parallel until each is solved or max_moves is hit."""
    states = states.copy()
    moves: list[list[str]] = [[] for _ in states]
    active = np.flatnonzero(~is_solved(states))
    for _ in range(max_moves):
        if active.size == 0:
            break
        actions = np.asarray(policy(states[active]))
        states[active] = np.take_along_axis(states[active], FIXED_CORNER_TABLE[actions], axis=1)
        for i, a in zip(active, actions):
            moves[i].append(FIXED_CORNER_MOVES[a])
        active = active[~is_solved(states[active])]
    done = set(range(len(states))) - set(active.tolist())
    return [moves[i] if i in done else None for i in range(len(states))]


@dataclass
class DepthResult:
    depth: int
    n: int
    solved: int
    solve_rate: float
    mean_length: float | None      # over solved states
    mean_optimal: float
    optimal_rate: float            # share of solved states solved in exactly `depth` moves


@dataclass
class Result:
    name: str
    seconds: float
    solve_rate: float
    optimal_rate: float
    mean_excess: float | None      # mean (length - optimal) over solved states
    by_depth: list[DepthResult]
    config: dict = field(default_factory=dict)

    def save(self, directory: Path = RESULTS_DIR) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.name}.json"
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")
        return path


def _check(state: np.ndarray, moves: Sequence[str]) -> bool:
    for m in moves:
        state = state[MOVES[m].src]
    return bool(is_solved(state))


def evaluate(name: str, solve_batch: SolveBatch, test: TestSet, config: dict | None = None) -> Result:
    t0 = time.perf_counter()
    solutions = solve_batch(test.states.copy())
    seconds = time.perf_counter() - t0
    if len(solutions) != len(test.states):
        raise ValueError("solve_batch must return one entry per state")
    lengths = np.array([len(s) if s is not None and _check(st, s) else -1
                        for st, s in zip(test.states, solutions)])
    solved = lengths >= 0
    by_depth = []
    for d in range(1, MAX_DEPTH + 1):
        sel = test.depths == d
        ok = solved & sel
        by_depth.append(DepthResult(
            depth=d, n=int(sel.sum()), solved=int(ok.sum()),
            solve_rate=float(ok.sum() / sel.sum()),
            mean_length=float(lengths[ok].mean()) if ok.any() else None,
            mean_optimal=float(d),
            optimal_rate=float((lengths[ok] == d).mean()) if ok.any() else 0.0,
        ))
    return Result(
        name=name, seconds=seconds,
        solve_rate=float(solved.mean()),
        optimal_rate=float((lengths[solved] == test.depths[solved]).mean()) if solved.any() else 0.0,
        mean_excess=float((lengths[solved] - test.depths[solved]).mean()) if solved.any() else None,
        by_depth=by_depth, config=config or {},
    )


# ---------------------------------------------------------------- report

def load_results(directory: Path = RESULTS_DIR) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(directory.glob("*.json"))]


def format_report(results: list[dict]) -> str:
    if not results:
        return "No results yet."
    names = [r["name"] for r in results]
    w = max(10, *(len(n) for n in names))
    lines = ["Solve rate by optimal distance (% solved; extra moves over optimal in brackets)", ""]
    lines.append("depth  " + "  ".join(f"{n:>{w}}" for n in names))
    for d in range(MAX_DEPTH):
        cells = []
        for r in results:
            b = r["by_depth"][d]
            extra = "" if b["mean_length"] is None else f" (+{b['mean_length'] - b['mean_optimal']:.1f})"
            cells.append(f"{100 * b['solve_rate']:5.1f}%{extra}".rjust(w))
        lines.append(f"{d + 1:>5}  " + "  ".join(cells))
    lines.append("")
    lines.append("all    " + "  ".join(f"{100 * r['solve_rate']:5.1f}%".rjust(w) for r in results))
    lines.append("optim. " + "  ".join(f"{100 * r['optimal_rate']:5.1f}%".rjust(w) for r in results))
    lines.append("time   " + "  ".join(f"{r['seconds']:7.2f}s".rjust(w) for r in results))
    return "\n".join(lines)


# ---------------------------------------------------------------- baselines

def random_policy(seed: int = 0) -> Policy:
    rng = np.random.default_rng(seed)
    return lambda states: rng.integers(0, len(FIXED_CORNER_MOVES), size=len(states))


def bfs_solve_batch(solver: BFSSolver) -> SolveBatch:
    return lambda states: [solver.solve(s) for s in states]


def run_baselines(per_depth: int = 200) -> list[Result]:
    solver = BFSSolver()
    test = make_test_set(solver, per_depth)
    results = [
        evaluate("random", lambda s: rollout(random_policy(), s, max_moves=30), test, {"max_moves": 30}),
        evaluate("bfs", bfs_solve_batch(solver), test),
    ]
    for r in results:
        r.save()
    return results


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m cube2.bench")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("baselines", help="run and save random + BFS reference results")
    sub.add_parser("report", help="compare all saved results")
    args = p.parse_args()
    if args.cmd == "baselines":
        run_baselines()
    print(format_report(load_results()))


if __name__ == "__main__":
    main()
