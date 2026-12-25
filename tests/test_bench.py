import numpy as np

from cube2 import FIXED_CORNER_MOVES
from cube2.bench import bfs_solve_batch, evaluate, format_report, make_test_set, random_policy, rollout


def test_test_set_is_deterministic_and_exact(solver):
    a, b = make_test_set(solver, per_depth=20), make_test_set(solver, per_depth=20)
    assert (a.states == b.states).all()
    assert list(np.bincount(a.depths)[1:]) == [9] + [20] * 10   # only 9 states at depth 1
    assert (solver.distance(a.states) == a.depths).all()


def test_bfs_scores_perfectly(solver):
    r = evaluate("bfs", bfs_solve_batch(solver), make_test_set(solver, per_depth=20))
    assert r.solve_rate == 1.0 and r.optimal_rate == 1.0 and r.mean_excess == 0.0


def test_wrong_solutions_are_not_counted(solver):
    test = make_test_set(solver, per_depth=5)
    r = evaluate("liar", lambda s: [["U"] for _ in s], test)       # claims everything is solved by U
    assert r.by_depth[0].solved <= 1 and r.solve_rate < 0.05


def test_rollout_with_oracle_policy(solver):
    test = make_test_set(solver, per_depth=10)

    def oracle(states):
        return np.array([FIXED_CORNER_MOVES.index(solver.solve(s)[0]) for s in states])

    sols = rollout(oracle, test.states, max_moves=11)
    assert all(s is not None and len(s) == d for s, d in zip(sols, test.depths))
    random_sols = rollout(random_policy(), test.states, max_moves=3)
    assert any(s is None for s in random_sols)


def test_report_formats(solver):
    r = evaluate("bfs", bfs_solve_batch(solver), make_test_set(solver, per_depth=3))
    from dataclasses import asdict
    text = format_report([asdict(r)])
    assert "bfs" in text and "100.0%" in text
