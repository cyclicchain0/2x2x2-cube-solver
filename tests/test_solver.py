import random

import numpy as np

from cube2 import (
    N_STATES, UNVISITED, apply_moves, decode, encode, is_solved, normalize, parse_algorithm,
    random_scramble, solved_state,
)

S = solved_state()
KNOWN_LAYERS = [1, 9, 54, 321, 1847, 9992, 50136, 227536, 870072, 1887748, 623800, 2644]


def test_bfs_matches_known_distribution(solver):
    assert solver.layers == KNOWN_LAYERS
    assert not (solver.dist == UNVISITED).any()


def test_encode_decode_round_trip():
    assert encode(S) == 0
    rng = random.Random(1)
    states = np.stack([apply_moves(S, random_scramble(30, rng=rng)) for _ in range(500)])
    idx = encode(states)
    assert ((0 <= idx) & (idx < N_STATES)).all()
    assert (decode(idx) == normalize(states)).all()
    assert encode(states[3]) == idx[3]                     # single and batched agree


def test_decode_covers_every_index():
    idx = np.arange(0, N_STATES, 997)
    assert (encode(decode(idx)) == idx).all()


def test_rotated_solved_cube_is_index_0():
    assert encode(apply_moves(S, ["R", "L'"])) == 0
    assert encode(apply_moves(S, ["U", "D'", "F2", "B2"])) == 0


def test_solve_is_optimal_and_correct(solver):
    rng = random.Random(2)
    for _ in range(300):
        s = apply_moves(S, random_scramble(20, rng=rng))
        sol = solver.solve(s)
        assert len(sol) == solver.distance(s) <= 11
        assert is_solved(apply_moves(s, sol))
        assert solver.distance(apply_moves(s, ["R", "L'"])) == len(sol)
    assert solver.solve(S) == []
    assert solver.solve(apply_moves(S, ["R2", "U'"])) == ["U", "R2"]


def test_batched_distance(solver):
    states = np.stack([apply_moves(S, parse_algorithm(a)) for a in ["", "R", "R U", "R U F"]])
    assert list(solver.distance(states)) == [0, 1, 2, 3]


def test_states_at_depth(solver):
    for d, n in enumerate(KNOWN_LAYERS):
        pool = solver.states_at_depth(d)
        assert pool.size == n
        assert (solver.dist[pool[:50]] == d).all()
