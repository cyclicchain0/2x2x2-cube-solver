import random

import numpy as np
import pytest

from cube2 import (
    FIXED_CORNER_TABLE, MOVES, STICKERS, apply_actions, apply_move, apply_moves, expand,
    invert_moves, is_solved, net, parse_algorithm, random_scramble, solved_state,
)

S = solved_state()


def idx(face: str, i: int) -> int:
    return "URFDLB".index(face) * 4 + i


def test_stickers_form_8_corners():
    assert len(STICKERS) == 24
    counts: dict = {}
    for s in STICKERS:
        counts[s.pos] = counts.get(s.pos, 0) + 1
    assert len(counts) == 8 and set(counts.values()) == {3}


def test_moves_are_permutations():
    for m in MOVES.values():
        assert sorted(m.src) == list(range(24)), m.name


@pytest.mark.parametrize("f", list("URFDLB"))
def test_move_algebra(f):
    assert (apply_moves(S, [f] * 4) == S).all()
    assert (apply_moves(S, [f, f + "'"]) == S).all()
    assert (apply_move(S, f + "2") == apply_moves(S, [f, f])).all()


def test_sexy_move_has_order_6():
    sexy = parse_algorithm("R U R' U'")
    s = S
    for k in range(1, 7):
        s = apply_moves(s, sexy)
        assert is_solved(s) == (k == 6)


def test_turn_directions():
    s = apply_move(S, "R")
    assert s[idx("U", 1)] == s[idx("U", 3)] == 2       # F colour moved up to U
    assert s[idx("B", 0)] == s[idx("B", 2)] == 0
    assert apply_move(S, "U")[idx("L", 0)] == 2         # F top row -> L
    assert apply_move(S, "F")[idx("R", 0)] == 0         # U bottom row -> R
    assert apply_move(S, "D")[idx("R", 2)] == 2
    assert apply_move(S, "L")[idx("F", 0)] == 0
    assert apply_move(S, "B")[idx("L", 0)] == 0


def test_rotated_cube_counts_as_solved():
    assert is_solved(apply_moves(S, ["R", "L'"]))


def test_scramble_inverse():
    rng = random.Random(0)
    for _ in range(200):
        moves = random_scramble(25, rng=rng)
        assert (apply_moves(apply_moves(S, moves), invert_moves(moves)) == S).all()


def test_parse_algorithm():
    assert parse_algorithm(" r U2 F' B2' D’ ") == ["R", "U2", "F'", "B2", "D'"]
    with pytest.raises(ValueError):
        parse_algorithm("R M")


def test_batched_ops_match_single():
    rng = np.random.default_rng(0)
    states = np.stack([apply_moves(S, random_scramble(10, rng=random.Random(i))) for i in range(32)])
    actions = rng.integers(0, 9, size=32)
    out = apply_actions(states, actions)
    for s, a, o in zip(states, actions, out):
        assert (s[FIXED_CORNER_TABLE[a]] == o).all()
    children = expand(states)
    assert children.shape == (32, 9, 24)
    assert (children[:, 4] == states[:, FIXED_CORNER_TABLE[4]]).all()
    assert expand(S).shape == (9, 24)
    assert is_solved(states).shape == (32,)


def test_net_shows_solved_faces():
    assert net(S).splitlines()[0].split() == ["U", "U"]
