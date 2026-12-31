import random

import numpy as np
import pytest

from cube2 import apply_moves, encode, is_solved, parse_algorithm, random_scramble, solved_state
from cube2.agents.dqn_search import best_first_search
from cube2.cube import FIXED_CORNER_MOVES, MOVES
from cube2.qnet import QNet

S = solved_state()


class Constant:
    """A useless heuristic: every move looks equally good."""
    def q(self, states):
        return np.zeros(9)


class Misleading:
    """An adversarial heuristic: prefers repeating the previous kind of move (R, then R, ...)."""
    def q(self, states):
        return np.array([0, 0, 0, 5, 5, 5, 0, 0, 0], dtype=float)


@pytest.fixture(scope="module")
def qnet():
    return QNet.from_web("dqn")


def replay(state, moves):
    return apply_moves(state, moves)


def test_solves_and_path_has_no_repeated_position(qnet):
    rng = random.Random(0)
    for _ in range(25):
        s = apply_moves(S, random_scramble(20, rng=rng))
        r = best_first_search(qnet, s)
        assert r.moves is not None and is_solved(replay(s, r.moves))
        visited = [encode(s)]
        for m in r.moves:
            s = s[MOVES[m].src]
            visited.append(encode(s))
        assert len(set(visited)) == len(visited), "the search path revisited a position"


def test_solved_state_needs_no_moves(qnet):
    assert best_first_search(qnet, S).moves == []


def test_hardest_positions(solver, qnet):
    """Positions 11 moves away (where the plain network fails) are all solved."""
    pool = solver.states_at_depth(11)
    from cube2 import decode
    for i in np.random.default_rng(0).choice(pool, 12, replace=False):
        s = decode(int(i))
        r = best_first_search(qnet, s)
        assert r.moves is not None and is_solved(replay(s, r.moves))


@pytest.mark.parametrize("heuristic", [Constant(), Misleading()])
@pytest.mark.parametrize("weight", [0.0, 0.5, 1.0])
def test_completeness_does_not_depend_on_the_heuristic(heuristic, weight):
    """With a heuristic that carries no information (or points the wrong way) the search
    still finishes: it is slower, not stuck. This is the guarantee the visited set gives."""
    s = apply_moves(S, parse_algorithm("R U F' R2"))
    r = best_first_search(heuristic, s, weight=weight, budget=200_000)
    assert r.moves is not None and is_solved(replay(s, r.moves))


def test_budget_stops_the_search(qnet):
    s = apply_moves(S, parse_algorithm("R U2 F' R F U' R2 F2 U R'"))
    r = best_first_search(Constant(), s, weight=0.0, budget=50)
    assert r.moves is None and r.expansions == 50


def test_works_on_a_rotated_cube(qnet):
    """A cube turned as a whole (here R L') is solved just the same; the route may differ,
    because the network sees a differently labelled but equivalent position."""
    s = apply_moves(S, parse_algorithm("R U F' R2 U2 L"))
    rotated = apply_moves(s, ["R", "L'"])
    r = best_first_search(qnet, rotated)
    assert r.moves is not None and is_solved(replay(rotated, r.moves))


def test_exported_search_reference_matches_python(qnet):
    """web/models/dqn.json carries Python's search results; the browser test checks JS against them."""
    ref = qnet.meta["search_check"]
    assert ref["weight"] == 0.5
    for state, moves, expansions in zip(ref["states"], ref["moves"], ref["expansions"]):
        r = best_first_search(qnet, np.array(state, dtype=np.uint8), ref["weight"])
        assert r.moves == moves and r.expansions == expansions
