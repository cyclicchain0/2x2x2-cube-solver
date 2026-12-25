"""The Python package must match the browser implementation exactly.

js_reference.json is exported from web/js by tests/fixtures/export_js_reference.py.
Regenerate it after changing either implementation's indexing.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from cube2 import MOVES, apply_moves, encode, normalize, solved_state

REF = json.loads((Path(__file__).parent / "fixtures" / "js_reference.json").read_text())
CASES = REF["cases"]


def test_layers(solver):
    assert solver.layers == REF["layers"]


def test_move_permutations():
    assert set(REF["moves"]) == set(MOVES)
    for name, src in REF["moves"].items():
        assert list(MOVES[name].src) == src, name


@pytest.mark.parametrize("case", CASES, ids=lambda c: " ".join(c["scramble"]))
def test_case(case, solver):
    state = apply_moves(solved_state(), case["scramble"])
    assert state.tolist() == case["state"]
    assert normalize(state).tolist() == case["normalized"]
    assert encode(state) == case["index"]
    assert solver.distance(state) == case["distance"]
    assert solver.solve(state) == case["solution"]


def test_batched_encode_matches_js():
    states = np.array([c["state"] for c in CASES], dtype=np.uint8)
    assert encode(states).tolist() == [c["index"] for c in CASES]
