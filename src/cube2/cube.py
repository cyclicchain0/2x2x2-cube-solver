"""2x2x2 cube model. Python twin of web/js/cube.js, with identical indexing.

Coordinates: +x = R, +y = U, +z = F. Each of the 8 cubies sits at a position
in {-1, 1}^3. A state is a ``uint8`` array of 24 stickers, each holding a
colour index 0..5 (the face it belongs to when solved: U R F D L B).

Sticker index = face * 4 + row * 2 + col, read as each face looks in the
standard unfolded net::

         U
      L  F  R  B
         D

Functions accept a single state of shape (24,) or a batch of shape (..., 24).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

FACES = ("U", "R", "F", "D", "L", "B")

# normal: outward direction. right/down: in-plane axes as seen in the net.
_FACE_DEFS = {
    "U": ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
    "R": ((1, 0, 0), (0, 0, -1), (0, -1, 0)),
    "F": ((0, 0, 1), (1, 0, 0), (0, -1, 0)),
    "D": ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
    "L": ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "B": ((0, 0, -1), (-1, 0, 0), (0, -1, 0)),
}

# Which axis (0=x, 1=y, 2=z) and which layer (+1 / -1) each face turn moves.
FACE_AXIS = {
    "R": (0, 1), "L": (0, -1),
    "U": (1, 1), "D": (1, -1),
    "F": (2, 1), "B": (2, -1),
}


@dataclass(frozen=True)
class Sticker:
    index: int
    face: str
    pos: tuple[int, int, int]
    normal: tuple[int, int, int]


def _build_stickers() -> tuple[Sticker, ...]:
    out = []
    for f, face in enumerate(FACES):
        n, right, down = _FACE_DEFS[face]
        for row in range(2):
            for col in range(2):
                a, b = 2 * col - 1, 2 * row - 1
                pos = tuple(n[i] + right[i] * a + down[i] * b for i in range(3))
                out.append(Sticker(f * 4 + row * 2 + col, face, pos, n))
    return tuple(out)


STICKERS = _build_stickers()
_STICKER_BY_KEY = {(s.pos, s.normal): s.index for s in STICKERS}


def _rotate(v: Sequence[int], axis: int, quarter_turns: int) -> tuple[int, int, int]:
    """Rotate an integer vector by quarter_turns x 90 deg counter-clockwise about +axis."""
    x, y, z = v
    for _ in range(quarter_turns % 4):
        if axis == 0:
            y, z = -z, y
        elif axis == 1:
            z, x = -x, z
        else:
            x, y = -y, x
    return (x, y, z)


@dataclass(frozen=True)
class Move:
    name: str
    face: str
    axis: int
    layer: int
    quarter_turns: int   # about +axis, signed
    src: np.ndarray      # gather permutation: new[j] = old[src[j]]


def _build_move(face: str, suffix: str) -> Move:
    axis, layer = FACE_AXIS[face]
    cw = -layer  # a clockwise turn is -90 deg about the face's outward normal
    qt = -cw if suffix == "'" else 2 * cw if suffix == "2" else cw
    src = list(range(24))
    for s in STICKERS:
        if s.pos[axis] != layer:
            continue
        j = _STICKER_BY_KEY[(_rotate(s.pos, axis, qt), _rotate(s.normal, axis, qt))]
        src[j] = s.index
    arr = np.array(src, dtype=np.intp)
    arr.flags.writeable = False
    return Move(face + suffix, face, axis, layer, qt, arr)


MOVES: dict[str, Move] = {}
for _face in FACES:
    for _suffix in ("", "'", "2"):
        _m = _build_move(_face, _suffix)
        MOVES[_m.name] = _m
MOVE_NAMES: tuple[str, ...] = tuple(MOVES)

#: Moves that keep the DBL corner fixed. They reach every state (3,674,160),
#: so they're the usual action set for solvers and RL.
FIXED_CORNER_MOVES: tuple[str, ...] = ("U", "U'", "U2", "R", "R'", "R2", "F", "F'", "F2")

#: (n_moves, 24) gather table, for applying moves by action index in batches.
MOVE_TABLE = np.stack([MOVES[n].src for n in MOVE_NAMES])
FIXED_CORNER_TABLE = np.stack([MOVES[n].src for n in FIXED_CORNER_MOVES])


def solved_state() -> np.ndarray:
    return np.repeat(np.arange(6, dtype=np.uint8), 4)


def apply_move(state: np.ndarray, move: str | Move) -> np.ndarray:
    m = MOVES[move] if isinstance(move, str) else move
    return state[..., m.src]


def apply_moves(state: np.ndarray, moves: Iterable[str | Move]) -> np.ndarray:
    for m in moves:
        state = apply_move(state, m)
    return state


def apply_actions(states: np.ndarray, actions: np.ndarray, table: np.ndarray = FIXED_CORNER_TABLE) -> np.ndarray:
    """Batched: apply actions[i] (an index into ``table``'s rows) to states[i]. states: (B, 24)."""
    return np.take_along_axis(states, table[actions], axis=-1)


def expand(states: np.ndarray, table: np.ndarray = FIXED_CORNER_TABLE) -> np.ndarray:
    """All children of each state: (..., 24) -> (..., n_moves, 24)."""
    return states[..., table]


def is_solved(state: np.ndarray) -> np.ndarray | bool:
    """Every face a single colour (in any overall orientation). Works on batches."""
    faces = state.reshape(*state.shape[:-1], 6, 4)
    out = (faces == faces[..., :1]).all(axis=(-1, -2))
    return bool(out) if out.ndim == 0 else out


def invert_move(name: str) -> str:
    face, suffix = name[0], name[1:]
    return face + ("'" if suffix == "" else "" if suffix == "'" else "2")


def invert_moves(names: Sequence[str]) -> list[str]:
    return [invert_move(n) for n in reversed(names)]


_TOKEN = re.compile(r"^([UDLRFB])(2'?|'|’)?$", re.IGNORECASE)


def parse_algorithm(text: str) -> list[str]:
    """Parse "R U R' U2" (also accepts "R2'" and lower case). Raises ValueError on bad tokens."""
    out = []
    for tok in text.split():
        m = _TOKEN.match(tok)
        if not m:
            raise ValueError(f'Can\'t parse move "{tok}"')
        suffix = "" if not m[2] else "2" if m[2].startswith("2") else "'"
        out.append(m[1].upper() + suffix)
    return out


def net(state: np.ndarray) -> str:
    """The state as an unfolded net of face letters, for printing."""
    s = [FACES[c] for c in state]
    f = lambda face, row: " ".join(s[FACES.index(face) * 4 + row * 2: FACES.index(face) * 4 + row * 2 + 2])
    lines = [f"      {f('U', r)}" for r in range(2)]
    lines += ["  ".join(f(face, r) for face in "LFRB") for r in range(2)]
    lines += [f"      {f('D', r)}" for r in range(2)]
    return "\n".join(lines)


def random_scramble(length: int = 11, move_set: Sequence[str] = MOVE_NAMES,
                    rng: random.Random | None = None) -> list[str]:
    """Random scramble that never turns the same axis twice in a row."""
    rng = rng or random.Random()
    out: list[str] = []
    last_axis = -1
    while len(out) < length:
        name = rng.choice(move_set)
        if MOVES[name].axis == last_axis:
            continue
        out.append(name)
        last_axis = MOVES[name].axis
    return out
