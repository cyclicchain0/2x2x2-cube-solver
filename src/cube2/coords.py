"""Compact indexing of 2x2 states. Python twin of web/js/solver/coords.js.

With the DBL corner held fixed, a state is the placement of the other 7 corners
(7! = 5040 permutations) and their twists (3^6 = 729; the 7th twist follows from
the rest). index = perm * 729 + twist, in [0, 3,674,160).

Any state is first brought to the fixed-DBL frame by relabelling colours (a
whole-cube rotation), which doesn't change which moves solve it.

encode / decode / normalize accept a single state (24,) or a batch (B, 24).
"""

from __future__ import annotations

from itertools import permutations

import numpy as np

from .cube import FIXED_CORNER_MOVES, MOVES, STICKERS

N_PERM = 5040
N_TWIST = 729
N_STATES = N_PERM * N_TWIST

_FIXED = (-1, -1, -1)


def _positions() -> np.ndarray:
    """(8, 3) sticker indices per corner position; position 7 is DBL.

    Slot 0 is the U/D-facing sticker; slots 1 and 2 follow counter-clockwise seen from outside.
    """
    groups: dict[tuple, list] = {}
    for s in STICKERS:
        groups.setdefault(s.pos, []).append(s)
    keys = sorted(groups, key=lambda k: k == _FIXED)  # stable: JS insertion order, DBL last
    out = []
    for k in keys:
        stickers = groups[k]
        ud = next(s for s in stickers if s.normal[1] != 0)
        a, b = (s for s in stickers if s is not ud)
        if np.linalg.det(np.array([ud.normal, a.normal, b.normal])) < 0:
            a, b = b, a
        out.append((ud.index, a.index, b.index))
    return np.array(out, dtype=np.intp)


POSITIONS = _positions()
HOME = POSITIONS >> 2                      # (8, 3) colours of piece k in slot order
_OPP = np.array([3, 4, 5, 0, 1, 2], dtype=np.uint8)

# piece id from the set of its three colours, as a 6-bit mask
_PIECE_BY_MASK = np.full(64, -1, dtype=np.intp)
for _k, _cs in enumerate(HOME):
    _PIECE_BY_MASK[sum(1 << int(c) for c in _cs)] = _k

# Lehmer ranking of 7-permutations, matching rankPerm/unrankPerm in coords.js
PERMS = np.array(list(permutations(range(7))), dtype=np.int8)   # lexicographic == rank order
_RADIX = np.array([720, 120, 24, 6, 2, 1, 1])
_POW3 = 3 ** np.arange(5, -1, -1)


def _batch(state: np.ndarray) -> tuple[np.ndarray, bool]:
    s = np.asarray(state)
    return (s[None], True) if s.ndim == 1 else (s, False)


def normalize(state: np.ndarray) -> np.ndarray:
    """Relabel colours so the piece at DBL looks solved."""
    s, single = _batch(state)
    rows = np.arange(len(s))[:, None]
    c = s[:, POSITIONS[7]]                              # (B, 3)
    cmap = np.zeros((len(s), 6), dtype=np.uint8)
    cmap[rows, c] = HOME[7]
    cmap[rows, _OPP[c]] = _OPP[HOME[7]]
    out = np.take_along_axis(cmap, s.astype(np.intp), axis=1)
    return out[0] if single else out


def encode(state: np.ndarray) -> int | np.ndarray:
    """State(s) in any orientation -> index in [0, N_STATES)."""
    s, single = _batch(state)
    s = normalize(s)
    colours = s[:, POSITIONS[:7]].astype(np.intp)       # (B, 7, 3)
    pieces = _PIECE_BY_MASK[(1 << colours).sum(-1)]     # (B, 7)
    if (pieces < 0).any() or (pieces == 7).any():
        raise ValueError("Invalid cube state")
    twists = (colours % 3 == 0).argmax(-1)              # slot holding the U/D colour
    smaller = np.stack([(pieces[:, i + 1:] < pieces[:, i:i + 1]).sum(1) for i in range(7)], 1)
    idx = (smaller @ _RADIX) * N_TWIST + twists[:, :6] @ _POW3
    return int(idx[0]) if single else idx


def decode(index: int | np.ndarray) -> np.ndarray:
    """Index(es) -> state(s) in the fixed-DBL frame."""
    idx = np.atleast_1d(np.asarray(index, dtype=np.int64))
    B = len(idx)
    perm = np.concatenate([PERMS[idx // N_TWIST], np.full((B, 1), 7, np.int8)], 1).astype(np.intp)
    twists = np.zeros((B, 8), dtype=np.intp)
    twists[:, :6] = (idx[:, None] % N_TWIST) // _POW3 % 3
    twists[:, 6] = (3 - twists[:, :6].sum(1) % 3) % 3
    out = np.empty((B, 24), dtype=np.uint8)
    rows = np.arange(B)
    for j in range(8):
        for k in range(3):
            out[rows, POSITIONS[j][(twists[:, j] + k) % 3]] = HOME[perm[:, j], k]
    return out[0] if np.ndim(index) == 0 else out


def build_move_tables(moves=FIXED_CORNER_MOVES) -> tuple[np.ndarray, np.ndarray]:
    """Per-coordinate move tables for moves that keep DBL fixed.

    next index = perm_table[p, m] * 729 + twist_table[t, m].
    """
    srcs = [MOVES[m].src for m in moves]
    perm_states = decode(np.arange(N_PERM) * N_TWIST)
    twist_states = decode(np.arange(N_TWIST))
    perm_table = np.stack([encode(perm_states[:, src]) // N_TWIST for src in srcs], 1).astype(np.int32)
    twist_table = np.stack([encode(twist_states[:, src]) % N_TWIST for src in srcs], 1).astype(np.int32)
    return perm_table, twist_table
