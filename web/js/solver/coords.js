// Compact indexing of 2x2 states, for table-based search (and later RL).
//
// With the DBL corner held fixed, a state is the placement of the other 7
// corners (7! = 5040 permutations) and their twists (3^6 = 729; the 7th twist
// follows from the rest). index = perm * 729 + twist, in [0, 3,674,160).
//
// Any state can be brought to the fixed-DBL frame by relabelling colours
// (a whole-cube rotation), which doesn't change which moves solve it.

import { STICKERS, FIXED_CORNER_MOVES, applyMove } from '../cube.js';

export const N_PERM = 5040;
export const N_TWIST = 729;
export const N_STATES = N_PERM * N_TWIST;

const opposite = c => (c + 3) % 6;  // U<->D, R<->L, F<->B
const det = (a, b, c) =>
  a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);

// Corner positions 0..7 (7 = DBL, the fixed one). Each holds 3 sticker indices:
// slot 0 is the U/D-facing sticker, slots 1 and 2 follow counter-clockwise as seen from outside.
const FIXED = '-1,-1,-1';
const groups = new Map();
for (const s of STICKERS) {
  const k = s.pos.join(',');
  if (!groups.has(k)) groups.set(k, []);
  groups.get(k).push(s);
}
const POSITIONS = [...groups.entries()]
  .sort((a, b) => (a[0] === FIXED) - (b[0] === FIXED))
  .map(([, stickers]) => {
    const ud = stickers.find(s => s.normal[1] !== 0);
    let [a, b] = stickers.filter(s => s !== ud);
    if (det(ud.normal, a.normal, b.normal) < 0) [a, b] = [b, a];
    return [ud.index, a.index, b.index];
  });

// Colours of piece k in slot order when solved (piece k lives at position k).
const HOME = POSITIONS.map(slots => slots.map(i => i >> 2));
const colourKey = cs => cs.slice().sort().join('');
const PIECE_BY_COLOURS = new Map(HOME.map((cs, k) => [colourKey(cs), k]));

/** Relabel colours so the piece at DBL looks solved. Returns a new state. */
export function normalize(state) {
  const slots = POSITIONS[7], home = HOME[7];
  const map = new Uint8Array(6);
  for (let t = 0; t < 3; t++) {
    const c = state[slots[t]];
    map[c] = home[t];
    map[opposite(c)] = opposite(home[t]);
  }
  return state.map(c => map[c]);
}

function rankPerm(p) {
  let r = 0;
  for (let i = 0; i < 7; i++) {
    let smaller = 0;
    for (let j = i + 1; j < 7; j++) if (p[j] < p[i]) smaller++;
    r = r * (7 - i) + smaller;
  }
  return r;
}

function unrankPerm(r) {
  const digits = new Array(7);
  for (let i = 6; i >= 0; i--) { digits[i] = r % (7 - i); r = Math.floor(r / (7 - i)); }
  const pool = [0, 1, 2, 3, 4, 5, 6];
  return digits.map(d => pool.splice(d, 1)[0]);
}

/** State (any orientation) -> index in [0, N_STATES). */
export function encode(state) {
  const s = normalize(state);
  const perm = new Array(7);
  let twist = 0;
  for (let j = 0; j < 7; j++) {
    const colours = POSITIONS[j].map(i => s[i]);
    const piece = PIECE_BY_COLOURS.get(colourKey(colours));
    if (piece === undefined || piece === 7) throw new Error('Invalid cube state');
    perm[j] = piece;
    if (j < 6) twist = twist * 3 + colours.findIndex(c => c === 0 || c === 3);
  }
  return rankPerm(perm) * N_TWIST + twist;
}

/** Index -> state (in the fixed-DBL frame). */
export function decode(index) {
  const perm = unrankPerm(Math.floor(index / N_TWIST));
  let t = index % N_TWIST;
  const twists = new Array(8).fill(0);
  let sum = 0;
  for (let j = 5; j >= 0; j--) { twists[j] = t % 3; sum += twists[j]; t = Math.floor(t / 3); }
  twists[6] = (3 - (sum % 3)) % 3;
  perm.push(7);
  const state = new Uint8Array(24);
  for (let j = 0; j < 8; j++) {
    const o = twists[j], colours = HOME[perm[j]];
    for (let k = 0; k < 3; k++) state[POSITIONS[j][(o + k) % 3]] = colours[k];
  }
  return state;
}

/**
 * Move tables for the 9 fixed-corner moves, on the two coordinates separately:
 * next index = permTable[p*9+m] * 729 + twistTable[t*9+m].
 */
export function buildMoveTables(moves = FIXED_CORNER_MOVES) {
  const M = moves.length;
  const permTable = new Uint16Array(N_PERM * M);
  const twistTable = new Uint16Array(N_TWIST * M);
  for (let p = 0; p < N_PERM; p++) {
    const s = decode(p * N_TWIST);
    moves.forEach((m, k) => { permTable[p * M + k] = Math.floor(encode(applyMove(s, m)) / N_TWIST); });
  }
  for (let t = 0; t < N_TWIST; t++) {
    const s = decode(t);
    moves.forEach((m, k) => { twistTable[t * M + k] = encode(applyMove(s, m)) % N_TWIST; });
  }
  return { moves, permTable, twistTable };
}
