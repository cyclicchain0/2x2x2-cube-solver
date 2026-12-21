// Pure 2x2x2 cube model: no rendering code, so solvers / RL code can reuse it.
//
// Coordinates: +x = R, +y = U, +z = F. Each of the 8 cubies sits at a position
// in {-1, 1}^3. The state is 24 stickers, each holding a colour index 0..5
// (the face it belongs to when solved: U R F D L B).
//
// Sticker index = face * 4 + row * 2 + col, read as each face looks in the
// standard unfolded net:
//
//          U
//       L  F  R  B
//          D

export const FACES = ['U', 'R', 'F', 'D', 'L', 'B'];

// normal: outward direction. right/down: in-plane axes as seen in the net.
const FACE_DEFS = {
  U: { n: [0, 1, 0], right: [1, 0, 0], down: [0, 0, 1] },
  R: { n: [1, 0, 0], right: [0, 0, -1], down: [0, -1, 0] },
  F: { n: [0, 0, 1], right: [1, 0, 0], down: [0, -1, 0] },
  D: { n: [0, -1, 0], right: [1, 0, 0], down: [0, 0, -1] },
  L: { n: [-1, 0, 0], right: [0, 0, 1], down: [0, -1, 0] },
  B: { n: [0, 0, -1], right: [-1, 0, 0], down: [0, -1, 0] },
};

// Which axis (0=x, 1=y, 2=z) and which layer (+1 / -1) each face turn moves.
export const FACE_AXIS = {
  R: { axis: 0, layer: 1 }, L: { axis: 0, layer: -1 },
  U: { axis: 1, layer: 1 }, D: { axis: 1, layer: -1 },
  F: { axis: 2, layer: 1 }, B: { axis: 2, layer: -1 },
};

/** Geometry of every sticker: { index, face, pos: [x,y,z], normal: [x,y,z] }. */
export const STICKERS = [];
FACES.forEach((face, f) => {
  const { n, right, down } = FACE_DEFS[face];
  for (let row = 0; row < 2; row++) {
    for (let col = 0; col < 2; col++) {
      const a = 2 * col - 1, b = 2 * row - 1;
      const pos = [0, 1, 2].map(i => n[i] + right[i] * a + down[i] * b);
      STICKERS.push({ index: f * 4 + row * 2 + col, face, pos, normal: n.slice() });
    }
  }
});

const key = (pos, normal) => pos.join(',') + '|' + normal.join(',');
const STICKER_BY_KEY = new Map(STICKERS.map(s => [key(s.pos, s.normal), s.index]));

/** Rotate an integer vector by `quarterTurns` × 90° counter-clockwise about +axis (right-hand rule). */
function rotate(v, axis, quarterTurns) {
  let [x, y, z] = v;
  for (let t = 0; t < ((quarterTurns % 4) + 4) % 4; t++) {
    if (axis === 0) [y, z] = [-z, y];
    else if (axis === 1) [z, x] = [-x, z];
    else [x, y] = [-y, x];
  }
  return [x, y, z];
}

function buildMove(face, suffix) {
  const { axis, layer } = FACE_AXIS[face];
  // A clockwise turn (looking at the face) is -90° about the face's outward normal.
  const cw = -layer;                       // quarter turns about +axis
  const quarterTurns = suffix === "'" ? -cw : suffix === '2' ? 2 * cw : cw;
  // gather permutation: newState[j] = oldState[src[j]]
  const src = Array.from({ length: 24 }, (_, i) => i);
  for (const s of STICKERS) {
    if (s.pos[axis] !== layer) continue;
    const j = STICKER_BY_KEY.get(key(rotate(s.pos, axis, quarterTurns), rotate(s.normal, axis, quarterTurns)));
    src[j] = s.index;
  }
  return {
    name: face + suffix,
    face, axis, layer, quarterTurns,
    angle: quarterTurns * Math.PI / 2,     // signed radians about +axis, for animation
    src: Uint8Array.from(src),
  };
}

/** All 18 face turns, keyed by name: U U' U2 R R' R2 ... */
export const MOVES = {};
for (const face of FACES) for (const suffix of ['', "'", '2']) {
  const m = buildMove(face, suffix);
  MOVES[m.name] = m;
}
export const MOVE_NAMES = Object.keys(MOVES);

/**
 * Moves that keep the DBL corner fixed. Every 2x2 state is reachable with these
 * alone (3,674,160 states), which makes them the usual action set for solvers / RL.
 */
export const FIXED_CORNER_MOVES = ['U', "U'", 'U2', 'R', "R'", 'R2', 'F', "F'", 'F2'];

export function solvedState() {
  return Uint8Array.from({ length: 24 }, (_, i) => i >> 2);
}

export function applyMove(state, move) {
  const m = typeof move === 'string' ? MOVES[move] : move;
  if (!m) throw new Error(`Unknown move: ${move}`);
  const out = new Uint8Array(24);
  for (let j = 0; j < 24; j++) out[j] = state[m.src[j]];
  return out;
}

export function applyMoves(state, moves) {
  return moves.reduce(applyMove, state);
}

/** Solved = every face a single colour (whatever the cube's overall orientation). */
export function isSolved(state) {
  for (let f = 0; f < 6; f++) {
    const c = state[f * 4];
    if (state[f * 4 + 1] !== c || state[f * 4 + 2] !== c || state[f * 4 + 3] !== c) return false;
  }
  return true;
}

export function invertMove(name) {
  const face = name[0], suffix = name.slice(1);
  return face + (suffix === '' ? "'" : suffix === "'" ? '' : '2');
}

export function invertMoves(names) {
  return names.slice().reverse().map(invertMove);
}

/** Parse "R U R' U2" (also accepts "R2'" and lower case). Throws on bad tokens. */
export function parseAlgorithm(text) {
  return text.trim().split(/\s+/).filter(Boolean).map(tok => {
    const m = /^([UDLRFB])(2'?|'|’)?$/i.exec(tok);
    if (!m) throw new Error(`Can't parse move "${tok}"`);
    const suffix = !m[2] ? '' : m[2].startsWith('2') ? '2' : "'";
    return m[1].toUpperCase() + suffix;
  });
}

/** Random scramble that never turns the same axis twice in a row. */
export function randomScramble(length = 11, moveSet = MOVE_NAMES, rng = Math.random) {
  const out = [];
  let lastAxis = -1;
  while (out.length < length) {
    const name = moveSet[Math.floor(rng() * moveSet.length)];
    const axis = MOVES[name].axis;
    if (axis === lastAxis) continue;
    out.push(name);
    lastAxis = axis;
  }
  return out;
}
