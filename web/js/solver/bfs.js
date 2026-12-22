// Breadth-first search over the whole 2x2 state space.
//
// Starting from the solved state, BFS visits every state in order of distance,
// so it records the exact number of moves each state needs (half-turn metric,
// where U, U' and U2 each count as one move). Solving is then a walk downhill:
// from any state, some move always leads to a state one closer.

import { FIXED_CORNER_MOVES, applyMove, solvedState } from '../cube.js';
import { N_STATES, N_TWIST, encode, buildMoveTables } from './coords.js';

export const UNVISITED = 255;

/**
 * Run BFS from the solved state.
 * onLayer(depth, count) is called as each depth finishes.
 * Returns { dist: Uint8Array(N_STATES), layers: number[] }.
 */
export function runBFS(onLayer = () => {}) {
  const { permTable, twistTable, moves } = buildMoveTables();
  const M = moves.length;
  const dist = new Uint8Array(N_STATES).fill(UNVISITED);
  let frontier = new Uint32Array(N_STATES);
  let next = new Uint32Array(N_STATES);
  const start = encode(solvedState());
  dist[start] = 0;
  frontier[0] = start;
  let size = 1;
  const layers = [1];
  onLayer(0, 1);

  for (let depth = 1; size > 0; depth++) {
    let nextSize = 0;
    for (let f = 0; f < size; f++) {
      const idx = frontier[f];
      const p = Math.floor(idx / N_TWIST) * M, t = (idx % N_TWIST) * M;
      for (let m = 0; m < M; m++) {
        const n = permTable[p + m] * N_TWIST + twistTable[t + m];
        if (dist[n] === UNVISITED) { dist[n] = depth; next[nextSize++] = n; }
      }
    }
    if (nextSize === 0) break;
    [frontier, next] = [next, frontier];
    size = nextSize;
    layers.push(size);
    onLayer(depth, size);
  }
  return { dist, layers };
}

/** Moves needed to solve `state` (any orientation), from a BFS distance table. */
export function distance(dist, state) {
  return dist[encode(state)];
}

/**
 * An optimal solution: at each step take the first move that lowers the distance.
 * Uses only U, R and F turns (any D/L/B turn equals one of these plus a whole-cube rotation).
 */
export function solve(dist, state) {
  const moves = [];
  let s = state, d = distance(dist, s);
  if (d === UNVISITED) throw new Error('State not in table');
  while (d > 0) {
    const step = FIXED_CORNER_MOVES.find(m => distance(dist, applyMove(s, m)) === d - 1);
    if (!step) throw new Error('No downhill move: table is inconsistent');
    moves.push(step);
    s = applyMove(s, step);
    d--;
  }
  return moves;
}
