// Solver engine: no DOM. Every solver answers the same question,
//   analyze(id, state) -> Result
// so the UI can run any of them on the current position, compare them, and play the chosen one.
//
// Result = {
//   id,            solver id
//   solved,        true if `moves` end at a solved cube
//   moves,         the solver's moves (for an unsolved result: its failed attempt)
//   states,        states[i] is the cube before moves[i]; states.at(-1) is where it ends up
//   reason,        when not solved: 'loop' (revisited a position) | 'limit' (ran out of moves)
//   limit,         move limit that applied (for reason 'limit')
//   ms,            time the solver itself took
//   startDistance, endDistance, best   exact distances (from the BFS table) at the start,
//                                      at the end, and the closest point along the way
// }
//
// To add a solver: add an entry to SOLVERS, then a branch in `run()` that returns
// { moves, states, solved, reason?, limit? }, and make `status()` report when it is ready.

import { applyMove } from './cube.js';
import { solve as bfsSolve, distance } from './solver/bfs.js';
import { loadDQN } from './solver/dqn.js';

export const SOLVERS = [
  {
    id: 'bfs',
    name: 'BFS',
    kind: 'Optimal search',
    about: 'Looks up the exact distance of all 3,674,160 positions and always takes a move that ' +
      'gets one step closer. It never fails and always finds a shortest solution.',
  },
  {
    id: 'dqn',
    name: 'DQN',
    kind: 'Neural network',
    about: 'A network trained by reinforcement learning picks each move from the cube alone, with ' +
      'no lookup table. It is fast, but it only solves positions within about 5 moves of solved ' +
      'reliably, and can get stuck on harder ones.',
  },
];

const CACHE_LIMIT = 2000;

export function createEngine() {
  let dist = null;
  let dqn = null;
  let dqnError = null;
  const cache = new Map();

  function run(id, state) {
    if (id === 'bfs') {
      const moves = bfsSolve(dist, state);
      const states = [state];
      for (const m of moves) states.push(applyMove(states[states.length - 1], m));
      return { moves, states, solved: true };
    }
    if (id === 'dqn') {
      const r = dqn.rollout(state);
      const limit = dqn.meta.max_moves;
      return {
        moves: r.moves, states: r.states, solved: r.solved,
        reason: r.solved ? null : r.moves.length >= limit ? 'limit' : 'loop', limit,
      };
    }
    throw new Error(`Unknown solver: ${id}`);
  }

  return {
    /** Give the engine the BFS distance table (every solver's results are scored against it). */
    setDistances(d) { dist = d; cache.clear(); },

    /** Load the DQN weights. Resolves either way; check status('dqn'). */
    async loadModels() {
      try {
        dqn = await loadDQN(new URL('../models/dqn', import.meta.url).href);
        const err = dqn.selfCheck();
        if (err > 1e-3) throw new Error(`model check failed (max error ${err})`);
      } catch (e) {
        console.error(e);
        dqn = null;
        dqnError = e;
      }
      cache.clear();
    },

    /** 'loading' | 'ready' | 'failed' */
    status(id) {
      if (id === 'bfs') return dist ? 'ready' : 'loading';
      if (id === 'dqn') return dqnError ? 'failed' : dqn && dist ? 'ready' : 'loading';
      return 'failed';
    },

    distance(state) { return dist ? distance(dist, state) : null; },

    /** Run a solver on a state (cached). Throws if the solver isn't ready. */
    analyze(id, state) {
      const key = `${id}:${state.join('')}`;
      const hit = cache.get(key);
      if (hit) return hit;
      if (this.status(id) !== 'ready') throw new Error(`${id} is not ready`);
      const t0 = performance.now();
      const path = run(id, state);
      const ms = performance.now() - t0;           // the solver only; scoring below isn't counted
      const dists = path.states.map(s => distance(dist, s));
      const result = {
        id, ...path, ms,
        startDistance: dists[0], endDistance: dists[dists.length - 1], best: Math.min(...dists),
      };
      if (cache.size >= CACHE_LIMIT) cache.clear();
      cache.set(key, result);
      return result;
    },
  };
}
