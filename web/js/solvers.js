// Solver engine: no DOM. Every solver answers the same question,
//   await engine.analyze(id, state, options) -> Result
// so the UI can run any of them on a position, compare them, batch-test them and play the chosen one.
//
// Result = {
//   id,            solver id
//   solved,        true if `moves` end at a solved cube
//   moves,         the solver's moves (for an unsolved result: its failed attempt, or [])
//   states,        states[i] is the cube before moves[i]; states.at(-1) is where it ends up
//   reason,        when not solved: 'loop' (greedy network revisited a position) | 'limit'
//                  (greedy network ran out of moves) | 'budget' (search hit its position limit)
//   limit,         the move / position limit that applied
//   expansions,    positions explored (search only)
//   ms,            time the solver itself took
//   startDistance, endDistance, best   exact distances (from the BFS table) at the start,
//                                      at the end, and the closest point along the way
// }
//
// options: { fresh: skip the cache, budget: position limit for the search,
//            onProgress(expansions), signal: AbortSignal to cancel a running search }
//
// To add a solver: add an entry to SOLVERS, a branch in `runSync()` (or an async one like the
// search), and make `status()` report when it is ready.

import { applyMove } from './cube.js';
import { solve as bfsSolve, distance } from './solver/bfs.js';
import { loadDQN } from './solver/dqn.js';
import { WEIGHT } from './solver/search.js';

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
    kind: 'Neural network alone',
    fallback: 'dqn-search',   // offered when this solver fails: carry on from the current position
    about: 'A network trained by reinforcement learning picks each move from the cube alone, with ' +
      'no lookup table. It is fast, but it only solves positions within about 5 moves of solved ' +
      'reliably, and can get stuck repeating moves on harder ones.',
  },
  {
    id: 'dqn-search',
    name: 'DQN + search',
    kind: 'Network-guided search',
    about: 'The same network, but used to decide which position to explore next, while remembering ' +
      'every position already seen. It can never repeat itself, and because there are only 3.67 ' +
      'million positions it always finds a solution in the end. Solutions are a few moves longer than optimal.',
  },
];

const CACHE_LIMIT = 2000;
const abortError = () => Object.assign(new Error('Cancelled'), { name: 'AbortError' });

/** The guided search, run in a worker. One search at a time; aborting terminates the worker. */
class SearchClient {
  constructor(modelUrl, onStatus) {
    this.modelUrl = modelUrl;
    this.onStatus = onStatus;
    this.state = 'loading';                 // loading | ready | failed
    this.worker = null;
    this.readyPromise = null;
    this.pending = new Map();
    this.nextId = 1;
    this.chain = Promise.resolve();
  }

  ensure() {
    if (this.readyPromise) return this.readyPromise;
    const worker = new Worker(new URL('./solver/search.worker.js', import.meta.url), { type: 'module' });
    this.worker = worker;
    this.readyPromise = new Promise((resolve, reject) => {
      this.resolveReady = resolve;
      this.rejectReady = reject;
    });
    this.readyPromise.catch(() => {});      // reported through state / the caller, not as an unhandled rejection
    worker.onmessage = ({ data }) => this.onMessage(data);
    worker.onerror = e => this.fail(new Error(e.message || 'search worker error'));
    worker.postMessage({ type: 'init', modelUrl: this.modelUrl });
    return this.readyPromise;
  }

  onMessage(data) {
    if (data.type === 'ready') {
      this.state = 'ready';
      this.resolveReady();
      this.onStatus();
      return;
    }
    const p = this.pending.get(data.id);
    if (!p) return;
    if (data.type === 'progress') p.onProgress?.(data.expansions);
    else if (data.type === 'result') { this.pending.delete(data.id); p.resolve(data); }
    else if (data.type === 'error') { this.pending.delete(data.id); p.reject(new Error(data.message)); }
  }

  /** Kill the worker; everything in flight fails with `err`. The next solve starts a fresh worker. */
  terminate(err) {
    this.worker?.terminate();
    this.worker = null;
    this.readyPromise = null;
    for (const p of this.pending.values()) p.reject(err);
    this.pending.clear();
  }

  fail(err) {
    console.error(err);
    const wasLoading = this.state === 'loading';
    this.terminate(err);
    this.rejectReady?.(err);
    if (wasLoading) { this.state = 'failed'; this.onStatus(); }
  }

  solve(state, { budget, onProgress, signal } = {}) {
    const run = async () => {
      if (signal?.aborted) throw abortError();
      await this.ensure();
      if (signal?.aborted) throw abortError();
      const id = this.nextId++;
      let onAbort;
      try {
        return await new Promise((resolve, reject) => {
          this.pending.set(id, { resolve, reject, onProgress });
          onAbort = () => this.terminate(abortError());
          signal?.addEventListener('abort', onAbort, { once: true });
          this.worker.postMessage({ type: 'solve', id, state, budget: budget ?? null, weight: WEIGHT });
        });
      } finally {
        signal?.removeEventListener('abort', onAbort);
      }
    };
    const p = this.chain.then(run, run);    // one at a time
    this.chain = p.catch(() => {});
    return p;
  }
}

export function createEngine() {
  let dist = null;
  let dqn = null;
  let dqnError = null;
  let started = false;
  const info = { layers: [], bfsSeconds: null, bfsError: null };
  const cache = new Map();
  const listeners = [];
  const notify = () => { for (const fn of listeners) fn(); };
  const search = new SearchClient(new URL('../models/dqn', import.meta.url).href, notify);

  /** Solvers that run on the main thread and return at once. */
  function runSync(id, state) {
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

  async function runSearch(state, { budget, onProgress, signal }) {
    const r = await search.solve(state, { budget, onProgress, signal });
    if (!r.moves) {
      return { moves: [], states: [state], solved: false, reason: 'budget', limit: budget, expansions: r.expansions, ms: r.ms };
    }
    const states = [state];
    for (const m of r.moves) states.push(applyMove(states[states.length - 1], m));
    return { moves: r.moves, states, solved: true, expansions: r.expansions, ms: r.ms };
  }

  const engine = {
    info,
    get dist() { return dist; },

    onChange(fn) { listeners.push(fn); },

    /** Start building the BFS table and loading the models. Safe to call twice. */
    start() {
      if (started) return;
      started = true;
      const worker = new Worker(new URL('./solver/bfs.worker.js', import.meta.url), { type: 'module' });
      worker.onmessage = ({ data }) => {
        if (data.type === 'layer') {
          info.layers[data.depth] = data.count;
            notify();
        } else if (data.type === 'done') {
          info.layers = data.layers;
          info.bfsSeconds = data.ms / 1000;
          dist = data.dist;
          cache.clear();
          worker.terminate();
          notify();
        }
      };
      worker.onerror = e => { info.bfsError = e.message; notify(); };

      loadDQN(new URL('../models/dqn', import.meta.url).href)
        .then(net => {
          const err = net.selfCheck();
          if (err > 1e-3) throw new Error(`model check failed (max error ${err})`);
          dqn = net;
        })
        .catch(e => { console.error(e); dqnError = e; })
        .finally(() => { cache.clear(); notify(); });
      search.ensure().catch(() => {});
    },

    /** 'loading' | 'ready' | 'failed' */
    status(id) {
      if (id === 'bfs') return info.bfsError ? 'failed' : dist ? 'ready' : 'loading';
      if (id === 'dqn') return dqnError ? 'failed' : dqn && dist ? 'ready' : 'loading';
      if (id === 'dqn-search') return search.state === 'failed' ? 'failed' : search.state === 'ready' && dist ? 'ready' : 'loading';
      return 'failed';
    },

    distance(state) { return dist ? distance(dist, state) : null; },

    async analyze(id, state, { fresh = false, budget, onProgress, signal } = {}) {
      const key = `${id}:${state.join('')}`;
      if (!fresh && cache.has(key)) return cache.get(key);
      if (this.status(id) !== 'ready') throw new Error(`${id} is not ready`);

      let path;
      if (id === 'dqn-search') {
        path = await runSearch(state, { budget, onProgress, signal });
      } else {
        const t0 = performance.now();
        path = runSync(id, state);
        path.ms = performance.now() - t0;       // the solver only; scoring below isn't counted
      }
      const dists = path.states.map(s => distance(dist, s));
      const result = {
        id, ...path,
        startDistance: dists[0], endDistance: dists[dists.length - 1], best: Math.min(...dists),
      };
      if (result.reason !== 'budget') {          // a budget stop depends on the budget, so don't reuse it
        if (cache.size >= CACHE_LIMIT) cache.clear();
        cache.set(key, result);
      }
      return result;
    },

    /** Cancel the running search (if any) and free its worker. */
    cancelSearch() { search.terminate(abortError()); },

    /** The search function with the loaded network, for tests: (state, options) -> result. */
    get network() { return dqn; },
  };
  return engine;
}
