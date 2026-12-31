// DQN-guided best-first search. JS twin of src/cube2/agents/dqn_search.py (same results).
//
// Plain greedy play can loop forever. Here the network only *orders* a search that
// remembers every position it has seen:
//   - each position is generated once, so the search can never loop;
//   - there are 3,674,160 positions and all are reachable from each other, so it is
//     complete: given enough time it reaches the solved cube from anywhere;
//   - priority = WEIGHT * g - Q(s, a), g = path length so far. Q(s, a) ~ -(1 + moves left
//     after a), so this is weighted A* with the network as the distance estimate.
// A bad network makes the search slower, never wrong.

import { MOVES, isSolved } from '../cube.js';
import { encode } from './coords.js';
import { DQN_MOVES } from './dqn.js';

export const WEIGHT = 0.5;   // keep in sync with DEFAULT_WEIGHT in dqn_search.py

/** Binary min-heap ordered by (priority, insertion counter), as Python's heapq orders tuples. */
class Heap {
  constructor() { this.p = []; this.t = []; this.v = []; }
  get size() { return this.v.length; }
  less(i, j) { return this.p[i] < this.p[j] || (this.p[i] === this.p[j] && this.t[i] < this.t[j]); }
  swap(i, j) {
    for (const a of [this.p, this.t, this.v]) { const x = a[i]; a[i] = a[j]; a[j] = x; }
  }
  push(p, t, v) {
    this.p.push(p); this.t.push(t); this.v.push(v);
    let i = this.v.length - 1;
    while (i > 0) {
      const up = (i - 1) >> 1;
      if (!this.less(i, up)) break;
      this.swap(i, up); i = up;
    }
  }
  pop() {
    const top = this.v[0];
    const lastP = this.p.pop(), lastT = this.t.pop(), lastV = this.v.pop();
    const n = this.v.length;
    if (n > 0) {
      this.p[0] = lastP; this.t[0] = lastT; this.v[0] = lastV;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let m = i;
        if (l < n && this.less(l, m)) m = l;
        if (r < n && this.less(r, m)) m = r;
        if (m === i) break;
        this.swap(i, m); i = m;
      }
    }
    return top;
  }
}

/**
 * Search from `state` (any orientation) to a solved cube.
 * net: anything with q(state) -> 9 Q-values (a DQN, or a stand-in for tests).
 * Returns { moves, expansions, reason }: reason is 'solved', 'budget' (moves is null) or 'stopped'.
 * budget caps expansions; shouldStop() is polled every 64; onProgress(expansions) is called every 64.
 */
export function dqnSearch(net, state, { weight = WEIGHT, budget = Infinity, shouldStop = null, onProgress = null } = {}) {
  if (isSolved(state)) return { moves: [], expansions: 0, reason: 'solved' };
  const start = encode(state);
  const seen = new Set([start]);
  const parent = new Map();            // index -> [parent index, action]
  const states = new Map([[start, state]]);
  const depth = new Map([[start, 0]]);
  const heap = new Heap();
  let tick = 0, expansions = 0;

  const expand = idx => {
    const s = states.get(idx);
    const q = net.q(s);
    expansions++;
    const g = depth.get(idx) + 1;
    for (let a = 0; a < DQN_MOVES.length; a++) {
      const child = Uint8Array.from(s, (_, j) => s[MOVES[DQN_MOVES[a]].src[j]]);
      const ci = encode(child);
      if (seen.has(ci)) continue;
      seen.add(ci);
      parent.set(ci, [idx, a]);
      states.set(ci, child);
      depth.set(ci, g);
      heap.push(weight * g - q[a], tick++, ci);
    }
  };

  expand(start);
  while (heap.size > 0) {
    if (expansions >= budget) return { moves: null, expansions, reason: 'budget' };
    if (expansions % 64 === 0) {
      if (onProgress) onProgress(expansions);
      if (shouldStop && shouldStop()) return { moves: null, expansions, reason: 'stopped' };
    }
    let idx = heap.pop();
    if (isSolved(states.get(idx))) {
      const path = [];
      while (idx !== start) {
        const [p, a] = parent.get(idx);
        path.push(DQN_MOVES[a]);
        idx = p;
      }
      return { moves: path.reverse(), expansions, reason: 'solved' };
    }
    expand(idx);
  }
  throw new Error('search space exhausted without reaching solved: cannot happen');
}
