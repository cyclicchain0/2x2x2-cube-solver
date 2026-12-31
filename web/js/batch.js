// Batch testing: run several solvers on many positions and compare them. No DOM.
//
// Positions are sampled from the BFS table (so each has a known optimal length) with a
// seeded generator, so the same settings always give the same positions.
//   'random'  uniform over all positions: what a real random scramble looks like
//             (most are 8-10 moves from solved)
//   'spread'  evenly over distances 1-11 (the same idea as the Python benchmark)
//   'depth'   all exactly `depth` moves from solved

import { invertMoves } from './cube.js';
import { solve as bfsSolve } from './solver/bfs.js';
import { N_STATES, decode } from './solver/coords.js';

export function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** -> [{ index, state, optimal }] (states are in the fixed-corner frame, like the benchmark's). */
export function samplePositions({ count, mode, depth = 9, seed = 1 }, dist) {
  const rng = mulberry32(seed);
  const pools = new Map();
  const pool = d => {
    if (!pools.has(d)) {
      const a = [];
      for (let i = 0; i < dist.length; i++) if (dist[i] === d) a.push(i);
      pools.set(d, a);
    }
    return pools.get(d);
  };
  const out = [];
  for (let i = 0; i < count; i++) {
    let index;
    if (mode === 'random') {
      do { index = Math.floor(rng() * N_STATES); } while (dist[index] === 0);
    } else {
      const p = pool(mode === 'depth' ? depth : 1 + (i % 11));
      index = p[Math.floor(rng() * p.length)];
    }
    out.push({ index, state: decode(index), optimal: dist[index] });
  }
  return out;
}

/** Moves that produce `state` from a solved cube (a shortest scramble), to put it on the cube. */
export function scrambleFor(state, dist) {
  return invertMoves(bfsSolve(dist, state));
}

const mean = xs => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null);

export function summarize(rows, solverIds) {
  return Object.fromEntries(solverIds.map(id => {
    const rs = rows.map(r => ({ ...r.results[id], optimal: r.optimal }));
    const solved = rs.filter(r => r.solved);
    return [id, {
      n: rs.length,
      solved: solved.length,
      solveRate: rs.length ? solved.length / rs.length : null,
      optimalRate: solved.length ? solved.filter(r => r.length === r.optimal).length / solved.length : null,
      meanLength: mean(solved.map(r => r.length)),
      meanExcess: mean(solved.map(r => r.length - r.optimal)),
      meanMs: mean(rs.map(r => r.ms)),
      maxMs: rs.length ? Math.max(...rs.map(r => r.ms)) : null,
      meanExpansions: mean(rs.filter(r => r.expansions != null).map(r => r.expansions)),
    }];
  }));
}

const tick = () => new Promise(resolve => setTimeout(resolve));   // let the page repaint and handle Stop

/**
 * Run `solverIds` on every position. Resolves with { rows, summary, complete }.
 * rows[i] = { index, state, optimal, results: { [id]: { solved, length, ms, expansions, reason, end } } }.
 * onProgress(done, total, rows) after each position; signal cancels (finished positions are kept).
 */
export async function runBatch({ positions, solverIds, budget }, engine, { onProgress, signal } = {}) {
  const rows = [];
  for (const p of positions) {
    if (signal?.aborted) break;
    await tick();
    const results = {};
    try {
      for (const id of solverIds) {
        const r = await engine.analyze(id, p.state, { fresh: true, signal, budget: id === 'dqn-search' ? budget : undefined });
        results[id] = {
          solved: r.solved, length: r.solved ? r.moves.length : null, ms: r.ms,
          expansions: r.expansions ?? null, reason: r.reason ?? null, end: r.endDistance,
        };
      }
    } catch (e) {
      if (e.name === 'AbortError') break;     // a position that was only partly done is dropped
      throw e;
    }
    rows.push({ ...p, results });
    onProgress?.(rows.length, positions.length, rows);
  }
  return { rows, summary: summarize(rows, solverIds), complete: rows.length === positions.length };
}

export function toCSV(rows, solverIds) {
  const head = ['position', 'optimal', ...solverIds.flatMap(id => [`${id}_solved`, `${id}_length`, `${id}_ms`, `${id}_expansions`])];
  const lines = rows.map((r, i) => [i + 1, r.optimal, ...solverIds.flatMap(id => {
    const x = r.results[id];
    return [x.solved ? 1 : 0, x.length ?? '', x.ms.toFixed(3), x.expansions ?? ''];
  })].join(','));
  return [head.join(','), ...lines].join('\n') + '\n';
}
