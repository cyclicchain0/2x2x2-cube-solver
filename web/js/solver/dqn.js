// Runs a trained DQN (exported by src/cube2/agents/export_web.py) in the browser.
//
// The network is a plain ReLU MLP: 144 one-hot stickers -> hidden layers -> 9 Q-values,
// one per move in FIXED_CORNER_MOVES. Acting greedily means taking the largest Q-value.
// It was trained with the DBL corner fixed, so a state is first relabelled into that
// frame (normalize); the chosen move then applies to the real cube unchanged.

import { applyMove, isSolved } from '../cube.js';
import { normalize } from './coords.js';

export const DQN_MOVES = ['U', "U'", 'U2', 'R', "R'", 'R2', 'F', "F'", 'F2'];

export async function loadDQN(baseUrl) {
  const [meta, buf] = await Promise.all([
    fetch(`${baseUrl}.json`).then(r => { if (!r.ok) throw new Error(`${baseUrl}.json: ${r.status}`); return r.json(); }),
    fetch(`${baseUrl}.bin`).then(r => { if (!r.ok) throw new Error(`${baseUrl}.bin: ${r.status}`); return r.arrayBuffer(); }),
  ]);
  const { sizes } = meta;
  const layers = [];
  let offset = 0;
  for (let l = 0; l + 1 < sizes.length; l++) {
    const nIn = sizes[l], nOut = sizes[l + 1];
    const W = new Float32Array(buf, offset, nIn * nOut); offset += nIn * nOut * 4;
    const b = new Float32Array(buf, offset, nOut); offset += nOut * 4;
    layers.push({ W, b, nIn, nOut });
  }
  if (offset !== buf.byteLength) throw new Error('Model file size does not match its layer sizes');
  return new DQN(meta, layers);
}

export class DQN {
  constructor(meta, layers) { this.meta = meta; this.layers = layers; }

  /** Q-values (length 9) for a state in any orientation. */
  q(state) {
    const s = normalize(state);
    const [first, ...rest] = this.layers;
    // The input is one-hot, so the first layer is just 24 columns of W added up.
    let x = Float64Array.from(first.b);
    for (let i = 0; i < 24; i++) {
      const col = i * 6 + s[i];
      for (let j = 0; j < first.nOut; j++) x[j] += first.W[j * first.nIn + col];
    }
    for (let l = 0; l < rest.length; l++) {
      const { W, b, nIn, nOut } = rest[l];
      for (let j = 0; j < x.length; j++) if (x[j] < 0) x[j] = 0;       // ReLU on the previous layer
      const y = new Float64Array(nOut);
      for (let j = 0; j < nOut; j++) {
        let sum = b[j];
        const row = j * nIn;
        for (let i = 0; i < nIn; i++) sum += W[row + i] * x[i];
        y[j] = sum;
      }
      x = y;
    }
    return x;
  }

  /** Greedy move name (first of any ties, as in numpy argmax). */
  act(state) {
    const q = this.q(state);
    let best = 0;
    for (let i = 1; i < q.length; i++) if (q[i] > q[best]) best = i;
    return DQN_MOVES[best];
  }

  /**
   * Follow the greedy policy for up to maxMoves moves.
   * Returns { moves, solved, states } where states[i] is the state before moves[i]
   * (and states.at(-1) the final one). Stops early if the policy starts to cycle.
   */
  rollout(state, maxMoves = this.meta.max_moves) {
    const states = [state], moves = [];
    const seen = new Set([normalize(state).join('')]);
    let s = state;
    while (!isSolved(s) && moves.length < maxMoves) {
      const m = this.act(s);
      s = applyMove(s, m);
      moves.push(m); states.push(s);
      const key = normalize(s).join('');
      if (seen.has(key)) break;            // deterministic policy: a repeat means it loops forever
      seen.add(key);
    }
    return { moves, states, solved: isSolved(s) };
  }

  /** Max abs difference from the reference Q-values the exporter stored. */
  selfCheck() {
    const { states, q } = this.meta.check;
    let worst = 0;
    states.forEach((st, i) => {
      const got = this.q(Uint8Array.from(st));
      q[i].forEach((v, k) => { worst = Math.max(worst, Math.abs(got[k] - v)); });
    });
    return worst;
  }
}
