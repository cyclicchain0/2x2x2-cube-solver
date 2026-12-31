// Runs the guided search off the main thread, so a long search never freezes the page
// and can be stopped by terminating the worker.
//
// in:  { type: 'init', modelUrl }
//      { type: 'solve', id, state, budget, weight }
// out: { type: 'ready' } | { type: 'progress', id, expansions } | { type: 'result', id, moves, expansions, reason, ms }
//      { type: 'error', id, message }

import { loadDQN } from './dqn.js';
import { dqnSearch } from './search.js';

let net = null;

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'init') {
      net = await loadDQN(data.modelUrl);
      postMessage({ type: 'ready' });
    } else if (data.type === 'solve') {
      const t0 = performance.now();
      const r = dqnSearch(net, data.state, {
        budget: data.budget ?? Infinity,
        weight: data.weight,
        onProgress: expansions => postMessage({ type: 'progress', id: data.id, expansions }),
      });
      postMessage({ type: 'result', id: data.id, ...r, ms: performance.now() - t0 });
    }
  } catch (e) {
    postMessage({ type: 'error', id: data.id, message: String(e && e.message || e) });
  }
};
