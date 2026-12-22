// Builds the BFS distance table off the main thread.
import { runBFS } from './bfs.js';

const t0 = performance.now();
const { dist, layers } = runBFS((depth, count) => postMessage({ type: 'layer', depth, count }));
postMessage({ type: 'done', dist, layers, ms: performance.now() - t0 }, [dist.buffer]);
