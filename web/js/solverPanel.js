// Solver panel: builds the BFS table in a worker, then shows the optimal
// solution for whatever state the cube is in and plays it step by step.

import { applyMove, isSolved } from './cube.js';
import { solve, distance } from './solver/bfs.js';

const $ = sel => document.querySelector(sel);
const fmt = n => n.toLocaleString('en-US');
const same = (a, b) => a.every((v, i) => v === b[i]);

/**
 * cube: { getState(), isBusy(), enqueue(name), idle(), onChange(fn) } from main.js.
 */
export function attachSolverPanel(cube) {
  let dist = null;
  let layers = [];
  let plan = null;      // { moves, states } with states[i] = state before moves[i]
  let playing = false;

  const els = {
    status: $('#solver-status'),
    distance: $('#solver-distance'),
    plan: $('#solver-plan'),
    step: $('#solver-step'),
    play: $('#solver-play'),
    stop: $('#solver-stop'),
    chart: $('#bfs-chart'),
  };

  // ------------------------------------------------------------ BFS build
  const worker = new Worker(new URL('./solver/bfs.worker.js', import.meta.url), { type: 'module' });
  els.status.textContent = 'Searching…';
  worker.onmessage = ({ data }) => {
    if (data.type === 'layer') {
      layers[data.depth] = data.count;
      const total = layers.reduce((a, b) => a + b, 0);
      els.status.textContent = `Searching… depth ${data.depth}, ${fmt(total)} states`;
      drawChart();
    } else if (data.type === 'done') {
      dist = data.dist;
      layers = data.layers;
      els.status.textContent =
        `Explored all ${fmt(dist.length)} states in ${(data.ms / 1000).toFixed(2)} s · ` +
        `max depth ${layers.length - 1}`;
      worker.terminate();
      refresh();
    }
  };
  worker.onerror = e => { els.status.textContent = `Search failed: ${e.message}`; };

  // ------------------------------------------------------------ plan

  /** Where the current state sits in the plan, or -1. Handles steps forward and undo. */
  function planIndex(state) {
    return plan ? plan.states.findIndex(s => same(s, state)) : -1;
  }

  function ensurePlan(state) {
    if (planIndex(state) >= 0) return;
    const moves = solve(dist, state);
    const states = [state];
    for (const m of moves) states.push(applyMove(states[states.length - 1], m));
    plan = { moves, states };
  }

  async function step() {
    if (!dist) return;
    await cube.idle();
    const state = cube.getState();
    if (isSolved(state)) return;
    ensurePlan(state);
    cube.enqueue(plan.moves[planIndex(state)]);
    await cube.idle();
  }

  async function play() {
    if (!dist || playing) return;
    playing = true;
    refresh();
    while (playing && !isSolved(cube.getState())) await step();
    playing = false;
    refresh();
  }

  function stop() { playing = false; refresh(); }

  // ------------------------------------------------------------ render

  function drawChart(currentDepth = -1) {
    const max = Math.max(...layers.filter(Boolean), 1);
    els.chart.innerHTML = '';
    layers.forEach((count, depth) => {
      if (count === undefined) return;
      const row = document.createElement('div');
      row.className = 'bfs-row' + (depth === currentDepth ? ' current' : '');
      row.innerHTML =
        `<span class="d">${depth}</span>` +
        `<span class="bar"><span style="width:${Math.max(0.6, (count / max) * 100)}%"></span></span>` +
        `<span class="n">${fmt(count)}</span>`;
      row.title = `${fmt(count)} states need exactly ${depth} move${depth === 1 ? '' : 's'}`;
      els.chart.appendChild(row);
    });
  }

  function refresh() {
    const ready = !!dist;
    const state = cube.getState();
    const busy = cube.isBusy();
    const solved = isSolved(state);

    els.step.disabled = !ready || solved || playing;
    els.play.disabled = !ready || solved || playing;
    els.stop.hidden = !playing;
    els.play.hidden = playing;
    if (!ready) { els.distance.textContent = '—'; return; }

    const d = distance(dist, state);
    els.distance.textContent = solved ? 'Solved' : `${d} move${d === 1 ? '' : 's'} from solved`;
    drawChart(d);

    // Only re-plan when the cube is at rest, so mid-queue states don't churn the plan.
    if (!busy && !solved) ensurePlan(state);
    const at = planIndex(state);
    if (!plan || at < 0 || (solved && at !== plan.moves.length)) {
      els.plan.innerHTML = solved ? '' : '<span class="muted">…</span>';
      return;
    }
    els.plan.innerHTML = plan.moves.map((m, i) => {
      const cls = i < at ? 'done' : i === at ? 'next' : '';
      return `<span class="pm ${cls}" title="${plan.moves.length - i} → ${plan.moves.length - i - 1} moves from solved">${m}</span>`;
    }).join('');
  }

  els.step.addEventListener('click', step);
  els.play.addEventListener('click', play);
  els.stop.addEventListener('click', stop);
  cube.onChange(refresh);
  refresh();

  return { step, play, stop };
}
