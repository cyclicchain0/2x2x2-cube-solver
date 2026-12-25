// Solver panel.
//
// Nothing is solved until you ask: scrambling (or any move of yours) clears all results.
//   1. pick a solver in the list
//   2. Step / Solve runs it on the current position, shows its result, and plays its moves
//      "Run all" runs every solver on the position for comparison, without moving the cube
//
// Each row of the list shows that solver's result for the position it was run on, and the
// detail card shows the selected solver's moves with progress. All solving goes through the
// engine (solvers.js); this file draws results and plays the selected solver's moves.

import { isSolved } from './cube.js';
import { SOLVERS, createEngine } from './solvers.js';

const $ = sel => document.querySelector(sel);
const fmt = n => n.toLocaleString('en-US');
const same = (a, b) => a.every((v, i) => v === b[i]);
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
const fmtMs = ms => (ms < 0.1 ? '<0.1 ms' : ms < 10 ? `${ms.toFixed(1)} ms` : `${Math.round(ms)} ms`);

/** cube: { getState(), getEpoch(), enqueue(name), idle(), onChange(fn) } from main.js. */
export function attachSolverPanel(cube) {
  const engine = createEngine();
  let selected = SOLVERS[0].id;
  let playing = false;
  let layers = [];
  let bfsInfo = 'BFS searching…';

  // Results the user has asked for: id -> { result, index, epoch }.
  //   result  what the solver returned, for the position it was run on
  //   index   how far along its moves the cube is (progress display)
  //   onPath  whether the cube is currently on this run's path (false once another
  //           solver has moved the cube elsewhere; the result still describes the run)
  //   epoch   cube.getEpoch() when it was run; any change by the user makes it stale
  const runs = new Map();

  const els = {
    hint: $('#solver-position'),
    list: $('#solver-list'),
    all: $('#solver-all'),
    name: $('#detail-name'),
    badge: $('#detail-badge'),
    about: $('#detail-about'),
    summary: $('#detail-summary'),
    plan: $('#solver-plan'),
    step: $('#solver-step'),
    play: $('#solver-play'),
    stop: $('#solver-stop'),
    chart: $('#bfs-chart'),
    status: $('#solver-status'),
  };

  // ------------------------------------------------------------ setup

  const rows = {};
  for (const s of SOLVERS) {
    const row = document.createElement('label');
    row.className = 'solver-row';
    row.innerHTML =
      `<input type="radio" name="solver" value="${s.id}">` +
      `<span class="who"><span class="name">${s.name}</span><span class="kind">${s.kind}</span></span>` +
      `<span class="out"></span>`;
    row.querySelector('input').addEventListener('change', () => select(s.id));
    els.list.appendChild(row);
    rows[s.id] = { row, input: row.querySelector('input'), out: row.querySelector('.out') };
  }

  // BFS distance table (every result is scored against it), built off the main thread.
  const worker = new Worker(new URL('./solver/bfs.worker.js', import.meta.url), { type: 'module' });
  worker.onmessage = ({ data }) => {
    if (data.type === 'layer') {
      layers[data.depth] = data.count;
      drawChart();
    } else if (data.type === 'done') {
      layers = data.layers;
      engine.setDistances(data.dist);
      bfsInfo = `BFS explored all ${fmt(data.dist.length)} states in ${(data.ms / 1000).toFixed(2)} s ` +
        `(max depth ${layers.length - 1}).`;
      worker.terminate();
      refresh();
    }
  };
  worker.onerror = e => { bfsInfo = `BFS search failed: ${e.message}`; refresh(); };
  engine.loadModels().then(refresh);

  // ------------------------------------------------------------ runs

  const ready = id => engine.status(id) === 'ready';

  /** The user's current run of solver `id`, or null if there is none or it has gone stale. */
  function runOf(id, state) {
    const r = runs.get(id);
    if (!r) return null;
    if (r.epoch !== cube.getEpoch()) { runs.delete(id); return null; }
    // Follow the cube along the plan (searching forward first: a failed attempt can revisit states).
    const { states } = r.result;
    let i = -1;
    for (let k = r.index; k < states.length && i < 0; k++) if (same(states[k], state)) i = k;
    for (let k = 0; k < r.index && i < 0; k++) if (same(states[k], state)) i = k;
    r.onPath = i >= 0;
    if (r.onPath) r.index = i;
    return r;
  }

  /** Run solver `id` on the current position (this is the only place a solver is invoked). */
  function runSolver(id, state) {
    const run = { result: engine.analyze(id, state), index: 0, onPath: true, epoch: cube.getEpoch() };
    runs.set(id, run);
    return run;
  }

  const finished = r => r.index >= r.result.moves.length;

  async function step() {
    if (!ready(selected)) return false;
    await cube.idle();
    const epoch = cube.getEpoch();
    const state = cube.getState();
    if (isSolved(state)) return false;
    let run = runOf(selected, state);
    // first press, or the cube is off this run's path, or retry after a failed attempt
    if (!run || !run.onPath || (finished(run) && !run.result.solved)) run = runSolver(selected, state);
    if (finished(run)) return false;
    refresh();
    if (cube.getEpoch() !== epoch) return false;           // the user changed something meanwhile
    cube.enqueue(run.result.moves[run.index]);
    await cube.idle();
    return true;
  }

  async function play() {
    if (playing || !ready(selected)) return;
    const id = selected, epoch = cube.getEpoch();
    playing = true;
    refresh();
    // Stops when solved, on Stop, when another solver is picked, or when the user touches the cube.
    while (playing && selected === id && cube.getEpoch() === epoch && !isSolved(cube.getState())) {
      if (!(await step())) break;
      const r = runs.get(id);
      if (r && !r.result.solved && finished(r)) break;      // attempt played out; don't start another
    }
    playing = false;
    refresh();
  }

  function stop() { playing = false; refresh(); }

  function select(id) {
    selected = id;
    playing = false;         // picking another solver cancels a Solve in progress
    refresh();
  }

  function runAll() {
    const state = cube.getState();
    if (isSolved(state)) return;
    for (const s of SOLVERS) if (ready(s.id) && !runOf(s.id, state)) runSolver(s.id, state);
    refresh();
  }

  // ------------------------------------------------------------ text

  function lengthText(r) {
    if (r.moves.length === r.startDistance) return `${plural(r.moves.length, 'move')}, optimal`;
    return `${plural(r.moves.length, 'move')}, ${r.moves.length - r.startDistance} more than optimal`;
  }

  function failText(r) {
    const why = r.reason === 'loop'
      ? `After ${plural(r.moves.length, 'move')} it returned to a position it had already been in, so it would repeat forever.`
      : `It gave up after ${r.limit} moves.`;
    const best = r.best < r.startDistance
      ? `The closest it got was ${plural(r.best, 'move')} from solved (it started ${r.startDistance} away).`
      : `It never got closer than where it started (${plural(r.startDistance, 'move')} from solved).`;
    return `${why} ${best}`;
  }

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

  function renderRows(state) {
    for (const s of SOLVERS) {
      const { row, input, out } = rows[s.id];
      row.classList.toggle('selected', s.id === selected);
      input.checked = s.id === selected;
      const status = engine.status(s.id);
      const run = status === 'ready' ? runOf(s.id, state) : null;
      if (status !== 'ready') {
        out.className = 'out muted';
        out.textContent = status === 'failed' ? 'unavailable' : 'loading…';
      } else if (!run) {
        out.className = 'out muted';
        out.textContent = 'not run';
      } else {
        const r = run.result;
        out.className = 'out ' + (r.solved ? 'ok' : 'bad');
        out.innerHTML = r.solved
          ? `✓ ${plural(r.moves.length, 'move')}<small>${r.moves.length === r.startDistance ? 'optimal' : `+${r.moves.length - r.startDistance}`} · ${fmtMs(r.ms)}</small>`
          : `✗ stuck<small>ends ${r.endDistance} from solved · ${fmtMs(r.ms)}</small>`;
      }
    }
  }

  function renderDetail(state, solved) {
    const meta = SOLVERS.find(s => s.id === selected);
    const status = engine.status(selected);
    const run = status === 'ready' ? runOf(selected, state) : null;
    els.name.textContent = meta.name;
    els.about.textContent = meta.about;
    els.plan.innerHTML = '';
    els.summary.className = 'detail-summary';
    els.stop.hidden = !playing;
    els.play.hidden = playing;

    const badge = (text, cls) => { els.badge.textContent = text; els.badge.className = `badge ${cls}`; };
    const buttons = (canRun, label) => {
      els.step.disabled = !canRun || playing;
      els.play.disabled = !canRun;
      els.play.textContent = label;
    };
    const solveLabel = `Solve with ${meta.name}`;

    if (status !== 'ready') {
      badge(status === 'failed' ? 'Unavailable' : 'Loading', 'muted');
      els.summary.textContent = status === 'failed' ? `The ${meta.name} model could not be loaded.` : `${meta.name} is still loading…`;
      buttons(false, solveLabel);
      return;
    }
    if (!run) {
      badge('Not run', 'muted');
      els.summary.textContent = solved
        ? 'The cube is solved. Scramble it, or make some moves, to try a solver.'
        : `Press Solve to run ${meta.name} on this position, or Step to play it one move at a time.`;
      buttons(!solved, solveLabel);
      return;
    }

    const r = run.result;
    const done = finished(run);
    if (!run.onPath) {
      // Another solver (or a different run) has moved the cube since this one was run.
      badge(r.solved ? 'Solves it' : 'Gets stuck', r.solved ? 'ok' : 'bad');
      els.summary.textContent = `Result from the position it was run on: ` +
        (r.solved ? `${lengthText(r)}, found in ${fmtMs(r.ms)}.` : failText(r)) +
        (solved ? '' : ` The cube has since moved on, so Solve runs ${meta.name} again from here.`);
      buttons(!solved, solveLabel);
      return;
    }
    if (r.solved) {
      badge(solved ? 'Solved' : 'Solves it', 'ok');
      els.summary.textContent = `${lengthText(r)}. Found in ${fmtMs(r.ms)}.`;
      buttons(!solved, solveLabel);
    } else {
      badge('Gets stuck', 'bad');
      els.summary.classList.add('warn');
      els.summary.textContent = done
        ? `The attempt is over: the cube is now ${plural(r.endDistance, 'move')} from solved. ` + failText(r)
        : failText(r) + ' Solve plays its attempt so you can see what it does.';
      buttons(true, done ? `Try ${meta.name} again from here` : `Play ${meta.name}'s attempt`);
    }
    els.plan.innerHTML = r.moves.map((m, i) => {
      const cls = [r.solved ? '' : 'attempt', i < run.index ? 'done' : i === run.index ? 'next' : ''].join(' ').trim();
      return `<span class="pm ${cls}" title="move ${i + 1} of ${r.moves.length}">${m}</span>`;
    }).join('') || '<span class="muted">no moves</span>';
  }

  function refresh() {
    const state = cube.getState();
    const solved = isSolved(state);
    const anyRun = SOLVERS.map(s => ready(s.id) && runOf(s.id, state)).find(Boolean);

    // The exact distance is itself an answer, so it only appears once a solver has been run.
    els.hint.innerHTML = anyRun
      ? `Optimal solution: ${plural(anyRun.result.startDistance, 'move')} <small>exact, from the BFS table</small>`
      : solved ? 'Solved' : '<span class="muted">Pick a solver, then press Solve or Step.</span>';
    drawChart(anyRun ? anyRun.result.startDistance : -1);

    renderRows(state);
    renderDetail(state, solved);
    els.all.disabled = solved || playing || !SOLVERS.every(s => ready(s.id) || engine.status(s.id) === 'failed');
    els.status.textContent = [bfsInfo, engine.status('dqn') === 'failed' ? 'The DQN model failed to load.' : '']
      .filter(Boolean).join(' ');
  }

  els.step.addEventListener('click', step);
  els.play.addEventListener('click', play);
  els.stop.addEventListener('click', stop);
  els.all.addEventListener('click', runAll);
  cube.onChange(refresh);
  refresh();

  return {
    step, play, stop, select, runAll,
    get selected() { return selected; },
    /** Results currently on show, by solver id (null = not run). For tests and the dev console. */
    results: () => Object.fromEntries(SOLVERS.map(s => [s.id, runs.get(s.id)?.result ?? null])),
  };
}
