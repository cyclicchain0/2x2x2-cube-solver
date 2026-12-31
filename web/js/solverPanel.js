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
// A search can take a while, so a run is async: it shows progress and Stop cancels it.

import { isSolved } from './cube.js';
import { SOLVERS } from './solvers.js';

const $ = sel => document.querySelector(sel);
const fmt = n => n.toLocaleString('en-US');
const same = (a, b) => a.every((v, i) => v === b[i]);
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
export const fmtMs = ms => (ms < 0.1 ? '<0.1 ms' : ms < 10 ? `${ms.toFixed(1)} ms` : ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`);

/** cube: { getState(), getEpoch(), enqueue(name), idle(), onChange(fn) } from main.js. */
export function attachSolverPanel(cube, engine) {
  let selected = SOLVERS[0].id;
  let playing = false;
  let problem = '';
  let cancelAll = false;       // set by Stop, so "Run all" doesn't go on to the next solver

  // Results the user has asked for: id -> { result, index, onPath, epoch }.
  //   result  what the solver returned, for the position it was run on
  //   index   how far along its moves the cube is (progress display)
  //   onPath  whether the cube is currently on this run's path (false once another
  //           solver has moved the cube elsewhere; the result still describes the run)
  //   epoch   cube.getEpoch() when it was run; any change by the user makes it stale
  const runs = new Map();
  // Solvers running right now: id -> { controller, expansions }
  const pending = new Map();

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
    fallback: $('#solver-fallback'),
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

  // Redraw at most once per frame, so a search reporting progress can't flood the page.
  let frame = 0;
  const scheduleRefresh = () => { if (!frame) frame = requestAnimationFrame(() => { frame = 0; refresh(); }); };
  engine.onChange(scheduleRefresh);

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

  /**
   * Run solver `id` on the current position. This is the only place the panel invokes a solver.
   * Resolves to the run, or null if it was cancelled or the user changed the cube meanwhile.
   */
  async function runSolver(id) {
    if (pending.has(id)) return null;
    const state = cube.getState();
    const epoch = cube.getEpoch();
    const job = { controller: new AbortController(), expansions: 0 };
    pending.set(id, job);
    problem = '';
    refresh();
    try {
      const result = await engine.analyze(id, state, {
        signal: job.controller.signal,
        onProgress: n => { job.expansions = n; scheduleRefresh(); },
      });
      if (cube.getEpoch() !== epoch) return null;
      const run = { result, index: 0, onPath: true, epoch };
      runs.set(id, run);
      return run;
    } catch (e) {
      if (e.name !== 'AbortError') { console.error(e); problem = `${id} failed: ${e.message}`; }
      return null;
    } finally {
      pending.delete(id);
      refresh();
    }
  }

  const finished = r => r.index >= r.result.moves.length;

  /** A finished, failed attempt can't be improved by repeating it: hand over to the fallback solver. */
  function handOffIfStuck() {
    const run = runOf(selected, cube.getState());
    const fb = fallbackOf(selected);
    if (fb && run && !run.result.solved && run.onPath && finished(run) && run.epoch === cube.getEpoch()) selected = fb.id;
  }

  async function step() {
    handOffIfStuck();
    if (!ready(selected) || pending.size) return false;
    await cube.idle();
    const epoch = cube.getEpoch();
    const state = cube.getState();
    if (isSolved(state)) return false;
    let run = runOf(selected, state);
    // first press, or the cube is off this run's path, or retry after a failed attempt
    if (!run || !run.onPath || (finished(run) && !run.result.solved)) run = await runSolver(selected);
    if (!run || cube.getEpoch() !== epoch) return false;   // cancelled, or the user changed something meanwhile
    if (finished(run)) return false;
    refresh();
    cube.enqueue(run.result.moves[run.index]);
    await cube.idle();
    return true;
  }

  async function play() {
    if (playing || pending.size) return;
    handOffIfStuck();
    if (!ready(selected)) return;
    let id = selected;
    const epoch = cube.getEpoch();
    playing = true;
    refresh();
    // Stops when solved, on Stop, when another solver is picked, or when the user touches the cube.
    // If the solver gets stuck, its attempt is played and the fallback solver carries on from there.
    while (playing && selected === id && cube.getEpoch() === epoch && !isSolved(cube.getState())) {
      if (!(await step())) break;
      const r = runOf(id, cube.getState());                 // also moves the run's index along
      if (r && !r.result.solved && finished(r)) {
        const fb = fallbackOf(id);
        if (!fb) break;                                     // nothing better to hand over to
        id = selected = fb.id;
        refresh();
      }
    }
    playing = false;
    refresh();
  }

  function stop() {
    playing = false;
    cancelAll = true;
    for (const job of pending.values()) job.controller.abort();   // cancels a running search
    refresh();
  }

  /** The solver to hand over to when `id` fails (e.g. DQN -> DQN + search), if it is usable. */
  function fallbackOf(id) {
    const fb = SOLVERS.find(s => s.id === SOLVERS.find(x => x.id === id)?.fallback);
    return fb && ready(fb.id) ? fb : null;
  }

  /** Carry on from the current position with the failed solver's fallback. */
  async function continueWithFallback() {
    const fb = fallbackOf(selected);
    if (!fb || pending.size) return;
    select(fb.id);
    await play();
  }

  function select(id) {
    selected = id;
    playing = false;         // picking another solver cancels a Solve in progress
    refresh();
  }

  async function runAll() {
    if (isSolved(cube.getState()) || pending.size) return;
    const epoch = cube.getEpoch();
    cancelAll = false;
    for (const s of SOLVERS) {
      if (cancelAll || cube.getEpoch() !== epoch) break;
      if (ready(s.id) && !runOf(s.id, cube.getState())) await runSolver(s.id);
    }
  }

  // ------------------------------------------------------------ text

  function lengthText(r) {
    if (r.moves.length === r.startDistance) return `${plural(r.moves.length, 'move')}, optimal`;
    return `${plural(r.moves.length, 'move')}, ${r.moves.length - r.startDistance} more than optimal`;
  }

  function failText(r) {
    if (r.reason === 'budget') return `It stopped after exploring ${fmt(r.limit)} positions without finding a solution.`;
    const why = r.reason === 'loop'
      ? `After ${plural(r.moves.length, 'move')} it returned to a position it had already been in, so it would repeat forever.`
      : `It gave up after ${r.limit} moves.`;
    const best = r.best < r.startDistance
      ? `The closest it got was ${plural(r.best, 'move')} from solved (it started ${r.startDistance} away).`
      : `It never got closer than where it started (${plural(r.startDistance, 'move')} from solved).`;
    return `${why} ${best}`;
  }

  const explored = r => (r.expansions != null ? ` after exploring ${fmt(r.expansions)} positions` : '');

  // ------------------------------------------------------------ render

  function drawChart(currentDepth = -1) {
    const layers = engine.info.layers;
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
      const job = pending.get(s.id);
      if (job) {
        out.className = 'out';
        out.innerHTML = `running…${job.expansions ? `<small>${fmt(job.expansions)} explored</small>` : ''}`;
      } else if (status !== 'ready') {
        out.className = 'out muted';
        out.textContent = status === 'failed' ? 'unavailable' : 'loading…';
      } else if (!run) {
        out.className = 'out muted';
        out.textContent = 'not run';
      } else {
        const r = run.result;
        const extra = [r.moves.length === r.startDistance ? 'optimal' : `+${r.moves.length - r.startDistance}`,
          r.expansions != null ? `${fmt(r.expansions)} explored` : null, fmtMs(r.ms)].filter(Boolean).join(' · ');
        out.className = 'out ' + (r.solved ? 'ok' : 'bad');
        out.innerHTML = r.solved
          ? `✓ ${plural(r.moves.length, 'move')}<small>${extra}</small>`
          : `✗ ${r.reason === 'budget' ? 'gave up' : 'stuck'}<small>ends ${r.endDistance} from solved · ${fmtMs(r.ms)}</small>`;
      }
    }
  }

  function renderDetail(state, solved) {
    const meta = SOLVERS.find(s => s.id === selected);
    const status = engine.status(selected);
    const run = status === 'ready' ? runOf(selected, state) : null;
    const job = pending.get(selected);
    els.name.textContent = meta.name;
    els.about.textContent = meta.about;
    els.plan.innerHTML = '';
    els.summary.className = 'detail-summary';
    els.stop.hidden = !(playing || pending.size);
    els.play.hidden = !els.stop.hidden;
    els.fallback.hidden = true;

    const badge = (text, cls) => { els.badge.textContent = text; els.badge.className = `badge ${cls}`; };
    const buttons = (canRun, label) => {
      els.step.disabled = !canRun || playing || pending.size > 0;
      els.play.disabled = !canRun || pending.size > 0;
      els.play.textContent = label;
    };
    const solveLabel = `Solve with ${meta.name}`;

    if (job) {
      badge('Running', 'muted');
      els.summary.textContent = job.expansions
        ? `Explored ${fmt(job.expansions)} positions so far. It never repeats a position, so it will get there; Stop cancels.`
        : `Running ${meta.name}…`;
      buttons(false, solveLabel);
      return;
    }
    if (status !== 'ready') {
      badge(status === 'failed' ? 'Unavailable' : 'Loading', 'muted');
      els.summary.textContent = status === 'failed' ? `${meta.name} could not be loaded.` : `${meta.name} is still loading…`;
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
      els.summary.textContent = 'Result from the position it was run on: ' +
        (r.solved ? `${lengthText(r)}, found in ${fmtMs(r.ms)}${explored(r)}.` : failText(r)) +
        (solved ? '' : ` The cube has since moved on, so Solve runs ${meta.name} again from here.`);
      buttons(!solved, solveLabel);
      return;
    }
    if (r.solved) {
      badge(solved ? 'Solved' : 'Solves it', 'ok');
      els.summary.textContent = `${lengthText(r)}. Found in ${fmtMs(r.ms)}${explored(r)}.`;
      buttons(!solved, solveLabel);
    } else {
      badge('Gets stuck', 'bad');
      els.summary.classList.add('warn');
      const fb = fallbackOf(selected);
      els.summary.textContent = done
        ? `The attempt is over: the cube is now ${plural(r.endDistance, 'move')} from solved. ` + failText(r) +
          (fb ? ` Trying ${meta.name} again would just repeat it, so carry on with ${fb.name}.` : '')
        : failText(r) + ' Solve plays its attempt so you can see what it does.';
      if (done && fb) {
        buttons(true, `Finish with ${fb.name}`);           // a deterministic network would only repeat itself
      } else {
        buttons(true, done ? `Try ${meta.name} again from here` : `Play ${meta.name}'s attempt`);
      }
      if (fb && !solved && !pending.size && !playing) {
        els.fallback.hidden = false;
        els.fallback.textContent = `Continue with ${fb.name}`;
        els.fallback.classList.toggle('primary', done);
      }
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
    els.all.disabled = solved || playing || pending.size > 0 || !SOLVERS.every(s => engine.status(s.id) !== 'loading');
    const { info } = engine;
    els.status.textContent = [
      info.bfsError ? `BFS search failed: ${info.bfsError}`
        : info.bfsSeconds == null ? 'BFS searching…'
        : `BFS explored all ${fmt(info.layers.reduce((a, b) => a + (b || 0), 0))} states in ${info.bfsSeconds.toFixed(2)} s (max depth ${info.layers.length - 1}).`,
      ...SOLVERS.filter(s => engine.status(s.id) === 'failed').map(s => `${s.name} failed to load.`),
      problem,
    ].filter(Boolean).join(' ');
  }

  els.step.addEventListener('click', step);
  els.play.addEventListener('click', play);
  els.stop.addEventListener('click', stop);
  els.all.addEventListener('click', runAll);
  els.fallback.addEventListener('click', continueWithFallback);
  cube.onChange(refresh);
  refresh();

  return {
    step, play, stop, select, runAll, continueWithFallback,
    get selected() { return selected; },
    /** Results currently on show, by solver id (null = not run). For tests and the dev console. */
    results: () => Object.fromEntries(SOLVERS.map(s => [s.id, runs.get(s.id)?.result ?? null])),
  };
}
