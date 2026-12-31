// Batch test dialog: pick positions and solvers, run them, compare the results.
// Results appear only for the run you started, and any position can be loaded onto the cube.

import { SOLVERS } from './solvers.js';
import { runBatch, samplePositions, scrambleFor, summarize, toCSV } from './batch.js';
import { fmtMs } from './solverPanel.js';

const $ = sel => document.querySelector(sel);
const pct = x => (x == null ? '—' : `${(100 * x).toFixed(x === 1 || x === 0 ? 0 : 1)}%`);
const num = (x, d = 1) => (x == null ? '—' : x.toFixed(d));
const fmt = n => n.toLocaleString('en-US');

/** cube: the cube API from main.js plus loadMoves(moves). */
export function attachBatchPanel(cube, engine) {
  const els = {
    dialog: $('#batch-dialog'),
    open: $('#batch-open'),
    close: $('#batch-close'),
    count: $('#batch-count'),
    mode: $('#batch-mode'),
    depth: $('#batch-depth'),
    seed: $('#batch-seed'),
    budget: $('#batch-budget'),
    solvers: $('#batch-solvers'),
    run: $('#batch-run'),
    stop: $('#batch-stop'),
    progress: $('#batch-progress'),
    message: $('#batch-message'),
    summary: $('#batch-summary'),
    rows: $('#batch-rows'),
    csv: $('#batch-csv'),
  };

  // one checkbox per solver
  for (const s of SOLVERS) {
    const label = document.createElement('label');
    label.className = 'check';
    label.innerHTML = `<input type="checkbox" value="${s.id}" checked> ${s.name}`;
    els.solvers.appendChild(label);
  }
  const chosen = () => [...els.solvers.querySelectorAll('input:checked')].map(i => i.value);

  let controller = null;
  let last = null;           // the finished (or stopped) run: { rows, solverIds, complete }
  let shown = null;          // what the tables currently show, also while a run is in progress

  els.open.addEventListener('click', () => { refreshControls(); els.dialog.showModal(); });
  els.close.addEventListener('click', () => els.dialog.close());
  els.mode.addEventListener('change', () => { els.depth.parentElement.hidden = els.mode.value !== 'depth'; });
  els.stop.addEventListener('click', () => controller?.abort());
  els.run.addEventListener('click', start);
  els.csv.addEventListener('click', () => {
    if (shown) navigator.clipboard?.writeText(toCSV(shown.rows, shown.solverIds));
    els.csv.textContent = 'Copied';
    setTimeout(() => { els.csv.textContent = 'Copy as CSV'; }, 1500);
  });
  engine.onChange(refreshControls);

  function refreshControls() {
    const loading = SOLVERS.some(s => engine.status(s.id) === 'loading');
    const running = !!controller;
    els.run.disabled = running || loading || chosen().length === 0;
    els.run.hidden = running;
    els.stop.hidden = !running;
    els.message.textContent = loading ? 'Solvers are still loading…' : els.message.dataset.sticky || '';
  }
  els.solvers.addEventListener('change', refreshControls);

  async function start() {
    const solverIds = chosen().filter(id => engine.status(id) === 'ready');
    if (!solverIds.length) return;
    const count = Math.max(1, Math.min(1000, Number(els.count.value) || 20));
    const config = {
      count,
      mode: els.mode.value,
      depth: Math.max(1, Math.min(11, Number(els.depth.value) || 9)),
      seed: Number(els.seed.value) || 1,
    };
    const budget = Math.max(1, Number(els.budget.value) || 50000);
    const positions = samplePositions(config, engine.dist);

    controller = new AbortController();
    els.message.dataset.sticky = '';
    els.progress.hidden = false;
    els.progress.max = count;
    els.progress.value = 0;
    els.summary.innerHTML = '';
    els.rows.innerHTML = '';
    last = null;
    shown = null;
    refreshControls();

    try {
      const out = await runBatch({ positions, solverIds, budget }, engine, {
        signal: controller.signal,
        onProgress: (done, total, rows) => {
          els.progress.value = done;
          els.message.textContent = `${done} of ${total} positions…`;
          if (done % 5 === 0) render(rows, solverIds, budget);
        },
      });
      last = { rows: out.rows, solverIds, complete: out.complete };
      render(out.rows, solverIds, budget);
      els.message.dataset.sticky = out.complete
        ? `Done: ${out.rows.length} positions.`
        : `Stopped after ${out.rows.length} of ${count} positions.`;
    } catch (e) {
      console.error(e);
      els.message.dataset.sticky = `The batch failed: ${e.message}`;
    } finally {
      controller = null;
      els.progress.hidden = true;
      refreshControls();
    }
  }

  function render(rows, solverIds, budget) {
    const names = Object.fromEntries(SOLVERS.map(s => [s.id, s.name]));
    const sum = summarize(rows, solverIds);
    shown = { rows, solverIds };
    const hasSearch = solverIds.includes('dqn-search');
    els.summary.innerHTML =
      `<table class="batch-table"><thead><tr><th>Solver</th><th>Solved</th><th>Optimal</th><th>Avg moves</th>` +
      `<th>Avg extra</th><th>Avg time</th><th>Worst time</th>${hasSearch ? '<th>Avg explored</th>' : ''}</tr></thead><tbody>` +
      solverIds.map(id => {
        const m = sum[id];
        return `<tr><th>${names[id]}</th>` +
          `<td class="${m.solveRate === 1 ? 'ok' : m.solveRate < 0.5 ? 'bad' : ''}">${m.solved}/${m.n} (${pct(m.solveRate)})</td>` +
          `<td>${pct(m.optimalRate)}</td><td>${num(m.meanLength)}</td><td>${m.meanExcess == null ? '—' : '+' + num(m.meanExcess)}</td>` +
          `<td>${fmtMs(m.meanMs ?? 0)}</td><td>${fmtMs(m.maxMs ?? 0)}</td>` +
          (hasSearch ? `<td>${m.meanExpansions == null ? '—' : fmt(Math.round(m.meanExpansions))}</td>` : '') + `</tr>`;
      }).join('') + '</tbody></table>' +
      `<p class="muted small">"Optimal" is the share of solved positions where the solver used the fewest possible moves. ` +
      `"Avg extra" is moves above optimal. Times are for the solver only. ` +
      (hasSearch ? `The search gives up after ${fmt(budget)} explored positions.` : '') + `</p>`;

    els.rows.innerHTML =
      `<table class="batch-table rows"><thead><tr><th>#</th><th>Optimal</th>` +
      solverIds.map(id => `<th>${names[id]}</th>`).join('') + `<th></th></tr></thead><tbody>` +
      rows.map((r, i) => `<tr><td>${i + 1}</td><td>${r.optimal}</td>` +
        solverIds.map(id => {
          const x = r.results[id];
          return x.solved
            ? `<td class="ok">${x.length}${x.length === r.optimal ? '' : ` <small>+${x.length - r.optimal}</small>`}</td>`
            : `<td class="bad">✗ <small>${x.reason === 'budget' ? 'gave up' : `ends ${x.end} away`}</small></td>`;
        }).join('') +
        `<td><button class="link" data-load="${i}">Load on cube</button></td></tr>`).join('') +
      '</tbody></table>';
    els.csv.hidden = false;
  }

  els.rows.addEventListener('click', e => {
    const b = e.target.closest('[data-load]');
    if (!b || !shown) return;
    const row = shown.rows[Number(b.dataset.load)];
    els.dialog.close();
    cube.loadMoves(scrambleFor(row.state, engine.dist));
  });

  return { open: () => els.open.click() };
}

