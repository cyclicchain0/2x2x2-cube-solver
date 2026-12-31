import {
  FACES, MOVES, solvedState, applyMove, isSolved, invertMove,
  parseAlgorithm, randomScramble,
} from './cube.js';
import { CubeView, FACE_COLORS } from './view.js';
import { attachInteraction } from './interaction.js';
import { attachSolverPanel } from './solverPanel.js';
import { attachBatchPanel } from './batchPanel.js';
import { createEngine } from './solvers.js';

const $ = sel => document.querySelector(sel);

// ---------------------------------------------------------------- controller
// `state` is the committed model state (what's on screen when idle).
// `history` is the logical move sequence, including moves still queued.

const view = new CubeView($('#viewport'));
let state = solvedState();
let history = [];
let redoStack = [];
let queue = [];          // { name, duration }
let running = false;
let scrambleText = '';
let speed = Number($('#speed').value);
const listeners = [];
// Bumped on every change the user makes (turns, scramble, reset, undo/redo), but not on
// moves the solver plays. The solver panel uses it to drop stale results and to cancel
// a Solve in progress as soon as the user does anything else.
let epoch = 0;

function enqueue(name, { record = true, duration = speed, by = 'user' } = {}) {
  if (by !== 'solver') epoch++;
  if (record) { history.push(name); redoStack = []; }
  queue.push({ name, duration });
  updateUI();
  if (!running) run();
}

async function run() {
  running = true;
  try {
    while (queue.length) {
      const { name, duration } = queue.shift();
      await view.animateMove(MOVES[name], duration);
      state = applyMove(state, name);
      view.setState(state);
      updateUI();
    }
  } finally {
    running = false;          // even if something throws, the cube must not stay "busy" forever
    updateUI();
    for (const resolve of idleWaiters.splice(0)) resolve();
  }
}

/** Wait until every queued move has been animated. */
const idleWaiters = [];
function idle() {
  return running ? new Promise(resolve => idleWaiters.push(resolve)) : Promise.resolve();
}

function undo() {
  if (!history.length) return;
  const last = history.pop();
  redoStack.push(last);
  enqueue(invertMove(last), { record: false });
}

function redo() {
  if (!redoStack.length) return;
  const name = redoStack.pop();
  history.push(name);
  enqueue(name, { record: false });
}

async function reset() {
  epoch++;
  queue = [];
  await idle();
  state = solvedState();
  view.setState(state);
  history = []; redoStack = []; scrambleText = '';
  updateUI();
}

/** Reset, then play `moves` quickly (without recording them) to put a position on the cube. */
async function loadMoves(moves) {
  await reset();
  scrambleText = moves.join(' ');
  for (const m of moves) enqueue(m, { record: false, duration: Math.min(speed, 90) });
  await idle();
  updateUI();
}

function scramble() {
  return loadMoves(randomScramble(Number($('#scramble-len').value)));
}

function applyAlgorithm(text) {
  try {
    const moves = parseAlgorithm(text);
    $('#alg-error').textContent = '';
    for (const m of moves) enqueue(m);
  } catch (err) {
    $('#alg-error').textContent = err.message;
  }
}

// ---------------------------------------------------------------- UI

function buildMoveButtons() {
  const grid = $('#move-grid');
  for (const face of FACES) {
    for (const suffix of ['', "'", '2']) {
      const b = document.createElement('button');
      b.className = 'move';
      b.textContent = face + suffix;
      b.style.setProperty('--face', FACE_COLORS[FACES.indexOf(face)]);
      b.addEventListener('click', () => enqueue(face + suffix));
      grid.appendChild(b);
    }
  }
}

// Net layout: column/row (in 2x2 face units) of each face.
const NET_POS = { U: [1, 0], L: [0, 1], F: [1, 1], R: [2, 1], B: [3, 1], D: [1, 2] };
const netCells = [];
function buildNet() {
  const net = $('#net');
  FACES.forEach((face, f) => {
    const [fc, fr] = NET_POS[face];
    for (let i = 0; i < 4; i++) {
      const cell = document.createElement('div');
      cell.className = 'net-cell';
      cell.style.gridColumn = String(fc * 2 + (i & 1) + 1);
      cell.style.gridRow = String(fr * 2 + (i >> 1) + 1);
      cell.title = `${face}${i}  (sticker ${f * 4 + i})`;
      net.appendChild(cell);
      netCells[f * 4 + i] = cell;
    }
  });
}

function updateUI() {
  netCells.forEach((cell, i) => { cell.style.background = FACE_COLORS[state[i]]; });
  const solved = isSolved(state) && !running;
  const status = $('#status');
  status.textContent = running ? 'Turning…' : solved ? 'Solved' : 'Scrambled';
  status.dataset.state = running ? 'busy' : solved ? 'solved' : 'scrambled';
  $('#move-count').textContent = history.length;
  $('#history').textContent = history.length ? history.join(' ') : '—';
  $('#scramble-text').textContent = scrambleText || '—';
  $('#undo').disabled = !history.length;
  $('#redo').disabled = !redoStack.length;
  // A bug in a panel must never wedge the cube, so listeners can't throw into the move loop.
  for (const fn of listeners) {
    try { fn(); } catch (e) { console.error(e); }
  }
}

buildMoveButtons();
buildNet();
view.setState(state);
updateUI();

attachInteraction(view, name => enqueue(name));

const engine = createEngine();
engine.start();

const cubeApi = {
  getState: () => state,
  isBusy: () => running,
  enqueue: name => enqueue(name, { by: 'solver' }),
  getEpoch: () => epoch,
  idle,
  onChange: fn => listeners.push(fn),
};

const solver = attachSolverPanel(cubeApi, engine);
const batch = attachBatchPanel({ ...cubeApi, loadMoves }, engine);

$('#scramble').addEventListener('click', scramble);
$('#reset').addEventListener('click', reset);
$('#undo').addEventListener('click', undo);
$('#redo').addEventListener('click', redo);
$('#speed').addEventListener('input', e => { speed = Number(e.target.value); });
$('#alg-form').addEventListener('submit', e => {
  e.preventDefault();
  applyAlgorithm($('#alg-input').value);
});
$('#copy-history').addEventListener('click', () => {
  if (history.length) navigator.clipboard?.writeText(history.join(' '));
});

window.addEventListener('keydown', e => {
  if (e.target.closest('input, textarea')) return;
  const mod = e.ctrlKey || e.metaKey;
  if (mod && e.key.toLowerCase() === 'z') { e.preventDefault(); e.shiftKey ? redo() : undo(); return; }
  if (mod && e.key.toLowerCase() === 'y') { e.preventDefault(); redo(); return; }
  if (mod || e.altKey) return;
  const face = e.key.toUpperCase();
  if (FACES.includes(face)) enqueue(face + (e.shiftKey ? "'" : ''));
  else if (e.key === ' ') { e.preventDefault(); scramble(); }
  else if (e.key.toLowerCase() === 'n') solver.step();
  else if (e.key === 'Escape') reset();
});

// Handy from the dev console, and the hook a future solver panel will use.
window.cube = {
  get state() { return Uint8Array.from(state); },
  get history() { return history.slice(); },
  move: name => enqueue(name),
  play: text => applyAlgorithm(text),
  scramble, reset, undo, redo, idle,
  view,
  solver,
  batch,
  engine,
};
