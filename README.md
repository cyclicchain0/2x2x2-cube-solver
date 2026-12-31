# 2×2×2 Cube

A 3D 2×2×2 Rubik's-style cube simulator in the browser, with an optimal BFS solver. A Python twin of the cube logic (`src/cube2`) is the base for reinforcement learning.

## Run

```bash
python3 -m http.server 8000 -d web
```

Then open <http://localhost:8000>. You need a server because the browser won't load ES modules from `file://`. Three.js is included in `web/vendor/`, so it works offline with no build step.

Model tests: <http://localhost:8000/tests.html>

## Controls

| Action | How |
| --- | --- |
| Turn a layer | Drag across a sticker in the direction you want it to move |
| Rotate the view | Drag outside the cube · scroll or pinch to zoom |
| Face turns | `U D L R F B`, hold `Shift` for counter-clockwise, or use the move buttons |
| Scramble / reset | `Space` / `Esc` |
| Undo / redo | `Ctrl+Z` / `Ctrl+Shift+Z` |
| Play a sequence | Type standard notation in the panel, e.g. `R U R' U'` |
| Solver | **Step** (or `N`) plays the next optimal move, **Solve** plays them all |

## Layout

```
web/
  js/cube.js         pure cube model, with no rendering (reuse for solvers / RL)
  js/view.js         Three.js scene: cubies, turn animation, picking
  js/interaction.js  drag-to-turn gesture → move name
  js/main.js         move queue, undo/redo, scramble, panel UI, keyboard
  js/solvers.js      solver engine (no DOM): one result type for every solver
  js/solverPanel.js  solver list, results, step / solve
  js/batch.js        batch testing logic: seeded position sampling, summaries
  js/batchPanel.js   batch test dialog
  js/solver/
    coords.js        state <-> index in [0, 3,674,160): corner permutation x twist
    bfs.js           full breadth-first search + downhill solve
    bfs.worker.js    runs the BFS off the main thread at page load
    dqn.js           runs the exported DQN network (greedy policy)
    search.js        DQN-guided search (never repeats a position, always finishes)
    search.worker.js runs that search off the main thread
  models/            exported DQN weights (dqn.bin) and metadata (dqn.json)
  tests.html         model tests (run in the browser)
src/cube2/
  cube.py            Python twin of cube.js (numpy, batch-friendly)
  coords.py          twin of coords.js, vectorised encode / decode
  bfs.py             BFSSolver: distance table, solve, states at a given depth
  env.py             Cube2Env: Gymnasium-style RL environment
  qnet.py            the trained network as plain numpy
  agents/dqn_search.py  DQN-guided search
tests/               pytest suite, incl. parity with the JS implementation
```

### State representation (`cube.js`)

- The state is a `Uint8Array(24)`: one colour index per sticker (0–5 = U R F D L B).
- Sticker index = `face*4 + row*2 + col`, in the standard net layout (U on top; L F R B across; D below).
- Each move is a precomputed gather permutation, so `next[j] = state[move.src[j]]`. The permutations come from the 3D geometry, not written by hand.
- `FIXED_CORNER_MOVES` (U, R and F turns) keep the DBL corner still and reach all 3,674,160 states. That makes them a natural action space for RL. The tests check this count with a breadth-first search.

### BFS solver

At page load a worker runs a breadth-first search from the solved cube over every state. With the DBL corner held fixed, each state gets an index: the permutation of the other 7 corners (7! = 5040) times their twists (3⁶ = 729). That gives 3,674,160 states. The search stores each state's distance in a 3.6 MB `Uint8Array`. The panel shows how long the search took.

To solve, take any move that lowers the distance by one, and repeat until solved. That gives a shortest solution in the half-turn metric, where `U`, `U'` and `U2` each count as one move. Every position needs 11 moves or fewer. Positions turned with D, L or B are first relabelled as a whole-cube rotation so the DBL corner looks solved. Solutions therefore only use U, R and F turns.

The tests check the per-depth counts against the known distribution: 1, 9, 54, 321, 1847, 9992, 50136, 227536, 870072, 1887748, 623800, 2644.

The distance table is also a ready-made source of labels for RL: exact cost-to-go for every state.

### Hooks for a solver

The view only ever draws from the model state: it animates a turn, then snaps the cubies back and recolours them. A new solver only needs to produce move names. You can also drive the cube from the dev console:

```js
cube.state            // copy of the 24-sticker state
cube.play("R U2 F'")  // queue moves
await cube.idle()     // wait for the animation to finish
cube.scramble(); cube.reset(); cube.undo();
cube.solver.step(); cube.solver.play();
```

## Python package (`src/cube2`)

The same model, index and BFS solver as `web/js`, in numpy. States, move permutations, indices and solutions match the browser version exactly. `tests/test_parity.py` checks this against data exported from the JS code.

```bash
uv sync                      # numpy + pytest; add --extra gym for Gymnasium
uv run pytest                # Python tests
uv run python -m cube2 bfs   # full BFS (about 0.3 s) and states per depth
uv run python -m cube2 solve "R U2 F' R D L' B2 U"
```

```python
import cube2

state = cube2.apply_moves(cube2.solved_state(), cube2.parse_algorithm("R U F'"))
solver = cube2.BFSSolver()        # distance table for all 3,674,160 states
solver.distance(state)            # 3; also takes a (B, 24) batch
solver.solve(state)               # ['F', "U'", "R'"]

# Batched helpers for training
cube2.expand(states)              # (B, 24) -> (B, 9, 24): every child
cube2.apply_actions(states, a)    # apply action a[i] to states[i]
cube2.one_hot(states)             # (B, 144) float32 network input
```

### RL environment

`cube2.Cube2Env` follows the Gymnasium API (`reset` / `step`). With `gymnasium` installed (`uv sync --extra gym`) it is a real `gymnasium.Env` and passes Gymnasium's environment checker. Without it, it needs only numpy.

- **Actions:** the 9 U, R and F turns (`cube2.ACTIONS`). The DBL corner never moves, so the same position always gives the same observation.
- **Observation:** one-hot stickers, `float32` of shape `(144,)`.
- **Reward:** −1 per move. The episode terminates when solved and is truncated after `max_steps`.
- **Scrambles:** `scramble_depth=k` (or `(lo, hi)`) random moves. With `exact_depth=True`, it starts exactly `k` moves from solved, picked uniformly from the BFS table, which suits a curriculum. `reset(options=...)` also takes `{"depth": k}`, `{"scramble": "R U F'"}` or `{"state": array}`.
- **Info:** when the env has a solver, `info["distance"]` gives the optimal moves left after every step. Use it to measure how far an agent is from optimal.

```python
env = cube2.Cube2Env(scramble_depth=(1, 11), exact_depth=True, seed=0)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(0)   # index into cube2.ACTIONS ("U")
print(env.render())
```

### Keeping the two versions in sync

If you change indexing or move order in either version, regenerate the reference data (this needs Chrome or Chromium) and rerun the tests:

```bash
python3 tests/fixtures/export_js_reference.py
uv run pytest
```

## Benchmarking solvers

`cube2.bench` scores every approach the same way:

- **Test set:** 200 positions at each exact distance from 1 to 11 (only 9 exist at distance 1). They are drawn from the BFS table with a fixed seed, so the set is the same on every machine.
- **Interface:** an agent is a function `solve_batch(states) -> list[moves | None]`. For a policy that picks one move at a time, `bench.rollout(policy, states, max_moves)` turns it into one.
- **Checking:** every returned solution is replayed, and only real solves count.
- **Metrics per distance:** solve rate, mean length against optimal, the share of solves that are optimal, and wall time.

```bash
uv run python -m cube2.bench baselines   # random moves (the floor) and BFS (the ceiling)
uv run python -m cube2.bench report      # compare everything in bench/results/
```

### Approach 1: DQN with a curriculum (`cube2.agents.dqn`)

This is a standard Stable-Baselines3 DQN on `Cube2Env`, using a 512-512-256 network. It needs the `rl` extra:

```bash
uv sync --extra rl
uv run python -m cube2.agents.dqn train --steps 5000000 --name dqn   # about 50 min on an RTX 4060
uv run python -m cube2.agents.dqn eval runs/dqn/model.zip --name dqn
```

- **Why DQN fits:** with −1 reward per move, Q(s, a) is about −(1 + distance after move a). A well-trained greedy policy therefore follows the BFS table downhill.
- **Curriculum:** training starts with positions 1 move from solved, at distances drawn uniformly from 1 to the current level. The level goes up once 90% of the last 2,000 episodes are solved. Without this, random play almost never sees a solve.
- **Outputs:**
  - `runs/<name>/`: the model, the config, and `progress.jsonl`, which holds solve rates per distance on a small, separate test set every 250k steps.
  - `bench/results/<name>.json`: the final benchmark, scored with the greedy policy and at most 30 moves.

Every hyperparameter is a command-line flag, for example `--gamma 0.99 --gradient-steps 2`.

#### Results (5M steps, seed 0)

On the benchmark test set it solves 43% of positions (0.2% for random moves, 100% for BFS). Solved positions are optimal 80% of the time. It handles distances 1–5 almost perfectly, then drops: 44% at distance 6, 18% at 7, and under 7% at 8 or more. Most real positions are 8 or more moves from solved, so on a random scramble it solves only about 7%. The curriculum stalled at level 7 for the last 4M steps. Details are in `bench/results/dqn.json`, and the training curve is in `runs/dqn/progress.jsonl`.

#### Approach 2: DQN + search (`cube2.agents.dqn_search`)

The DQN alone can loop forever: it keeps picking the same moves. This variant uses the *same network* only to decide what to explore next, inside a best-first search that remembers every position it has seen:

- Each position is generated once, so the search can never repeat itself.
- There are only 3,674,160 positions and every one is reachable from every other, so the search is **complete**: given enough time it reaches the solved cube from anywhere. It is not a heuristic hope, and `tests/test_search.py` shows it still finishes with a useless or misleading network.
- Priority = `0.5 * g - Q(s, a)`, where `g` is the path length so far and `Q(s, a)` is about `-(1 + moves left)`. This is weighted A* with the network as the distance estimate. Weight 0 is plain greedy best-first (solves everything but with ~22-move solutions). Weight 0.5 gives much shorter solutions for little extra search.

It is a separate solver on purpose. The plain DQN is the honest result for "what did the network learn?", and the search is the result for "what can you build on top of it?".

```bash
uv run python -m cube2.agents.dqn_search bench      # benchmark (about 30 s), saved to bench/results/dqn-search.json
uv run python -m cube2.agents.dqn_search solve "R U2 F' R F U' R2 F2 U R'"
```

On the benchmark set it solves 100% of positions at every distance. 58% of solutions are optimal, and on average they are 1.2 moves longer than optimal. It explores 128 positions on average and 2,125 at most. Python and JavaScript give identical moves and exploration counts. The network is a heuristic: a bad one makes the search slower, never wrong.

**Trade-offs:** solutions are not guaranteed optimal. It takes time, which grows with how misleading the network is (about 0.3 ms per explored position in the browser). And it is no longer the network acting alone, so it says little about what the RL training achieved.

#### In the browser

The Solver panel lists BFS, DQN and DQN + search. Nothing runs until you press **Solve** or **Step**; **Run all solvers to compare** runs all three on the current position without moving the cube. The network (1.9 MB, 144-512-512-256-9) runs in plain JavaScript ([web/js/solver/dqn.js](web/js/solver/dqn.js)). The search runs in a worker ([web/js/solver/search.js](web/js/solver/search.js)), so it can be stopped without freezing the page. If the plain DQN gets stuck, Solve plays its attempt and then hands over to DQN + search from wherever the cube is, so one press always finishes (a repeat attempt would only loop again). The batch tester still reports the plain DQN's raw failures. **Test many scrambles…** opens a batch tester: pick the positions (random, spread over distances, or an exact distance), a seed and the solvers, and compare solve rate, optimality, time and positions explored. Any position can be loaded onto the cube. After you train a new model, re-export it:

```bash
uv run --extra rl python -m cube2.agents.export_web runs/dqn/model.zip --name dqn
```

The export stores reference Q-values, which the browser checks at load time, and `tests/test_web_model.py` checks in Python. It also stores Python's search results, which `web/tests.html` compares against the JS search. Greedy solves in JS and Python were identical on 409 test positions.
