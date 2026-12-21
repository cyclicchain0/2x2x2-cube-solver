# 2×2×2 Cube

A 3D 2×2×2 Rubik's-style cube simulator in the browser, as the base for auto-solvers and reinforcement learning later.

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

## Layout

```
web/
  js/cube.js         pure cube model, with no rendering (reuse for solvers / RL)
  js/view.js         Three.js scene: cubies, turn animation, picking
  js/interaction.js  drag-to-turn gesture → move name
  js/main.js         move queue, undo/redo, scramble, panel UI, keyboard
  tests.html         model tests (run in the browser)
```

### State representation (`cube.js`)

- The state is a `Uint8Array(24)`: one colour index per sticker (0–5 = U R F D L B).
- Sticker index = `face*4 + row*2 + col`, in the standard net layout (U on top; L F R B across; D below).
- Each move is a precomputed gather permutation, so `next[j] = state[move.src[j]]`. The permutations come from the 3D geometry, not written by hand.
- `FIXED_CORNER_MOVES` (U, R and F turns) keep the DBL corner still and reach all 3,674,160 states. That makes them a natural action space for RL. The tests check this count with a breadth-first search.

### Hooks for a solver

The view only ever draws from the model state: it animates a turn, then snaps the cubies back and recolours them. A solver only needs to produce move names. Until there is a solver panel, you can drive the cube from the dev console:

```js
cube.state            // copy of the 24-sticker state
cube.play("R U2 F'")  // queue moves
await cube.idle()     // wait for the animation to finish
cube.scramble(); cube.reset(); cube.undo();
```
