// Mouse / touch: drag across the cube to turn a layer, drag off the cube to orbit.

import * as THREE from 'three';
import { FACE_AXIS } from './cube.js';

const DRAG_THRESHOLD = 10; // px before a drag counts as a turn

const FACE_FOR = {}; // "axis,layer" -> face letter
for (const [face, { axis, layer }] of Object.entries(FACE_AXIS)) FACE_FOR[`${axis},${layer}`] = face;

/**
 * Turn a drag that started on a cube face into a move name.
 * hit: { cubiePos, normal, point } from CubeView.pick; drag: screen-space {dx, dy}.
 */
function moveFromDrag(view, hit, dx, dy) {
  const len = Math.hypot(dx, dy);
  const n = new THREE.Vector3(...hit.normal);
  const normalAxis = hit.normal.findIndex(v => v !== 0);

  // Of the four in-plane directions, pick the one whose on-screen direction best matches the drag.
  const origin = view.toScreen(hit.point);
  let best = null;
  for (let axis = 0; axis < 3; axis++) {
    if (axis === normalAxis) continue;
    for (const sign of [1, -1]) {
      const t = new THREE.Vector3().setComponent(axis, sign);
      const p = view.toScreen(hit.point.clone().addScaledVector(t, 0.5));
      const sx = p.x - origin.x, sy = p.y - origin.y;
      const sl = Math.hypot(sx, sy) || 1;
      const score = (sx * dx + sy * dy) / (sl * len);
      if (!best || score > best.score) best = { score, t };
    }
  }

  // Rotating +90° about r = n × t moves a point on this face in direction t.
  const r = new THREE.Vector3().crossVectors(n, best.t);
  const rc = [Math.round(r.x), Math.round(r.y), Math.round(r.z)];
  const axis = rc.findIndex(v => v !== 0);
  const layer = hit.cubiePos[axis];
  const face = FACE_FOR[`${axis},${layer}`];
  // Clockwise turn of that face is -90° · layer about +axis.
  const clockwise = rc[axis] === -layer;
  return face + (clockwise ? '' : "'");
}

export function attachInteraction(view, onMove) {
  const el = view.renderer.domElement;
  let drag = null; // { id, x, y, hit, done }

  // Capture phase so we run before OrbitControls and can switch it off for this gesture.
  el.addEventListener('pointerdown', e => {
    if (drag || e.button !== 0) return;
    const hit = view.pick(e.clientX, e.clientY);
    if (!hit) return;
    view.controls.enabled = false;
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY, hit, done: false };
    try { el.setPointerCapture(e.pointerId); } catch { /* synthetic events */ }
  }, { capture: true });

  el.addEventListener('pointermove', e => {
    if (!drag || e.pointerId !== drag.id) {
      if (!drag && e.pointerType === 'mouse') el.style.cursor = view.pick(e.clientX, e.clientY) ? 'grab' : 'default';
      return;
    }
    if (drag.done) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.hypot(dx, dy) < DRAG_THRESHOLD) return;
    drag.done = true;
    onMove(moveFromDrag(view, drag.hit, dx, dy));
  });

  const end = e => {
    if (!drag || e.pointerId !== drag.id) return;
    drag = null;
    view.controls.enabled = true;
  };
  el.addEventListener('pointerup', end);
  el.addEventListener('pointercancel', end);
}
