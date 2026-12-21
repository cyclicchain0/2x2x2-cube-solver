// Three.js rendering of the cube. The view is always drawn from a model state:
// a turn animates the affected cubies, then they snap back home and the stickers
// are recoloured from the new state. That way the view can never drift from the model.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import { RoundedBoxGeometry } from 'three/addons/RoundedBoxGeometry.js';
import { STICKERS } from './cube.js';

// U R F D L B
export const FACE_COLORS = ['#f4f4f2', '#c8102e', '#009b48', '#ffd500', '#ff5800', '#0046ad'];

const CUBIE_SIZE = 0.97;
const STICKER_SIZE = 0.84;
const easeInOut = t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

function roundedSquare(size, radius) {
  const h = size / 2, r = radius;
  const s = new THREE.Shape();
  s.moveTo(-h + r, -h);
  s.lineTo(h - r, -h); s.quadraticCurveTo(h, -h, h, -h + r);
  s.lineTo(h, h - r); s.quadraticCurveTo(h, h, h - r, h);
  s.lineTo(-h + r, h); s.quadraticCurveTo(-h, h, -h, h - r);
  s.lineTo(-h, -h + r); s.quadraticCurveTo(-h, -h, -h + r, -h);
  return new THREE.ShapeGeometry(s, 6);
}

export class CubeView {
  constructor(container) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(35, 1, 0.1, 100);
    this.camera.position.set(3.6, 3.0, 4.6);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enablePan = false;
    this.controls.enableDamping = true;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 14;
    this.controls.rotateSpeed = 0.9;

    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 1.6));
    const key = new THREE.DirectionalLight(0xffffff, 1.6);
    key.position.set(4, 7, 5);
    this.scene.add(key);
    const fill = new THREE.DirectionalLight(0xffffff, 0.6);
    fill.position.set(-5, -3, -4);
    this.scene.add(fill);

    this.cubeGroup = new THREE.Group();
    this.scene.add(this.cubeGroup);

    this.stickerMaterials = FACE_COLORS.map(c =>
      new THREE.MeshStandardMaterial({ color: c, roughness: 0.35, metalness: 0.0 }));
    this._buildCubies();

    this.raycaster = new THREE.Raycaster();
    this.animation = null;

    new ResizeObserver(() => this._resize()).observe(container);
    this._resize();
    this.renderer.setAnimationLoop(t => this._tick(t));
  }

  _buildCubies() {
    const bodyGeom = new RoundedBoxGeometry(CUBIE_SIZE, CUBIE_SIZE, CUBIE_SIZE, 4, 0.08);
    const bodyMat = new THREE.MeshStandardMaterial({ color: 0x15161a, roughness: 0.85 });
    const stickerGeom = roundedSquare(STICKER_SIZE, 0.1);

    this.cubies = [];             // { group, home: Vector3, pos: [x,y,z] }
    this.stickerMeshes = [];      // indexed by sticker index
    const byPos = new Map();

    for (const s of STICKERS) {
      const k = s.pos.join(',');
      if (!byPos.has(k)) {
        const group = new THREE.Group();
        const home = new THREE.Vector3(...s.pos).multiplyScalar(0.5);
        group.position.copy(home);
        const body = new THREE.Mesh(bodyGeom, bodyMat);
        body.userData = { cubiePos: s.pos };
        group.add(body);
        this.cubeGroup.add(group);
        const cubie = { group, home, pos: s.pos };
        byPos.set(k, cubie);
        this.cubies.push(cubie);
      }
      const cubie = byPos.get(k);
      const mesh = new THREE.Mesh(stickerGeom, this.stickerMaterials[s.index >> 2]);
      const n = new THREE.Vector3(...s.normal);
      mesh.position.copy(n).multiplyScalar(CUBIE_SIZE / 2 + 0.002);
      mesh.lookAt(n.clone().multiplyScalar(2));   // plane's +z faces outward
      mesh.userData = { cubiePos: s.pos, normal: s.normal, sticker: s.index };
      cubie.group.add(mesh);
      this.stickerMeshes[s.index] = mesh;
    }
  }

  /** Recolour all stickers from a 24-entry state. */
  setState(state) {
    for (let i = 0; i < 24; i++) this.stickerMeshes[i].material = this.stickerMaterials[state[i]];
  }

  get isAnimating() { return this.animation !== null; }

  /**
   * Animate one move (from MOVES). Resolves when done; the caller then calls
   * setState() with the post-move state, which coincides with the final pose.
   */
  animateMove(move, duration = 250) {
    return new Promise(resolve => {
      const pivot = new THREE.Group();
      this.cubeGroup.add(pivot);
      const moving = this.cubies.filter(c => c.pos[move.axis] === move.layer);
      for (const c of moving) pivot.attach(c.group);
      const axis = new THREE.Vector3().setComponent(move.axis, 1);
      this.animation = { pivot, moving, axis, angle: move.angle, duration: Math.max(1, duration), start: null, resolve };
    });
  }

  _finishAnimation() {
    const { pivot, moving, resolve } = this.animation;
    for (const c of moving) {
      this.cubeGroup.add(c.group);
      c.group.position.copy(c.home);
      c.group.quaternion.identity();
    }
    this.cubeGroup.remove(pivot);
    this.animation = null;
    resolve();
  }

  _tick(time) {
    const a = this.animation;
    if (a) {
      if (a.start === null) a.start = time;
      const t = Math.min(1, (time - a.start) / a.duration);
      a.pivot.quaternion.setFromAxisAngle(a.axis, a.angle * easeInOut(t));
      if (t >= 1) this._finishAnimation();
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  _resize() {
    const w = this.container.clientWidth, h = this.container.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    // keep the cube a comfortable size on narrow (portrait) screens
    this.camera.fov = w < h ? 35 * Math.min(1.8, h / w) : 35;
    this.camera.updateProjectionMatrix();
  }

  /**
   * What's under a client-space point: { cubiePos, normal: [x,y,z], point: Vector3 } or null.
   * Hits on the black plastic count too, using the nearest axis-aligned face normal.
   */
  pick(clientX, clientY) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    const hit = this.raycaster.intersectObject(this.cubeGroup, true)[0];
    if (!hit) return null;
    const { cubiePos } = hit.object.userData;
    let normal = hit.object.userData.normal;
    if (!normal) {
      // body hit: the cubie is unrotated when idle, so local normal = world normal
      const n = hit.face.normal;
      const comps = [n.x, n.y, n.z];
      let best = 0;
      for (let i = 1; i < 3; i++) if (Math.abs(comps[i]) > Math.abs(comps[best])) best = i;
      normal = [0, 0, 0];
      normal[best] = Math.sign(comps[best]);
      // only outer faces of a cubie are meaningful
      if (normal[best] !== cubiePos[best]) return null;
    }
    return { cubiePos, normal, point: hit.point.clone() };
  }

  /** Project a world point to client-space pixels. */
  toScreen(v) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const p = v.clone().project(this.camera);
    return { x: rect.left + (p.x + 1) / 2 * rect.width, y: rect.top + (1 - p.y) / 2 * rect.height };
  }
}
