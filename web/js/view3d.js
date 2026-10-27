// 3D view: the plane z = 0 with grid, the polygon on it, and an eigenfunction
// drawn as the surface z = H * amp * u(x, y) / max|u|.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { divergingRGB, NODAL_HEX, SURFACE_BASE_RGB } from './field.js';
import { C, hexNum } from './theme.js';
import { niceStep, formatTick } from './geometry.js';

// sRGB byte -> linear float, since three.js treats vertex colours as linear
const LIN = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const c = i / 255;
  LIN[i] = c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function disposeGroup(g) {
  for (const obj of [...g.children]) {
    g.remove(obj);
    obj.traverse((o) => {
      if (o.geometry) o.geometry.dispose();
      if (o.material) {
        const mats = Array.isArray(o.material) ? o.material : [o.material];
        for (const m of mats) { if (m.map) m.map.dispose(); m.dispose(); }
      }
    });
  }
}

function textSprite(text, worldHeight, color = C.muted) {
  const fontPx = 48;
  const cv = document.createElement('canvas');
  const ctx = cv.getContext('2d');
  ctx.font = `${fontPx}px -apple-system, "Segoe UI", system-ui, sans-serif`;
  const w = Math.ceil(ctx.measureText(text).width) + 16;
  cv.width = w; cv.height = fontPx + 16;
  const c2 = cv.getContext('2d');
  c2.font = `${fontPx}px -apple-system, "Segoe UI", system-ui, sans-serif`;
  c2.textAlign = 'center'; c2.textBaseline = 'middle';
  c2.lineWidth = 8; c2.strokeStyle = C.halo; c2.lineJoin = 'round';
  c2.strokeText(text, w / 2, cv.height / 2);
  c2.fillStyle = color; c2.fillText(text, w / 2, cv.height / 2);
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  const mat = new THREE.SpriteMaterial({ map: tex, depthWrite: false, transparent: true });
  const sp = new THREE.Sprite(mat);
  sp.scale.set(worldHeight * cv.width / cv.height, worldHeight, 1);
  return sp;
}

export class Scene3D {
  constructor(container) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(window.devicePixelRatio || 1);
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(hexNum(C.bg));
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.01, 1000);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(0, -12, 9);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.12;
    this.controls.screenSpacePanning = true;

    const hemi = new THREE.HemisphereLight(0xffffff, 0x6c7890, 1.6);
    hemi.position.set(0, 0, 1);
    this.scene.add(hemi);
    this.sun = new THREE.DirectionalLight(0xffffff, 1.4);
    this.sun.position.set(-0.35, -0.6, 1.0);
    this.scene.add(this.sun);

    this.gridGroup = new THREE.Group();
    this.polyGroup = new THREE.Group();
    this.surfGroup = new THREE.Group();
    this.reconGroup = new THREE.Group();
    this.scene.add(this.gridGroup, this.polyGroup, this.surfGroup, this.reconGroup);

    this.D = 10;            // characteristic size of the scene
    this.heightScale = 1;
    this.amp = 1;
    this.mode = null;       // {u, umax}
    this.surface = null;
    this.wire = null;
    this.wireOn = false;
    this.setPolygon([]);
  }

  resize(w, h) {
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = w + 'px';
    this.renderer.domElement.style.height = h + 'px';
    this.camera.aspect = w / Math.max(1, h);
    this.camera.updateProjectionMatrix();
  }

  // ------------------------------------------------------------------ static
  setPolygon(pts) {
    disposeGroup(this.gridGroup);
    disposeGroup(this.polyGroup);
    let xmin = -5, xmax = 5, ymin = -5, ymax = 5;
    if (pts.length) {
      xmin = Math.min(...pts.map((p) => p[0])); xmax = Math.max(...pts.map((p) => p[0]));
      ymin = Math.min(...pts.map((p) => p[1])); ymax = Math.max(...pts.map((p) => p[1]));
    }
    this.bounds = { xmin, xmax, ymin, ymax };
    const D = Math.max(xmax - xmin, ymax - ymin, 1e-9);
    this.D = D;

    // grid covering the polygon and the origin, with some margin
    const pad = 0.35 * D;
    let gx0 = Math.min(xmin, 0) - pad, gx1 = Math.max(xmax, 0) + pad;
    let gy0 = Math.min(ymin, 0) - pad, gy1 = Math.max(ymax, 0) + pad;
    const { step: major, mant } = niceStep(Math.max(gx1 - gx0, gy1 - gy0) / 10);
    const minor = major / (mant === 2 ? 4 : 5);
    gx0 = Math.floor(gx0 / major) * major; gx1 = Math.ceil(gx1 / major) * major;
    gy0 = Math.floor(gy0 / major) * major; gy1 = Math.ceil(gy1 / major) * major;
    const zg = -1e-4 * D;
    const minorPos = [], majorPos = [];
    const sub = Math.round(major / minor);
    for (let k = Math.round(gx0 / minor); k <= Math.round(gx1 / minor); k++) {
      if (k === 0) continue;
      const arr = k % sub === 0 ? majorPos : minorPos;
      arr.push(k * minor, gy0, zg, k * minor, gy1, zg);
    }
    for (let k = Math.round(gy0 / minor); k <= Math.round(gy1 / minor); k++) {
      if (k === 0) continue;
      const arr = k % sub === 0 ? majorPos : minorPos;
      arr.push(gx0, k * minor, zg, gx1, k * minor, zg);
    }
    const seg = (arr, color) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(arr, 3));
      return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color }));
    };
    this.gridGroup.add(seg(minorPos, hexNum(C.gridMinor)), seg(majorPos, hexNum(C.gridMajor)));
    this.gridGroup.add(seg([gx0, 0, zg, gx1, 0, zg, 0, gy0, zg, 0, gy1, zg], hexNum(C.axis)));

    // tick labels along the axes
    const lh = major * 0.15;
    for (let k = Math.round(gx0 / major); k <= Math.round(gx1 / major); k++) {
      if (k === 0) continue;
      const s = textSprite(formatTick(k * major, major), lh);
      s.position.set(k * major, -lh * 1.1, 0);
      this.gridGroup.add(s);
    }
    for (let k = Math.round(gy0 / major); k <= Math.round(gy1 / major); k++) {
      if (k === 0) continue;
      const s = textSprite(formatTick(k * major, major), lh);
      s.position.set(-lh * 1.6, k * major, 0);
      this.gridGroup.add(s);
    }
    const sx = textSprite('x', lh * 1.3, C.text); sx.position.set(gx1 + lh, 0, 0); this.gridGroup.add(sx);
    const sy = textSprite('y', lh * 1.3, C.text); sy.position.set(0, gy1 + lh, 0); this.gridGroup.add(sy);

    // polygon: light fill on the plane and outline
    if (pts.length >= 2) {
      const ol = [];
      const n = pts.length;
      const closed = n >= 3;
      for (let i = 0; i < (closed ? n : n - 1); i++) {
        const a = pts[i], b = pts[(i + 1) % n];
        ol.push(a[0], a[1], 2e-4 * D, b[0], b[1], 2e-4 * D);
      }
      this.polyGroup.add(seg(ol, hexNum(C.white)));
      if (closed) {
        const shape = new THREE.Shape(pts.map((p) => new THREE.Vector2(p[0], p[1])));
        const fill = new THREE.Mesh(new THREE.ShapeGeometry(shape),
          new THREE.MeshBasicMaterial({ color: hexNum(C.aqua), transparent: true, opacity: 0.07,
                                        side: THREE.DoubleSide, depthWrite: false }));
        this.polyGroup.add(fill);
      }
    }
    if (pts.length) {
      const dots = new THREE.BufferGeometry();
      dots.setAttribute('position', new THREE.Float32BufferAttribute(pts.flatMap((p) => [p[0], p[1], 3e-4 * D]), 3));
      this.polyGroup.add(new THREE.Points(dots, new THREE.PointsMaterial({ color: hexNum(C.aqua), size: 6, sizeAttenuation: false })));
    }
    this.camera.near = D * 1e-3;
    this.camera.far = D * 200;
    this.camera.updateProjectionMatrix();
    this._update();          // surface height is proportional to D
  }

  fitCamera() {
    const b = this.bounds;
    const cx = (b.xmin + b.xmax) / 2, cy = (b.ymin + b.ymax) / 2;
    const D = this.D;
    const dist = D * 1.9;
    this.controls.target.set(cx, cy, 0);
    this.camera.position.set(cx + 0.15 * dist, cy - 0.8 * dist, 0.62 * dist);
    this.controls.update();
  }

  // --------------------------------------------------------------- solution
  setSolution(sol) {
    disposeGroup(this.surfGroup);
    this.surface = null; this.wire = null; this.mode = null;
    this.sol = sol;
    if (!sol) return;
    const n = sol.n;
    const pos = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) { pos[3 * i] = sol.nodes[2 * i]; pos[3 * i + 1] = sol.nodes[2 * i + 1]; }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(3 * n), 3));
    g.setIndex(new THREE.BufferAttribute(sol.tris, 1));
    this.surface = new THREE.Mesh(g, new THREE.MeshPhongMaterial({
      vertexColors: true, side: THREE.DoubleSide, shininess: 35, specular: 0x1a1a1a,
      polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }));
    this.wire = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true,
      transparent: true, opacity: 0.10 }));
    this.wire.visible = this.wireOn;
    this.nodalLines = new THREE.LineSegments(new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: NODAL_HEX }));
    this.surfGroup.add(this.surface, this.wire, this.nodalLines);
    this.surfGroup.visible = false;
  }

  // u: Float32Array of nodal values; nodal: flat segment list of {u = 0}
  showMode(u, umax, nodal) {
    if (!this.surface) return;
    this.mode = { u, umax };
    const z = 1e-4 * this.D;
    const arr = new Float32Array((nodal.length / 2) * 3);
    for (let i = 0, j = 0; i < nodal.length; i += 2, j += 3) { arr[j] = nodal[i]; arr[j + 1] = nodal[i + 1]; arr[j + 2] = z; }
    this.nodalLines.geometry.dispose();
    const ng = new THREE.BufferGeometry();
    ng.setAttribute('position', new THREE.BufferAttribute(arr, 3));
    this.nodalLines.geometry = ng;
    this.surfGroup.visible = true;
    this._update();
  }

  // Reconstructed drum on the plane: dashed boundary and its points.
  setRecon(recon) {
    disposeGroup(this.reconGroup);
    if (!recon) return;
    const z = 4e-4 * this.D;
    for (const B of recon.boundaries) {
      const g = new THREE.BufferGeometry().setFromPoints(B.map((p) => new THREE.Vector3(p[0], p[1], z)));
      const line = new THREE.LineLoop(g, new THREE.LineDashedMaterial({
        color: hexNum(C.gold), dashSize: 0.025 * this.D, gapSize: 0.018 * this.D }));
      line.computeLineDistances();
      this.reconGroup.add(line);
    }
    if (recon.showPoints) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(recon.points.flatMap((p) => [p[0], p[1], z]), 3));
      this.reconGroup.add(new THREE.Points(g, new THREE.PointsMaterial({ color: hexNum(C.gold), size: 4, sizeAttenuation: false })));
    }
    if (recon.fit) {
      const g = new THREE.BufferGeometry().setFromPoints(recon.fit.map((p) => new THREE.Vector3(p[0], p[1], 2 * z)));
      const line = new THREE.LineLoop(g, new THREE.LineDashedMaterial({
        color: hexNum(C.violet), dashSize: 0.008 * this.D, gapSize: 0.014 * this.D }));
      line.computeLineDistances();
      this.reconGroup.add(line);
      const gp = new THREE.BufferGeometry();
      gp.setAttribute('position', new THREE.Float32BufferAttribute(recon.fit.flatMap((p) => [p[0], p[1], 2 * z]), 3));
      this.reconGroup.add(new THREE.Points(gp, new THREE.PointsMaterial({ color: hexNum(C.violet), size: 7, sizeAttenuation: false })));
    }
  }

  hideMode() {
    this.mode = null;
    this.surfGroup.visible = false;
  }

  setAmplitude(a) { if (a !== this.amp) { this.amp = a; this._update(); } }
  setHeightScale(s) { if (s !== this.heightScale) { this.heightScale = s; this._update(); } }
  setWireframe(on) { this.wireOn = on; if (this.wire) this.wire.visible = on; }

  _update() {
    if (!this.mode || !this.surface) return;
    const { u, umax } = this.mode;
    const g = this.surface.geometry;
    const pos = g.attributes.position.array;
    const col = g.attributes.color.array;
    const H = 0.35 * this.D * this.heightScale;
    const a = this.amp;
    for (let i = 0; i < u.length; i++) {
      const v = a * u[i] / umax;
      pos[3 * i + 2] = H * v;
      const c = divergingRGB(v, SURFACE_BASE_RGB);
      col[3 * i] = LIN[c[0] | 0]; col[3 * i + 1] = LIN[c[1] | 0]; col[3 * i + 2] = LIN[c[2] | 0];
    }
    g.attributes.position.needsUpdate = true;
    g.attributes.color.needsUpdate = true;
    g.computeVertexNormals();
    g.computeBoundingSphere();
  }

  render() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
