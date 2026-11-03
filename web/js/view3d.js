// 3D view: the plane z = 0 with grid, the drum on it (a polygon, or curved loops with
// holes), and an eigenfunction drawn as the surface z = H * amp * u(x, y) / max|u|.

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

// Even-odd test: is (x, y) inside the drum (closed loops: the outer boundary and holes)?
function insideLoops(loops, x, y) {
  let inside = false;
  for (const pts of loops) {
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const [xi, yi] = pts[i], [xj, yj] = pts[j];
      if ((yi > y) !== (yj > y) && x < xi + (y - yi) * (xj - xi) / (yj - yi)) inside = !inside;
    }
  }
  return inside;
}

// Split the grid line {coordinate `across` = c}, running from lo to hi along the other
// coordinate, into the parts outside and inside the drum. Returns [outside, inside]
// as lists of [s0, s1] intervals.
function splitByLoops(loops, across, c, lo, hi) {
  if (!loops.length) return [[[lo, hi]], []];
  const along = 1 - across, cuts = [];
  for (const pts of loops) {
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], b = pts[(i + 1) % pts.length];
      if ((a[across] > c) === (b[across] > c)) continue;
      const t = (c - a[across]) / (b[across] - a[across]);
      cuts.push(a[along] + t * (b[along] - a[along]));
    }
  }
  cuts.sort((p, q) => p - q);
  const inside = [];
  for (let k = 0; k + 1 < cuts.length; k += 2) {
    const s0 = Math.max(lo, cuts[k]), s1 = Math.min(hi, cuts[k + 1]);
    if (s1 > s0) inside.push([s0, s1]);
  }
  const outside = [];
  let s = lo;
  for (const [s0, s1] of inside) { if (s0 > s) outside.push([s, s0]); s = s1; }
  if (hi > s) outside.push([s, hi]);
  return [outside, inside];
}

// Opacity of the parts of the plane z = 0 that lie inside the drum, so that the
// membrane shows through where it dips below the plane.
const INSIDE_GRID_OPACITY = 0.25;
const INSIDE_LABEL_OPACITY = 0.35;
const FILL_OPACITY = { edit: 0.07, mode: 0.025 };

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
  // A polygon being drawn: closed once it has 3 vertices, an open path before that.
  setPolygon(pts) {
    this.setDomain({ loops: pts.length >= 3 ? [pts] : [], open: pts.length === 2 ? pts : null, dots: pts });
  }

  // domain = {loops: closed polylines (outer boundary first, then holes), open: an open
  // path or null, dots: points to mark (polygon vertices, freeform handles)}
  setDomain(domain) {
    const loops = domain.loops || [], dots = domain.dots || [];
    disposeGroup(this.gridGroup);
    disposeGroup(this.polyGroup);
    this.fill = null;
    let xmin = -5, xmax = 5, ymin = -5, ymax = 5;
    const all = loops.length ? loops[0] : domain.open || dots;
    if (all.length) {
      xmin = Infinity; xmax = -Infinity; ymin = Infinity; ymax = -Infinity;
      for (const p of all) { xmin = Math.min(xmin, p[0]); xmax = Math.max(xmax, p[0]); ymin = Math.min(ymin, p[1]); ymax = Math.max(ymax, p[1]); }
    }
    this.bounds = { xmin, xmax, ymin, ymax };
    const D = Math.max(xmax - xmin, ymax - ymin, 1e-9);
    this.D = D;

    // Grid: a square centred on the polygon (the centre of its bounding box), reaching
    // the same distance in all four directions: half its size plus a margin of 0.35 D,
    // rounded up to a whole number of labelled steps.
    const pad = 0.35 * D;
    const cx = (xmin + xmax) / 2, cy = (ymin + ymax) / 2;
    const reach = D / 2 + pad;
    const { step: major, mant } = niceStep(2 * reach / 10);
    const minor = major / (mant === 2 ? 4 : 5);
    const R = Math.ceil(reach / major) * major;
    const gx0 = cx - R, gx1 = cx + R, gy0 = cy - R, gy1 = cy + R;
    const zg = -1e-4 * D;
    // Each line is split into the part outside the drum (drawn normally) and the part
    // inside it (faint, so that the membrane is not covered by the grid).
    const out = { minor: [], major: [], axis: [] }, inn = { minor: [], major: [], axis: [] };
    const addLine = (kind, across, c, lo, hi) => {
      const [o, i] = splitByLoops(loops, across, c, lo, hi);
      const put = (arr, [s0, s1]) => {
        if (across === 0) arr.push(c, s0, zg, c, s1, zg);      // x = c, along y
        else arr.push(s0, c, zg, s1, c, zg);                    // y = c, along x
      };
      o.forEach((iv) => put(out[kind], iv));
      i.forEach((iv) => put(inn[kind], iv));
    };
    const sub = Math.round(major / minor);
    // lines at whole multiples of the minor step inside the square; the axes x = 0 and
    // y = 0 are drawn where they cross it
    for (let k = Math.ceil(gx0 / minor - 1e-9); k <= Math.floor(gx1 / minor + 1e-9); k++) {
      addLine(k === 0 ? 'axis' : k % sub === 0 ? 'major' : 'minor', 0, k * minor, gy0, gy1);
    }
    for (let k = Math.ceil(gy0 / minor - 1e-9); k <= Math.floor(gy1 / minor + 1e-9); k++) {
      addLine(k === 0 ? 'axis' : k % sub === 0 ? 'major' : 'minor', 1, k * minor, gx0, gx1);
    }
    const seg = (arr, color, opacity = 1) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(arr, 3));
      const mat = opacity < 1
        ? new THREE.LineBasicMaterial({ color, transparent: true, opacity, depthWrite: false })
        : new THREE.LineBasicMaterial({ color });
      return new THREE.LineSegments(g, mat);
    };
    const colour = { minor: hexNum(C.gridMinor), major: hexNum(C.gridMajor), axis: hexNum(C.axis) };
    for (const kind of ['minor', 'major', 'axis']) {
      if (out[kind].length) this.gridGroup.add(seg(out[kind], colour[kind]));
      if (inn[kind].length) this.gridGroup.add(seg(inn[kind], colour[kind], INSIDE_GRID_OPACITY));
    }

    // tick labels along the axes (faint where they fall inside the drum)
    const lh = major * 0.15;
    const label = (text, x, y) => {
      const sp = textSprite(text, lh);
      sp.position.set(x, y, 0);
      if (loops.length && insideLoops(loops, x, y)) sp.material.opacity = INSIDE_LABEL_OPACITY;
      this.gridGroup.add(sp);
    };
    // along the axes if they cross the square, otherwise along its lower and left edges
    const yRow = gy0 <= 0 && 0 <= gy1 ? 0 : gy0, xCol = gx0 <= 0 && 0 <= gx1 ? 0 : gx0;
    for (let k = Math.ceil(gx0 / major - 1e-9); k <= Math.floor(gx1 / major + 1e-9); k++) {
      if (k !== 0 || yRow !== 0) label(formatTick(k * major, major), k * major, yRow - lh * 1.1);
    }
    for (let k = Math.ceil(gy0 / major - 1e-9); k <= Math.floor(gy1 / major + 1e-9); k++) {
      if (k !== 0 || xCol !== 0) label(formatTick(k * major, major), xCol - lh * 1.6, k * major);
    }
    const sx = textSprite('x', lh * 1.3, C.text); sx.position.set(gx1 + lh, yRow, 0); this.gridGroup.add(sx);
    const sy = textSprite('y', lh * 1.3, C.text); sy.position.set(xCol, gy1 + lh, 0); this.gridGroup.add(sy);

    // the drum: light fill on the plane and outline
    const ol = [];
    for (const L of loops) {
      for (let i = 0; i < L.length; i++) {
        const a = L[i], b = L[(i + 1) % L.length];
        ol.push(a[0], a[1], 2e-4 * D, b[0], b[1], 2e-4 * D);
      }
    }
    if (domain.open) {
      const [a, b] = domain.open;
      ol.push(a[0], a[1], 2e-4 * D, b[0], b[1], 2e-4 * D);
    }
    if (ol.length) this.polyGroup.add(seg(ol, hexNum(C.white)));
    {
      if (loops.length) {
        const shape = new THREE.Shape(loops[0].map((p) => new THREE.Vector2(p[0], p[1])));
        for (const H of loops.slice(1)) shape.holes.push(new THREE.Path(H.map((p) => new THREE.Vector2(p[0], p[1]))));
        const fill = new THREE.Mesh(new THREE.ShapeGeometry(shape),
          new THREE.MeshBasicMaterial({ color: hexNum(C.aqua), transparent: true,
                                        opacity: this.mode ? FILL_OPACITY.mode : FILL_OPACITY.edit,
                                        side: THREE.DoubleSide, depthWrite: false }));
        this.fill = fill;
        this.polyGroup.add(fill);
      }
    }
    if (dots.length) {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(dots.flatMap((p) => [p[0], p[1], 3e-4 * D]), 3));
      this.polyGroup.add(new THREE.Points(g, new THREE.PointsMaterial({ color: hexNum(C.aqua), size: 6, sizeAttenuation: false })));
    }
    this.camera.near = D * 1e-3;
    this.camera.far = D * 200;
    this.camera.updateProjectionMatrix();
    this._update();          // surface height is proportional to D
  }

  fitCamera() {
    this.fittedD = this.D;             // the size the camera was last fitted to (main.js)
    const b = this.bounds;
    const cx = (b.xmin + b.xmax) / 2, cy = (b.ymin + b.ymax) / 2;
    const D = this.D;
    const dist = D * 2.6;               // the drum framed clear of the side and bottom panels
    this.controls.target.set(cx, cy, 0);
    this.camera.position.set(cx + 0.15 * dist, cy - 0.8 * dist, 0.62 * dist);
    this.controls.update();
  }

  // --------------------------------------------------------------- solution
  setSolution(sol) {
    disposeGroup(this.surfGroup);
    this.surface = null; this.wire = null; this.mode = null;
    if (this.fill) this.fill.material.opacity = FILL_OPACITY.edit;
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
    // nodal lines (where the membrane crosses z = 0): fainter than the boundary
    this.nodalLines = new THREE.LineSegments(new THREE.BufferGeometry(),
      new THREE.LineBasicMaterial({ color: NODAL_HEX, transparent: true, opacity: 0.16, depthWrite: false }));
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
    if (this.fill) this.fill.material.opacity = FILL_OPACITY.mode;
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
    if (this.fill) this.fill.material.opacity = FILL_OPACITY.edit;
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
