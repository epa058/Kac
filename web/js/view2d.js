// The 2D plane: Desmos-style grid, pan/zoom, polygon editing, and display of
// an eigenfunction as a colour field with level curves. In the freeform mode the
// editing is done by plane.editor (freeform.js); in the formula mode the drum is
// edited on its own graph (formula.js) and only shown here.

import { niceStep, formatTick, closestOnSegment, isSimple, insertVertex, polygonWithHolesOk, pointInPolygon } from './geometry.js';
import { rasterize, contour, NODAL_CSS, POS_LEVEL_CSS, NEG_LEVEL_CSS } from './field.js';
import { C, rgba } from './theme.js';

const VERTEX_HIT_PX = 9;
const EDGE_HIT_PX = 7;
const CLICK_SLOP_PX = 4;
// A double-click is the browser's dblclick event, so it follows the system's double-click
// time. The clicks it consists of have already been handled one by one by then; for the
// polygon, a double-click inside undoes what they did (each click inside adds a vertex)
// and makes a hole instead.

export class Plane2D {
  constructor(canvas, app) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.app = app;
    this.view = { cx: 0, cy: 0, scale: 50 };     // scale = CSS px per world unit
    this.W = 1; this.H = 1; this.dpr = 1;
    this.hover = null;        // {type: 'vertex'|'edge', index, point}
    this.drag = null;
    this.mouseS = null;       // cursor, screen coords
    this.fieldCache = null;
    this.dirty = true;
    this.field = null;        // set by setField()
    this.recon = null;        // reconstructed drum overlay, set by setRecon()
    this.editor = null;       // the freeform editor, while that mode is on
    this._bindEvents();
    this.resize();
  }

  // ---------------------------------------------------------------- geometry
  toScreen(x, y) {
    const v = this.view;
    return [this.W / 2 + (x - v.cx) * v.scale, this.H / 2 - (y - v.cy) * v.scale];
  }
  toWorld(sx, sy) {
    const v = this.view;
    return [v.cx + (sx - this.W / 2) / v.scale, v.cy - (sy - this.H / 2) / v.scale];
  }
  gridSteps() {
    const { step, mant } = niceStep(90 / this.view.scale);
    return { major: step, minor: step / (mant === 2 ? 4 : 5) };
  }
  snap(p) {
    if (!this.app.state.snap) return p;
    const { minor } = this.gridSteps();
    return [Math.round(p[0] / minor) * minor, Math.round(p[1] / minor) * minor];
  }
  coordDecimals() {
    return Math.max(0, Math.min(10, Math.ceil(Math.log10(this.view.scale)) ));
  }
  fmtPoint(p) {
    const d = this.coordDecimals();
    const f = (v) => (Math.abs(v) < 0.5 * Math.pow(10, -d) ? 0 : v).toFixed(d);
    return `(${f(p[0])}, ${f(p[1])})`;
  }

  resize() {
    const r = this.canvas.getBoundingClientRect();
    this.dpr = window.devicePixelRatio || 1;
    this.W = Math.max(1, r.width); this.H = Math.max(1, r.height);
    this.canvas.width = Math.round(this.W * this.dpr);
    this.canvas.height = Math.round(this.H * this.dpr);
    this.fieldCache = null;
    this.dirty = true;
  }

  fitTo(pts, fill = 0.55) {
    if (!pts.length) return;
    let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
    for (const [x, y] of pts) {
      xmin = Math.min(xmin, x); xmax = Math.max(xmax, x);
      ymin = Math.min(ymin, y); ymax = Math.max(ymax, y);
    }
    const w = Math.max(xmax - xmin, 1e-9), h = Math.max(ymax - ymin, 1e-9);
    this.view.cx = (xmin + xmax) / 2;
    this.view.cy = (ymin + ymax) / 2;
    this.view.scale = Math.min(this.W * fill / w, this.H * fill / h);
    this.fieldCache = null;
    this.dirty = true;
  }

  // field = {sol, j, u, umax, range, nodal, amp, levels, showFill, dynamic, version} or null.
  // A static field is one mode u times amp (the image is computed once and faded);
  // a dynamic field (phi^4 evolution) changes shape and is re-rasterised per version.
  setField(field) {
    if (!field || !this.field || field.sol !== this.field.sol || field.j !== this.field.j ||
        !!field.dynamic !== !!this.field.dynamic) this.fieldCache = null;
    this.field = field;
    this.dirty = true;
  }

  // recon = {boundaries: [[[x, y], ...], ...], points: [[x, y], ...], radii: [...]} or null
  setRecon(recon) {
    this.recon = recon;
    this.dirty = true;
  }

  // ------------------------------------------------------------------ events
  _local(e) {
    const r = this.canvas.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }

  _hitTest(s) {
    if (this.editor) return this.editor.hitTest(s);
    if (this.app.state.mode !== 'polygon') return null;
    // the polygon (loop 0) and its holes (loops 1, 2, ...)
    const loops = this._loops();
    let best = null, bestD = VERTEX_HIT_PX;
    loops.forEach((L, l) => L.forEach((p, i) => {
      const q = this.toScreen(p[0], p[1]);
      const d = Math.hypot(q[0] - s[0], q[1] - s[1]);
      if (d < bestD) { bestD = d; best = { type: 'vertex', loop: l, index: i }; }
    }));
    if (best) return best;
    bestD = EDGE_HIT_PX;
    loops.forEach((L, l) => {
      const n = L.length, ne = l > 0 || n >= 3 ? n : n - 1;
      for (let i = 0; i < ne; i++) {
        const a = this.toScreen(...L[i]), b = this.toScreen(...L[(i + 1) % n]);
        const c = closestOnSegment(s, a, b);
        const d = Math.hypot(c.point[0] - s[0], c.point[1] - s[1]);
        if (d < bestD && c.s > 0.02 && c.s < 0.98) {
          bestD = d;
          best = { type: 'edge', loop: l, index: i, point: this.toWorld(c.point[0], c.point[1]) };
        }
      }
    });
    return best;
  }

  _loops() { return this.app.polyLoops(); }
  _copyLoops() { return this._loops().map((L) => L.map((p) => [...p])); }

  // Double-click inside the polygon: a triangular hole there (equilateral, pointing up),
  // of circumradius a tenth of the polygon's size, or half the room to the nearest edge if
  // that is less. It is then edited like the polygon.
  _addTriangleHole(s) {
    const app = this.app, loops = this._copyLoops(), P = loops[0];
    const w = this.toWorld(...s);
    let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
    for (const [x, y] of P) { xmin = Math.min(xmin, x); xmax = Math.max(xmax, x); ymin = Math.min(ymin, y); ymax = Math.max(ymax, y); }
    let room = Infinity;
    for (const L of loops) {
      for (let i = 0; i < L.length; i++) {
        const q = closestOnSegment(w, L[i], L[(i + 1) % L.length]).point;
        room = Math.min(room, Math.hypot(q[0] - w[0], q[1] - w[1]));
      }
    }
    const r = Math.min(0.1 * Math.max(xmax - xmin, ymax - ymin), 0.5 * room);
    if (!(r * this.view.scale >= 3)) { app.toast('Too close to the boundary for a hole there.'); return; }
    const tri = [90, 210, 330].map((deg) => [w[0] + r * Math.cos(deg * Math.PI / 180), w[1] + r * Math.sin(deg * Math.PI / 180)]);
    loops.push(tri);
    if (!polygonWithHolesOk(loops)) { app.toast('No room for a hole there.'); return; }
    app.pushUndo();
    app.setPolygonLoops(loops);
    app.hideToast();                    // e.g. the first click's "no way to add that vertex"
  }

  // is the world point w inside the drum (the polygon minus its holes)?
  _insidePolygon(w) {
    const loops = this._loops();
    if (loops[0].length < 3 || !pointInPolygon(w, loops[0])) return false;
    return !loops.slice(1).some((H) => pointInPolygon(w, H));
  }

  _editable() { return !this.app.state.locked && !this.app.state.busy; }

  _bindEvents() {
    const c = this.canvas;
    c.addEventListener('contextmenu', (e) => e.preventDefault());
    c.addEventListener('pointerdown', (e) => this._onDown(e));
    c.addEventListener('pointermove', (e) => this._onMove(e));
    c.addEventListener('pointerup', (e) => this._onUp(e));
    c.addEventListener('pointercancel', () => { this.drag = null; this.dirty = true; });
    c.addEventListener('pointerleave', () => { if (!this.drag) { this.mouseS = null; this.hover = null; this.dirty = true; } });
    c.addEventListener('wheel', (e) => this._onWheel(e), { passive: false });
    c.addEventListener('dblclick', (e) => this._onDblClick(e));
  }

  _onDown(e) {
    const s = this._local(e);
    this.canvas.setPointerCapture(e.pointerId);
    const base = { startS: s, startView: { ...this.view }, button: e.button, moved: false };
    if (e.button === 0 && this._editable() && this.editor) {
      const d = this.editor.onDown(s, e);
      if (d) { this.drag = { ...base, ...d, editor: true }; return; }
    } else if (e.button === 0 && this._editable()) {
      const hit = this._hitTest(s);
      if (hit && (hit.type === 'vertex' || hit.type === 'edge')) {
        // Shift: move the hole (on the polygon itself: everything)
        const type = e.shiftKey && this.app.state.pts.length >= 3 ? 'loop-move' : hit.type;
        this.drag = { ...base, type, index: hit.index, loop: hit.loop, hit,
          orig: this._copyLoops(), startW: this.toWorld(...s), invalid: false };
        return;
      }
    }
    this.drag = { ...base, type: e.button === 0 ? 'maybe-click' : 'pan' };
  }

  _onMove(e) {
    const s = this._local(e);
    this.mouseS = s;
    const d = this.drag;
    if (!d) {
      this.hover = this._editable() ? this._hitTest(s) : null;
      this.canvas.style.cursor = this._cursor();
      this.dirty = true;
      return;
    }
    const dist = Math.hypot(s[0] - d.startS[0], s[1] - d.startS[1]);
    if (dist > CLICK_SLOP_PX) d.moved = true;

    if (d.editor) {
      this.editor.onMove(d, s, e);
      this.canvas.style.cursor = 'grabbing';
      this.dirty = true;
      return;
    }

    if (d.type === 'maybe-click' && d.moved) d.type = 'pan';

    if (d.type === 'pan') {
      this.view.cx = d.startView.cx - (s[0] - d.startS[0]) / this.view.scale;
      this.view.cy = d.startView.cy + (s[1] - d.startS[1]) / this.view.scale;
      this.canvas.style.cursor = 'grabbing';
      this.dirty = true;
      return;
    }

    if ((d.type === 'vertex' || d.type === 'edge' || d.type === 'loop-move') && d.moved) {
      if (!d.undoPushed) { this.app.pushUndo(); d.undoPushed = true; }
      const w = this.toWorld(...s);
      const loops = d.orig.map((L) => L.map((p) => [...p]));
      const O = d.orig[d.loop], cand = loops[d.loop];
      const n = cand.length;
      if (d.type === 'vertex') {
        cand[d.index] = this.snap(w);
        d.ghost = cand[d.index];
      } else {
        const i = d.index, j = (d.index + 1) % n;
        let off = [w[0] - d.startW[0], w[1] - d.startW[1]];
        const a = this.snap([O[i][0] + off[0], O[i][1] + off[1]]);
        off = [a[0] - O[i][0], a[1] - O[i][1]];
        if (d.type === 'edge') {
          cand[i] = [O[i][0] + off[0], O[i][1] + off[1]];
          cand[j] = [O[j][0] + off[0], O[j][1] + off[1]];
          d.ghostEdge = [cand[i], cand[j]];
        } else {                                 // move the hole, or all loops
          for (const l of (d.loop === 0 ? loops.map((_, k) => k) : [d.loop])) {
            loops[l] = d.orig[l].map((p) => [p[0] + off[0], p[1] + off[1]]);
          }
        }
      }
      if (polygonWithHolesOk(loops)) {
        d.invalid = false;
        this.app.setPolygonLoops(loops);
      } else {
        d.invalid = true;
      }
      this.canvas.style.cursor = 'grabbing';
      this.dirty = true;
    }
  }

  _cursor() {
    if (!this._editable()) return 'default';
    if (this.editor) return this.editor.cursor(this.hover);
    return this.hover ? (this.hover.type === 'vertex' ? 'grab' : 'pointer') : 'crosshair';
  }

  _onUp(e) {
    const d = this.drag;
    this.drag = null;
    if (!d) return;
    const s = this._local(e);
    const app = this.app;
    if (d.editor) {
      this.editor.onUp(d, s, e);
      this.hover = this._editable() ? this._hitTest(s) : null;
      this.canvas.style.cursor = this._cursor();
      this.dirty = true;
      return;
    }
    const isClick = !d.moved && d.button === 0 && this._editable() &&
                    (d.type === 'maybe-click' || d.type === 'edge' || d.type === 'vertex');
    if (isClick && this.editor) {
      this.editor.onEmptyClick(s);
    } else if (isClick && app.state.mode === 'polygon') {
      {
        const hit = this._hitTest(s);
        // remembered for a double-click: the drum before this click, and whether the click
        // was inside it, away from its edges
        this._clicks = (this._clicks || []).filter((c) => performance.now() - c.t < 2000).slice(-3);
        this._clicks.push({ t: performance.now(), s, before: this._copyLoops(), undoLen: app.state.undo.length,
                            inside: !hit && this._insidePolygon(this.toWorld(...s)) });
        let changed = false;
        if (hit && hit.type === 'vertex') {
          // clicking a vertex does nothing
        } else if (hit && hit.type === 'edge') {
          const loops = this._copyLoops(), L = loops[hit.loop];
          L.splice(hit.index + 1, 0, this.snap(hit.point));
          if (polygonWithHolesOk(loops)) { app.pushUndo(); app.setPolygonLoops(loops); changed = true; }
          else app.toast('A vertex there would make the boundary cross itself.');
        } else if (!hit) {
          const q = this.snap(this.toWorld(...s));
          const holes = app.state.polyHoles;
          const cand = insertVertex(app.state.pts, q, holes.length ? (c) => polygonWithHolesOk([c, ...holes]) : isSimple);
          if (cand) { app.pushUndo(); app.setPolygon(cand); changed = true; }
          else app.toast('No way to add that vertex without the boundary crossing itself (or a hole).');
        }
      }
    } else if (d.type === 'pan' && d.button === 2 && !d.moved && this._editable()) {
      const hit = this._hitTest(s);
      if (this.editor) this.editor.onRightClick(s);
      else if (hit && hit.type === 'vertex') app.deleteVertex(hit.index, hit.loop);
      else if (hit && hit.type === 'edge' && hit.loop > 0) app.deleteVertex(0, hit.loop, true);   // the whole hole
    } else if ((d.type === 'vertex' || d.type === 'edge' || d.type === 'loop-move') && d.invalid) {
      app.toast('That move would make the boundary cross itself (or a hole leave the polygon).');
    }
    this.fieldCache = this.fieldCache && this.fieldCache.panning ? null : this.fieldCache;
    this.hover = this._editable() ? this._hitTest(s) : null;
    this.canvas.style.cursor = this._cursor();
    this.dirty = true;
  }

  // a double-click: in freeform mode the editor makes a hole; in polygon mode, a double-click
  // inside the polygon undoes what its two clicks did and makes a triangular hole
  _onDblClick(e) {
    if (!this._editable()) return;
    const s = this._local(e);
    if (this.editor) { this.editor.onDoubleClick(s); return; }
    if (this.app.state.mode !== 'polygon') return;
    // the first click of this double-click: the earliest recent click near this point
    const now = performance.now();
    const near = (this._clicks || []).filter((c) => now - c.t < 1500 && Math.hypot(c.s[0] - s[0], c.s[1] - s[1]) < 12);
    const first = near.length >= 2 ? near[near.length - 2] : near[0];
    if (!first || !first.inside) return;         // e.g. outside the polygon: the clicks stand
    this._clicks = [];
    const app = this.app;
    if (app.state.undo.length > first.undoLen) {
      app.state.undo.length = first.undoLen;     // drop the clicks' undo steps ...
      app.setPolygonLoops(first.before);         // ... and their changes
    }
    this._addTriangleHole(first.s);
    this.hover = this._hitTest(s);
    this.dirty = true;
  }

  _onWheel(e) {
    e.preventDefault();
    const s = this._local(e);
    const dy = e.deltaMode === 1 ? e.deltaY * 33 : e.deltaMode === 2 ? e.deltaY * 400 : e.deltaY;
    const f = Math.exp(-dy * 0.0015);
    const w = this.toWorld(...s);
    this.view.scale = Math.min(1e7, Math.max(1e-4, this.view.scale * f));
    this.view.cx = w[0] - (s[0] - this.W / 2) / this.view.scale;
    this.view.cy = w[1] + (s[1] - this.H / 2) / this.view.scale;
    this.fieldCache = null;
    this.dirty = true;
  }

  // ----------------------------------------------------------------- drawing
  draw() {
    this.dirty = false;
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, this.W, this.H);
    const steps = this.gridSteps();
    this._drawGrid(steps);
    if (this.field) this._drawField();
    this._drawPolygon();
    if (this.recon) this._drawRecon();
    this._drawLabels(steps);
    this._drawOverlay();
  }

  _drawGrid({ major, minor }) {
    const ctx = this.ctx;
    const [x0, y1] = this.toWorld(0, 0);
    const [x1, y0] = this.toWorld(this.W, this.H);
    const sub = Math.round(major / minor);
    const lines = (color, width, pred) => {
      ctx.beginPath();
      for (let k = Math.ceil(x0 / minor); k <= Math.floor(x1 / minor); k++) {
        if (!pred(k)) continue;
        const px = Math.round(this.toScreen(k * minor, 0)[0]) + 0.5;
        ctx.moveTo(px, 0); ctx.lineTo(px, this.H);
      }
      for (let k = Math.ceil(y0 / minor); k <= Math.floor(y1 / minor); k++) {
        if (!pred(k)) continue;
        const py = Math.round(this.toScreen(0, k * minor)[1]) + 0.5;
        ctx.moveTo(0, py); ctx.lineTo(this.W, py);
      }
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
    };
    lines(C.gridMinor, 1, (k) => k % sub !== 0);
    lines(C.gridMajor, 1, (k) => k % sub === 0 && k !== 0);
    // axes
    const [ox, oy] = this.toScreen(0, 0);
    ctx.beginPath();
    if (oy >= 0 && oy <= this.H) { ctx.moveTo(0, Math.round(oy) + 0.5); ctx.lineTo(this.W, Math.round(oy) + 0.5); }
    if (ox >= 0 && ox <= this.W) { ctx.moveTo(Math.round(ox) + 0.5, 0); ctx.lineTo(Math.round(ox) + 0.5, this.H); }
    ctx.strokeStyle = C.axis; ctx.lineWidth = 1.5; ctx.stroke();
  }

  _drawLabels({ major }) {
    const ctx = this.ctx;
    const [x0, y1] = this.toWorld(0, 0);
    const [x1, y0] = this.toWorld(this.W, this.H);
    const [ox, oy] = this.toScreen(0, 0);
    ctx.font = '12px -apple-system, "Segoe UI", system-ui, sans-serif';
    ctx.lineWidth = 3; ctx.strokeStyle = C.halo; ctx.fillStyle = C.muted;
    ctx.lineJoin = 'round';
    const lab = (t, x, y) => { ctx.strokeText(t, x, y); ctx.fillText(t, x, y); };
    // x labels below the x-axis (clamped to the window)
    const ly = Math.min(this.H - 6, Math.max(16, oy + 16));
    ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
    for (let k = Math.ceil(x0 / major); k <= Math.floor(x1 / major); k++) {
      if (k === 0) continue;
      const px = this.toScreen(k * major, 0)[0];
      if (px < 12 || px > this.W - 12) continue;
      lab(formatTick(k * major, major), px, ly);
    }
    // y labels left of the y-axis
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    let maxw = 0;
    for (let k = Math.ceil(y0 / major); k <= Math.floor(y1 / major); k++) {
      if (k !== 0) maxw = Math.max(maxw, ctx.measureText(formatTick(k * major, major)).width);
    }
    const lx = Math.min(this.W - 6, Math.max(maxw + 6, ox - 6));
    for (let k = Math.ceil(y0 / major); k <= Math.floor(y1 / major); k++) {
      if (k === 0) continue;
      const py = this.toScreen(0, k * major)[1];
      if (py < 10 || py > this.H - 10) continue;
      lab(formatTick(k * major, major), lx, py);
    }
    if (ox > 0 && ox < this.W && oy > 0 && oy < this.H) {
      ctx.textAlign = 'right'; ctx.textBaseline = 'alphabetic';
      lab('0', ox - 5, oy + 16);
    }
  }

  _ensureFieldImage() {
    const f = this.field;
    const v = this.view;
    const Wd = this.canvas.width, Hd = this.canvas.height;
    const panning = this.drag && this.drag.type === 'pan';
    const c = this.fieldCache;
    if (c && c.sol === f.sol && c.j === f.j && c.Wd === Wd && c.Hd === Hd && c.scale === v.scale &&
        (!f.dynamic || c.version === f.version)) {
      if (c.cx === v.cx && c.cy === v.cy) return c;
      if (panning) { c.panning = true; return c; }   // reuse, shifted, while dragging
    }
    // a dynamic field is redrawn every frame, at reduced resolution
    const res = f.dynamic ? 0.5 : 1;
    const Wr = Math.max(1, Math.round(Wd * res)), Hr = Math.max(1, Math.round(Hd * res));
    const k = this.dpr * res, W = this.W, H = this.H;
    const toPx = (x, y) => [(W / 2 + (x - v.cx) * v.scale) * k, (H / 2 - (y - v.cy) * v.scale) * k];
    const img = rasterize(f.sol, f.u, f.umax, toPx, Wr, Hr, f.dynamic ? 'alpha' : 'pair');
    const mk = (im) => {
      if (!im) return null;
      const cv = document.createElement('canvas');
      cv.width = Wr; cv.height = Hr;
      cv.getContext('2d').putImageData(im, 0, 0);
      return cv;
    };
    this.fieldCache = { sol: f.sol, j: f.j, Wd, Hd, scale: v.scale, cx: v.cx, cy: v.cy, version: f.version,
                        pos: mk(img.pos), neg: mk(img.neg), panning: false };
    return this.fieldCache;
  }

  _drawField() {
    const f = this.field;
    const ctx = this.ctx;
    if (f.showFill) {
      const c = this._ensureFieldImage();
      const a = Math.min(1, Math.abs(f.amp)) * 0.92;
      if (a > 0.002) {
        const dx = (c.cx - this.view.cx) * this.view.scale * this.dpr;
        const dy = -(c.cy - this.view.cy) * this.view.scale * this.dpr;
        ctx.save();
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.globalAlpha = a;
        ctx.imageSmoothingEnabled = true;
        ctx.drawImage(f.amp >= 0 || !c.neg ? c.pos : c.neg, dx, dy, c.Wd, c.Hd);
        ctx.restore();
      }
    }
    // level curves of the displayed field amp*u at fixed values +-umax*k/(L+1)
    const L = f.levels;
    const strokeSegs = (segs, color, width) => {
      if (!segs.length) return;
      ctx.beginPath();
      for (let i = 0; i < segs.length; i += 4) {
        const a = this.toScreen(segs[i], segs[i + 1]);
        const b = this.toScreen(segs[i + 2], segs[i + 3]);
        ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]);
      }
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
    };
    if (L > 0 && Math.abs(f.amp) > 1e-6) {
      for (let k = 1; k <= L; k++) {
        const cDisp = f.umax * k / (L + 1);
        for (const sgn of [1, -1]) {
          const cu = sgn * cDisp / f.amp;
          if (Math.abs(cu) >= f.umax) continue;
          const segs = contour(f.sol, f.u, f.range, cu);
          strokeSegs(segs, sgn > 0 ? POS_LEVEL_CSS : NEG_LEVEL_CSS, 1);
        }
      }
    }
    strokeSegs(f.nodal, NODAL_CSS, 1.3);
  }

  _drawRecon() {
    const ctx = this.ctx;
    const r = this.recon;
    ctx.save();
    if (r.showDisks && r.radii) {
      ctx.beginPath();
      r.points.forEach((p, i) => {
        const q = this.toScreen(p[0], p[1]);
        ctx.moveTo(q[0] + r.radii[i] * this.view.scale, q[1]);
        ctx.arc(q[0], q[1], r.radii[i] * this.view.scale, 0, 2 * Math.PI);
      });
      ctx.strokeStyle = rgba(C.gold, 0.28); ctx.lineWidth = 1; ctx.stroke();
    }
    for (const B of r.boundaries) {
      ctx.beginPath();
      B.forEach((p, i) => { const q = this.toScreen(p[0], p[1]); if (i) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); });
      ctx.closePath();
      ctx.setLineDash([7, 5]);
      ctx.strokeStyle = C.gold; ctx.lineWidth = 2.2; ctx.stroke();
      ctx.setLineDash([]);
    }
    if (r.showPoints) {
      r.points.forEach((p, i) => {
        const q = this.toScreen(p[0], p[1]);
        this._dot(q, 2.8, C.gold, C.bg, 1);
        if (r.uncertain && r.uncertain[i]) this._dot(q, 5.5, null, C.pink, 1.4);   // poorly determined
      });
    }
    if (r.fit) {                               // best-fit polygon: dotted violet, hollow vertices
      ctx.beginPath();
      r.fit.forEach((p, i) => { const q = this.toScreen(p[0], p[1]); if (i) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); });
      ctx.closePath();
      ctx.setLineDash([2, 4]); ctx.lineCap = 'round';
      ctx.strokeStyle = C.violet; ctx.lineWidth = 2.6; ctx.stroke();
      ctx.setLineDash([]); ctx.lineCap = 'butt';
      for (const p of r.fit) this._dot(this.toScreen(p[0], p[1]), 4.2, C.bg, C.violet);
    }
    ctx.restore();
  }

  // closed polylines (a drum that is not edited here), white once the modes are computed
  _drawLoops(loops, locked) {
    if (!loops || !loops.length) return;
    const ctx = this.ctx;
    ctx.beginPath();
    for (const L of loops) {
      L.forEach((p, i) => { const q = this.toScreen(p[0], p[1]); if (i) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); });
      ctx.closePath();
    }
    if (!locked) { ctx.fillStyle = rgba(C.aqua, 0.07); ctx.fill('evenodd'); }
    ctx.lineJoin = 'round';
    ctx.strokeStyle = locked ? C.white : C.aqua;
    ctx.lineWidth = locked ? 2.4 : 2;
    ctx.stroke();
  }

  _drawPolygon() {
    const st = this.app.state;
    if (st.mode === 'freeform' && this.editor) { this.editor.drawShape(this.ctx, st.locked); return; }
    if (st.mode !== 'polygon') { this._drawLoops(this.app.displayLoops(), st.locked); return; }
    const ctx = this.ctx;
    const loops = this._loops(), pts = loops[0];
    const n = pts.length;
    if (!n) return;
    const locked = this.app.state.locked;
    ctx.beginPath();
    loops.forEach((L, l) => {
      L.forEach((p, i) => {
        const q = this.toScreen(p[0], p[1]);
        if (i === 0) ctx.moveTo(q[0], q[1]); else ctx.lineTo(q[0], q[1]);
      });
      if (l > 0 || n >= 3) ctx.closePath();
    });
    if (n >= 3 && !locked) { ctx.fillStyle = rgba(C.aqua, 0.07); ctx.fill('evenodd'); }
    ctx.lineJoin = 'round';
    ctx.strokeStyle = locked ? C.white : C.aqua;
    ctx.lineWidth = locked ? 2.4 : 2;
    ctx.stroke();
  }

  _drawOverlay() {
    const ctx = this.ctx;
    const app = this.app;
    const pts = app.state.pts;
    const editable = this._editable();
    const d = this.drag;

    if (editable && this.editor) {
      this.editor.drawOverlay(ctx);
    } else if (editable && app.state.mode === 'polygon') {
      const loops = this._loops();
      // highlighted edge
      if (this.hover && this.hover.type === 'edge' && !d && loops[this.hover.loop] && loops[this.hover.loop].length > this.hover.index) {
        const L = loops[this.hover.loop], n = L.length;
        const a = this.toScreen(...L[this.hover.index]);
        const b = this.toScreen(...L[(this.hover.index + 1) % n]);
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]);
        ctx.strokeStyle = rgba(C.aqua, 0.35); ctx.lineWidth = 7; ctx.lineCap = 'round'; ctx.stroke();
        ctx.lineCap = 'butt';
        const q = this.toScreen(...this.snap(this.hover.point));
        this._dot(q, 4, C.bg, C.aqua);
      }
      // preview of where a click would add a vertex
      if (!this.hover && !d && this.mouseS && pts.length >= 1) {
        const q = this.snap(this.toWorld(...this.mouseS));
        const holes = loops.slice(1);
        const cand = insertVertex(pts, q, holes.length ? (c) => polygonWithHolesOk([c, ...holes]) : isSimple);
        const qs = this.toScreen(...q);
        if (cand) {
          const i = cand.findIndex((p) => p === q);
          const m = cand.length;
          ctx.setLineDash([5, 5]);
          ctx.beginPath();
          const prev = this.toScreen(...cand[(i - 1 + m) % m]);
          ctx.moveTo(prev[0], prev[1]); ctx.lineTo(qs[0], qs[1]);
          if (m >= 3) { const next = this.toScreen(...cand[(i + 1) % m]); ctx.lineTo(next[0], next[1]); }
          ctx.strokeStyle = rgba(C.aqua, 0.6); ctx.lineWidth = 1.5; ctx.stroke();
          ctx.setLineDash([]);
          this._dot(qs, 3.5, rgba(C.aqua, 0.5), null);
        } else {
          this._dot(qs, 6, null, C.pink);
        }
      }
      // vertices
      loops.forEach((L, l) => L.forEach((p, i) => {
        const q = this.toScreen(p[0], p[1]);
        const hot = (this.hover && this.hover.type === 'vertex' && this.hover.loop === l && this.hover.index === i && !d) ||
                    (d && d.type === 'vertex' && d.loop === l && d.index === i);
        this._dot(q, hot ? 6.5 : 5, C.bg, C.aqua, 2);
      }));
      // rejected drag position
      if (d && d.invalid) {
        if (d.type === 'vertex' && d.ghost) this._dot(this.toScreen(...d.ghost), 6, rgba(C.pink, 0.25), C.pink, 2);
        if (d.type === 'edge' && d.ghostEdge) {
          const a = this.toScreen(...d.ghostEdge[0]), b = this.toScreen(...d.ghostEdge[1]);
          ctx.setLineDash([4, 4]);
          ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]);
          ctx.strokeStyle = C.pink; ctx.lineWidth = 2; ctx.stroke();
          ctx.setLineDash([]);
        }
      }
    }

    // coordinates of the hovered/dragged vertex, or of the cursor
    let label = null, at = null;
    if (this.editor) {
      const L = editable ? this.editor.label() : null;
      if (L) { label = L.text; at = L.at; }
    } else if (app.state.mode !== 'polygon') {
      // nothing to label
    } else if (editable && d && d.type === 'vertex' && !d.invalid) {
      const p = (this._loops()[d.loop] || [])[d.index];
      if (p) { label = this.fmtPoint(p); at = this.toScreen(...p); }
    } else if (editable && this.hover && this.hover.type === 'vertex' && !d) {
      const p = (this._loops()[this.hover.loop] || [])[this.hover.index];
      if (p) { label = this.fmtPoint(p); at = this.toScreen(...p); }
    }
    if (label) {
      ctx.font = '12px -apple-system, "Segoe UI", system-ui, sans-serif';
      ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
      ctx.lineWidth = 3; ctx.strokeStyle = C.halo; ctx.fillStyle = C.text;
      ctx.strokeText(label, at[0] + 9, at[1] - 7); ctx.fillText(label, at[0] + 9, at[1] - 7);
    }
    if (this.mouseS) {
      const t = this.fmtPoint(this.toWorld(...this.mouseS));
      ctx.font = '12px ui-monospace, "Cascadia Mono", Consolas, monospace';
      ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
      ctx.lineWidth = 3; ctx.strokeStyle = C.halo; ctx.fillStyle = C.muted;
      ctx.strokeText(t, 12, this.H - 8); ctx.fillText(t, 12, this.H - 8);
    }
  }

  _dot(q, r, fill, stroke, width = 1.5) {
    const ctx = this.ctx;
    ctx.beginPath();
    ctx.arc(q[0], q[1], r, 0, 2 * Math.PI);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
  }
}
