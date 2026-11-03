// Freeform drums: closed curves through handles that the user drags, with holes.
//
// A drum is a list of loops, the outer boundary first and then the holes. Each loop is
// {pts: [[x, y], ...], corner: [bool, ...]}: the curve passes through every handle; at a
// smooth handle it turns smoothly, at a corner it may turn sharply.
//
// The curve between two handles A, B is a blend of two circular arcs from A to B: the
// circle through (the handle before A, A, B) and the circle through (A, B, the handle after
// B), weighted by a smoothstep from the first to the second. The curve therefore leaves A
// along the first circle and arrives at B along the second, so neighbouring pieces join
// with the same tangent and curvature; and handles on a common circle give exactly that
// circle (4 handles make an exact disk). Next to a corner only the circle on the other
// side is used, and between two corners the curve is a straight segment, so all-corner
// loops are polygons.

import { C, rgba } from './theme.js';
import { closestOnSegment, pointInPolygon, signedArea } from './geometry.js';

const HANDLE_HIT_PX = 9;
const CURVE_HIT_PX = 7;
const SLOP_PX = 4;
const DOUBLE_MS = 380;           // double-click: second press within this time ...
const DOUBLE_PX = 8;             // ... and this distance of the first click

// ---------------------------------------------------------------- the curve
// Tangent at B of the circle through A, B, C, pointing from A towards C. Inversion about
// B maps the circle to the line through A' = (A - B)/|A - B|^2 and C' = (C - B)/|C - B|^2,
// which is parallel to the tangent at B; for collinear points it is the line itself.
function circleTangent(A, B, Cp) {
  const ax = A[0] - B[0], ay = A[1] - B[1], cx = Cp[0] - B[0], cy = Cp[1] - B[1];
  const la = ax * ax + ay * ay, lc = cx * cx + cy * cy;
  let tx, ty;
  if (la > 0 && lc > 0) { tx = cx / lc - ax / la; ty = cy / lc - ay / la; }
  else { tx = Cp[0] - A[0]; ty = Cp[1] - A[1]; }
  const l = Math.hypot(tx, ty);
  return l > 0 ? [tx / l, ty / l] : [1, 0];
}

// Total turning angle of the circular arc from A to B that leaves A in direction t.
function arcAngle(A, B, t) {
  let h = Math.atan2(B[1] - A[1], B[0] - A[0]) - Math.atan2(t[1], t[0]);
  h -= 2 * Math.PI * Math.round(h / (2 * Math.PI));            // in [-pi, pi]
  h = Math.max(-0.95 * Math.PI, Math.min(0.95 * Math.PI, h));   // no (almost) full circles
  return 2 * h;
}

// The point at fraction s of the arc from A to B with turning angle phi:
// A + (B - A) (e^{i s phi} - 1) / (e^{i phi} - 1), written so that phi -> 0 is a segment.
function arcPoint(A, B, phi, s) {
  const dx = B[0] - A[0], dy = B[1] - A[1];
  if (Math.abs(phi) < 1e-9) return [A[0] + s * dx, A[1] + s * dy];
  const m = Math.sin(s * phi / 2) / Math.sin(phi / 2), a = (s - 1) * phi / 2;
  const c = Math.cos(a) * m, si = Math.sin(a) * m;
  return [A[0] + dx * c - dy * si, A[1] + dx * si + dy * c];
}

// The piece of the loop from handle i to handle i + 1.
export function segmentDef(loop, i) {
  const P = loop.pts, K = loop.corner, n = P.length;
  const a = P[i], b = P[(i + 1) % n];
  const ca = K[i], cb = K[(i + 1) % n];
  if (ca && cb) return { a, b, straight: true };
  const p = P[(i - 1 + n) % n], q = P[(i + 2) % n];
  const phi1 = ca ? null : arcAngle(a, b, circleTangent(p, a, b));   // the circle at a
  const phi2 = cb ? null : arcAngle(a, b, circleTangent(q, a, b));   // the circle at b
  return { a, b, straight: false, phi1: phi1 ?? phi2, phi2: phi2 ?? phi1 };
}

export function segmentPoint(def, s) {
  const { a, b } = def;
  if (def.straight) return [a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])];
  const p1 = arcPoint(a, b, def.phi1, s);
  if (def.phi1 === def.phi2) return p1;
  const p2 = arcPoint(a, b, def.phi2, s);
  const w = s * s * (3 - 2 * s);
  return [p1[0] + w * (p2[0] - p1[0]), p1[1] + w * (p2[1] - p1[1])];
}

// The loop as a closed polyline (no repeated first point): points at about the given
// spacing along curved pieces (at least minPer, at most maxPer per piece), only the end
// points for straight pieces. Also returns, per point, whether it is a corner handle,
// and the piece and parameter it comes from.
export function sampleLoop(loop, spacing, minPer = 4, maxPer = 400) {
  const n = loop.pts.length;
  const pts = [], corner = [], seg = [], par = [];
  for (let i = 0; i < n; i++) {
    const def = segmentDef(loop, i);
    let m = 1;
    if (!def.straight) {
      let L = 0, prev = def.a;
      for (let k = 1; k <= 8; k++) {
        const q = segmentPoint(def, k / 8);
        L += Math.hypot(q[0] - prev[0], q[1] - prev[1]);
        prev = q;
      }
      m = Math.max(minPer, Math.min(maxPer, Math.ceil(L / spacing)));
    }
    for (let k = 0; k < m; k++) {
      pts.push(k === 0 ? [def.a[0], def.a[1]] : segmentPoint(def, k / m));
      corner.push(k === 0 && !!loop.corner[i]);
      seg.push(i);
      par.push(k / m);
    }
  }
  return { pts, corner, seg, par };
}

function chordLength(loop) {
  const P = loop.pts;
  let L = 0;
  for (let i = 0; i < P.length; i++) {
    const a = P[i], b = P[(i + 1) % P.length];
    L += Math.hypot(b[0] - a[0], b[1] - a[1]);
  }
  return L;
}

// Fine polyline of a loop, for drawing, hit tests and the solver (~1500 points).
export function fineLoop(loop) {
  return sampleLoop(loop, 1.15 * chordLength(loop) / 1500, 6, 400);
}

// The drum as sent to the solver: {loops: [[[x, y], ...], ...], corners: [[0/1, ...], ...]}.
export function domainSpec(loops) {
  const out = { loops: [], corners: [] };
  for (const L of loops) {
    const s = fineLoop(L);
    out.loops.push(s.pts);
    out.corners.push(s.corner.map((c) => (c ? 1 : 0)));
  }
  return out;
}

export function cloneLoops(loops) {
  return loops.map((L) => ({ pts: L.pts.map((p) => [p[0], p[1]]), corner: [...L.corner] }));
}

// handles on a circle (smooth): an exact circle
export function circleLoop(cx, cy, r, n = 4, start = 0) {
  const pts = [];
  for (let k = 0; k < n; k++) {
    const t = start + 2 * Math.PI * k / n;
    pts.push([cx + r * Math.cos(t), cy + r * Math.sin(t)]);
  }
  return { pts, corner: pts.map(() => false) };
}

export const FREEFORM_PRESETS = {
  disk: () => [circleLoop(0, 0, 1)],
  ellipse: () => {
    const pts = [];
    for (let k = 0; k < 8; k++) { const t = k * Math.PI / 4; pts.push([2 * Math.cos(t), Math.sin(t)]); }
    return [{ pts, corner: pts.map(() => false) }];
  },
  annulus: () => [circleLoop(0, 0, 1), circleLoop(0, 0, 0.45)],
  stadium: () => [{ pts: [[-1, -1], [1, -1], [2, 0], [1, 1], [-1, 1], [-2, 0]],
                    corner: [true, true, false, true, true, false] }],
  halfdisk: () => [{ pts: [[1, 0], [0, 1], [-1, 0]], corner: [true, false, true] }],
  holes: () => [circleLoop(0, 0, 1.4), circleLoop(-0.55, 0.3, 0.32), circleLoop(0.55, -0.3, 0.32)],
};

// ------------------------------------------------------------- validity
function segsCross(a, b, c, d) {
  const o = (p, q, r) => (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
  const d1 = o(c, d, a), d2 = o(c, d, b), d3 = o(a, b, c), d4 = o(a, b, d);
  return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
}

// Does any edge of the closed polylines cross another (adjacent edges excepted)?
function polylinesCross(polys) {
  const E = [];
  polys.forEach((P, l) => {
    for (let i = 0; i < P.length; i++) {
      const a = P[i], b = P[(i + 1) % P.length];
      E.push({ a, b, l, i, n: P.length,
               x0: Math.min(a[0], b[0]), x1: Math.max(a[0], b[0]), y0: Math.min(a[1], b[1]), y1: Math.max(a[1], b[1]) });
    }
  });
  E.sort((p, q) => p.x0 - q.x0);
  for (let s = 0; s < E.length; s++) {
    const e = E[s];
    for (let t = s + 1; t < E.length && E[t].x0 <= e.x1; t++) {
      const f = E[t];
      if (f.y0 > e.y1 || f.y1 < e.y0) continue;
      if (e.l === f.l) {
        const g = Math.abs(e.i - f.i);
        if (g <= 1 || g === e.n - 1) continue;
      }
      if (segsCross(e.a, e.b, f.a, f.b)) return true;
    }
  }
  return false;
}

// null if the loops make a valid drum, otherwise the reason.
export function validateLoops(loops) {
  if (!loops.length) return 'the drum has no boundary';
  let scale = 0;
  for (const p of loops[0].pts) scale = Math.max(scale, Math.abs(p[0]), Math.abs(p[1]));
  scale = scale || 1;
  for (const L of loops) {
    if (L.pts.length < 3) return 'a boundary needs at least 3 points';
    for (let i = 0; i < L.pts.length; i++) {
      const a = L.pts[i], b = L.pts[(i + 1) % L.pts.length];
      if (Math.hypot(b[0] - a[0], b[1] - a[1]) < 1e-6 * scale) return 'two neighbouring points coincide';
    }
  }
  const polys = loops.map((L) => sampleLoop(L, Infinity, 10, 10).pts);
  if (polylinesCross(polys)) return 'that would make the boundary cross itself (or a hole cross the boundary)';
  for (let k = 1; k < polys.length; k++) {
    if (!pointInPolygon(polys[k][0], polys[0])) return 'holes must lie inside the drum';
    for (let j = 1; j < polys.length; j++) {
      if (j !== k && pointInPolygon(polys[k][0], polys[j])) return 'holes must not lie inside one another';
    }
  }
  let area = Math.abs(signedArea(polys[0]));
  for (let k = 1; k < polys.length; k++) area -= Math.abs(signedArea(polys[k]));
  if (!(area > 1e-9 * scale * scale)) return 'the drum has zero area';
  return null;
}

// area and perimeter of a valid drum (from the fine polylines)
export function measureLoops(loops) {
  let area = 0, perim = 0;
  loops.forEach((L, k) => {
    const P = fineLoop(L).pts;
    area += (k === 0 ? 1 : -1) * Math.abs(signedArea(P));
    for (let i = 0; i < P.length; i++) {
      const a = P[i], b = P[(i + 1) % P.length];
      perim += Math.hypot(b[0] - a[0], b[1] - a[1]);
    }
  });
  return { area, perim };
}

// ---------------------------------------------------------------- editor
// Mouse editing of a freeform drum on the 2D plane (view2d.js calls these):
//   drag a handle            move it
//   drag the curve           a smooth handle appears there and follows the mouse
//   click the curve          add a corner there
//   click a handle           toggle it between smooth and corner
//   right-click a handle     delete it (a hole goes when it has fewer than 3)
//   right-click a hole       delete the hole
//   Shift + drag             move a hole (or, on the outer boundary, the whole drum)
//   double-click and hold    inside the drum: a hole grows until released (moving the
//                            mouse while holding sets its radius)
export class FreeformEditor {
  constructor(plane, app) {
    this.plane = plane;
    this.app = app;
    this.cache = null;
    this.lastClick = null;
  }

  get loops() { return this.app.state.ff.loops; }

  // fine polylines of the loops, recomputed when the drum changes
  fine() {
    const v = this.app.state.ffVersion;
    if (!this.cache || this.cache.version !== v) this.cache = { version: v, loops: this.loops.map(fineLoop) };
    return this.cache.loops;
  }

  insideDrum(w) {
    const F = this.fine();
    if (!F.length || !pointInPolygon(w, F[0].pts)) return false;
    for (let k = 1; k < F.length; k++) if (pointInPolygon(w, F[k].pts)) return false;
    return true;
  }

  hitTest(s) {
    const pl = this.plane, loops = this.loops;
    let best = null, bestD = HANDLE_HIT_PX;
    loops.forEach((L, l) => L.pts.forEach((p, i) => {
      const q = pl.toScreen(p[0], p[1]);
      const d = Math.hypot(q[0] - s[0], q[1] - s[1]);
      if (d < bestD) { bestD = d; best = { type: 'handle', loop: l, index: i }; }
    }));
    if (best) return best;
    bestD = CURVE_HIT_PX;
    this.fine().forEach((F, l) => {
      const P = F.pts, n = P.length;
      for (let k = 0; k < n; k++) {
        const a = pl.toScreen(...P[k]), b = pl.toScreen(...P[(k + 1) % n]);
        const c = closestOnSegment(s, a, b);
        const d = Math.hypot(c.point[0] - s[0], c.point[1] - s[1]);
        if (d < bestD) {
          bestD = d;
          const seg = F.seg[k];
          const p1 = F.seg[(k + 1) % n] === seg ? F.par[(k + 1) % n] : 1;
          best = { type: 'curve', loop: l, seg, par: F.par[k] + c.s * (p1 - F.par[k]),
                   point: pl.toWorld(c.point[0], c.point[1]) };
        }
      }
    });
    return best;
  }

  cursor(hover) {
    return hover ? (hover.type === 'handle' ? 'grab' : 'pointer') : 'crosshair';
  }

  // a new handle on the curve where it was hit (on the curve itself, so the drum keeps
  // its shape as closely as possible)
  _insert(loops, hit, corner) {
    const L = loops[hit.loop];
    const def = segmentDef(L, hit.seg);
    const q = segmentPoint(def, hit.par);
    L.pts.splice(hit.seg + 1, 0, q);
    L.corner.splice(hit.seg + 1, 0, corner);
    return hit.seg + 1;
  }

  _commit(loops, msgIfInvalid) {
    const bad = validateLoops(loops);
    if (bad) { if (msgIfInvalid) this.app.toast(msgIfInvalid === true ? `Not allowed: ${bad}.` : msgIfInvalid); return false; }
    this.app.setFreeform(loops);
    return true;
  }

  // pointer down with the left button: returns a drag, or null to let the plane pan
  onDown(s, e) {
    const now = performance.now();
    const hit = this.hitTest(s);
    const w = this.plane.toWorld(...s);
    if (hit && e.shiftKey) {
      return { type: 'ff-move', loop: hit.loop, startW: w, orig: cloneLoops(this.loops) };
    }
    if (hit && hit.type === 'handle') {
      return { type: 'ff-handle', loop: hit.loop, index: hit.index, orig: cloneLoops(this.loops) };
    }
    if (hit && hit.type === 'curve') return { type: 'ff-curve', hit };
    const lc = this.lastClick;
    if (lc && now - lc.t < DOUBLE_MS && Math.hypot(s[0] - lc.s[0], s[1] - lc.s[1]) < DOUBLE_PX) {
      this.lastClick = null;
      if (!this.insideDrum(w)) { this.app.toast('Double-click and hold inside the drum to grow a hole there.'); return null; }
      return { type: 'ff-hole', center: w, t0: now, r: 0, rmax: this._maxRadius(w), follow: false };
    }
    return null;
  }

  // largest radius of a hole at c that keeps clear of every boundary
  _maxRadius(c) {
    let d = Infinity;
    for (const F of this.fine()) {
      const P = F.pts;
      for (let k = 0; k < P.length; k++) {
        const q = closestOnSegment(c, P[k], P[(k + 1) % P.length]).point;
        d = Math.min(d, Math.hypot(q[0] - c[0], q[1] - c[1]));
      }
    }
    return Math.max(0, 0.96 * d - 3 / this.plane.view.scale);
  }

  onMove(d, s, e) {
    const pl = this.plane;
    const w = pl.toWorld(...s);
    if (d.type === 'ff-hole') {
      const rs = Math.hypot(w[0] - d.center[0], w[1] - d.center[1]);
      if (d.moved) d.follow = true;
      if (d.follow) d.r = Math.min(rs, d.rmax);
      return;
    }
    if (!d.moved) return;
    if (d.type === 'ff-curve') {
      // dragging the curve: bend it through a new smooth handle
      const loops = cloneLoops(this.loops);
      const idx = this._insert(loops, d.hit, false);
      this.app.pushUndo();
      d.undoPushed = true;
      this.app.setFreeform(loops);
      Object.assign(d, { type: 'ff-handle', loop: d.hit.loop, index: idx, orig: cloneLoops(loops) });
    }
    if (d.type === 'ff-handle') {
      const loops = cloneLoops(d.orig);
      loops[d.loop].pts[d.index] = pl.snap(w);
      d.ghost = loops[d.loop].pts[d.index];
      this._tryDrag(d, loops);
    } else if (d.type === 'ff-move') {
      const loops = cloneLoops(d.orig);
      let off = [w[0] - d.startW[0], w[1] - d.startW[1]];
      const ref = d.orig[d.loop].pts[0];
      const a = pl.snap([ref[0] + off[0], ref[1] + off[1]]);
      off = [a[0] - ref[0], a[1] - ref[1]];
      const which = d.loop === 0 ? loops.map((_, k) => k) : [d.loop];
      for (const k of which) loops[k].pts = loops[k].pts.map((p) => [p[0] + off[0], p[1] + off[1]]);
      this._tryDrag(d, loops);
    }
  }

  _tryDrag(d, loops) {
    if (validateLoops(loops)) { d.invalid = true; return; }
    d.invalid = false;
    if (!d.undoPushed) { this.app.pushUndo(); d.undoPushed = true; }
    this.app.setFreeform(loops);
  }

  onUp(d, s, e) {
    if (d.type === 'ff-hole') {
      if (d.r * this.plane.view.scale >= 4) {
        const loops = cloneLoops(this.loops);
        loops.push(circleLoop(d.center[0], d.center[1], d.r));
        const bad = validateLoops(loops);
        if (bad) this.app.toast(`No room for a hole there: ${bad}.`);
        else { this.app.pushUndo(); this.app.setFreeform(loops); }
      }
      return;
    }
    if (!d.moved) {
      if (d.type === 'ff-curve') {               // click on the curve: a corner there
        const loops = cloneLoops(this.loops);
        this._insert(loops, d.hit, true);
        const bad = validateLoops(loops);
        if (bad) this.app.toast(`A corner there is not possible: ${bad}.`);
        else { this.app.pushUndo(); this.app.setFreeform(loops); }
      } else if (d.type === 'ff-handle') {       // click on a handle: smooth <-> corner
        const loops = cloneLoops(this.loops);
        const L = loops[d.loop];
        L.corner[d.index] = !L.corner[d.index];
        const bad = validateLoops(loops);
        if (bad) this.app.toast(`Not possible here: ${bad}.`);
        else { this.app.pushUndo(); this.app.setFreeform(loops); }
      }
      return;
    }
    if (d.invalid) this.app.toast('That move would make the boundary cross itself (or a hole leave the drum).');
  }

  // a click on empty space (remembered, for double-click-and-hold)
  onEmptyClick(s) { this.lastClick = { t: performance.now(), s }; }

  onRightClick(s) {
    const hit = this.hitTest(s);
    if (!hit) return;
    const loops = cloneLoops(this.loops);
    const L = loops[hit.loop];
    if (hit.type === 'handle') {
      if (L.pts.length <= 3) {
        if (hit.loop === 0) { this.app.toast('The drum needs at least 3 points.'); return; }
        loops.splice(hit.loop, 1);              // a hole with fewer than 3 points goes
      } else {
        L.pts.splice(hit.index, 1);
        L.corner.splice(hit.index, 1);
      }
    } else if (hit.loop > 0) {
      loops.splice(hit.loop, 1);                 // right-click on a hole's curve
    } else return;
    const bad = validateLoops(loops);
    if (bad) { this.app.toast(`Deleting that point is not possible: ${bad}.`); return; }
    this.app.pushUndo();
    this.app.setFreeform(loops);
  }

  deleteHandle(hover) {
    if (hover && hover.type === 'handle') {
      const pl = this.plane, p = this.loops[hover.loop].pts[hover.index];
      this.onRightClick(pl.toScreen(p[0], p[1]));
    }
  }

  // called every frame while a hole grows
  tick(d, now) {
    if (d.type !== 'ff-hole' || d.follow) return false;
    const t = (now - d.t0) / 1000;
    const px = 4 + 60 * t + 40 * t * t;            // grows faster the longer it is held
    d.r = Math.min(px / this.plane.view.scale, d.rmax);
    return true;
  }

  // ------------------------------------------------------------- drawing
  _path(ctx) {
    const pl = this.plane;
    ctx.beginPath();
    for (const F of this.fine()) {
      F.pts.forEach((p, i) => { const q = pl.toScreen(p[0], p[1]); if (i) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); });
      ctx.closePath();
    }
  }

  drawShape(ctx, locked) {
    this._path(ctx);
    if (!locked) { ctx.fillStyle = rgba(C.aqua, 0.07); ctx.fill('evenodd'); }
    ctx.lineJoin = 'round';
    ctx.strokeStyle = locked ? C.white : C.aqua;
    ctx.lineWidth = locked ? 2.4 : 2;
    ctx.stroke();
  }

  drawOverlay(ctx) {
    const pl = this.plane, d = pl.drag, hover = pl.hover;
    // the point where a click adds a corner / a drag bends the curve
    if (hover && hover.type === 'curve' && !d) {
      this._dotAt(ctx, pl.toScreen(...hover.point), 4, C.bg, C.aqua, 1.5);
    }
    this.loops.forEach((L, l) => L.pts.forEach((p, i) => {
      const q = pl.toScreen(p[0], p[1]);
      const hot = (hover && hover.type === 'handle' && hover.loop === l && hover.index === i && !d) ||
                  (d && d.type === 'ff-handle' && d.loop === l && d.index === i);
      const r = hot ? 6.5 : 5;
      if (L.corner[i]) {                         // corners: diamonds
        ctx.beginPath();
        ctx.moveTo(q[0], q[1] - r - 0.5); ctx.lineTo(q[0] + r + 0.5, q[1]);
        ctx.lineTo(q[0], q[1] + r + 0.5); ctx.lineTo(q[0] - r - 0.5, q[1]); ctx.closePath();
        ctx.fillStyle = C.aqua; ctx.fill();
        ctx.strokeStyle = C.bg; ctx.lineWidth = 1; ctx.stroke();
      } else {                                   // smooth: rings
        this._dotAt(ctx, q, r, C.bg, C.aqua, 2);
      }
    }));
    if (d && d.invalid && d.type === 'ff-handle' && d.ghost) {
      this._dotAt(ctx, pl.toScreen(...d.ghost), 6, rgba(C.pink, 0.25), C.pink, 2);
    }
    if (d && d.type === 'ff-hole') {
      const q = pl.toScreen(...d.center), r = d.r * pl.view.scale;
      ctx.beginPath(); ctx.arc(q[0], q[1], Math.max(r, 1), 0, 2 * Math.PI);
      ctx.fillStyle = C.bg; ctx.fill();
      ctx.setLineDash([5, 4]); ctx.strokeStyle = C.aqua; ctx.lineWidth = 1.8; ctx.stroke(); ctx.setLineDash([]);
      this._dotAt(ctx, q, 2, C.aqua, null);
      if (d.rmax > 0 && d.r >= d.rmax * 0.999) {
        ctx.beginPath(); ctx.arc(q[0], q[1], r + 3, 0, 2 * Math.PI);
        ctx.strokeStyle = rgba(C.gold, 0.7); ctx.lineWidth = 1; ctx.stroke();
      }
    }
  }

  // coordinates shown next to the hovered or dragged handle, or the radius of a growing hole
  label() {
    const pl = this.plane, d = pl.drag, h = pl.hover;
    if (d && d.type === 'ff-hole') {
      const q = pl.toScreen(...d.center);
      return { text: `r = ${d.r.toFixed(Math.max(2, pl.coordDecimals()))}`, at: [q[0] + d.r * pl.view.scale, q[1]] };
    }
    let p = null;
    if (d && d.type === 'ff-handle' && !d.invalid) p = this.loops[d.loop].pts[d.index];
    else if (!d && h && h.type === 'handle') p = this.loops[h.loop].pts[h.index];
    return p ? { text: pl.fmtPoint(p), at: pl.toScreen(...p) } : null;
  }

  _dotAt(ctx, q, r, fill, stroke, width = 1.5) {
    ctx.beginPath();
    ctx.arc(q[0], q[1], r, 0, 2 * Math.PI);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
  }
}

export { SLOP_PX };
