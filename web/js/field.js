// Scalar fields on the triangle mesh: colour map, rasterisation, level curves.

import { C, rgb } from './theme.js';

export const POS_RGB = rgb(C.orange);    // u > 0
export const NEG_RGB = rgb(C.aqua);      // u < 0
// Level curves: paler tints of the two colours, opaque, so that they stand out from
// the fill around them (whose opacity is at most |u|/max|u|).
export const POS_LEVEL_CSS = 'rgba(255,200,120,0.95)';
export const NEG_LEVEL_CSS = 'rgba(140,242,255,0.95)';
// Interior nodal lines are drawn paler than the boundary, which stays the most prominent line.
export const NODAL_CSS = 'rgba(245,247,250,0.55)';
export const NODAL_HEX = 0xaab4c4;      // 3D: a muted grey, drawn semi-transparent (view3d.js)
const BASE_RGB = rgb(C.bg);
// Base for the 3D surface: lighter than the background, so that the shading shows its shape.
export const SURFACE_BASE_RGB = [62, 72, 92];

// Diverging colour for v in [-1, 1]: the base colour at 0, orange/aqua at +-1. With
// the background as base this matches the 2D fill, which blends the colour onto the
// background with opacity |v|.
export function divergingRGB(v, base = BASE_RGB) {
  const a = Math.min(1, Math.abs(v));
  const c = v >= 0 ? POS_RGB : NEG_RGB;
  return [
    base[0] + a * (c[0] - base[0]),
    base[1] + a * (c[1] - base[1]),
    base[2] + a * (c[2] - base[2]),
  ];
}

export function decodeFloat32(b64) {
  const bin = atob(b64);
  const buf = new ArrayBuffer(bin.length);
  const bytes = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(buf);
}

export function decodeUint32(b64) {
  const bin = atob(b64);
  const buf = new ArrayBuffer(bin.length);
  const bytes = new Uint8Array(buf);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Uint32Array(buf);
}

// Build the solution object from the server response.
export function buildSolution(res) {
  const nodes = decodeFloat32(res.nodes);
  const tris = decodeUint32(res.triangles);
  const modes = decodeFloat32(res.modes);
  const n = res.n_nodes, m = res.n_triangles, k = res.n_modes;
  const umax = new Float32Array(k);
  for (let j = 0; j < k; j++) {
    let mx = 0;
    const off = j * n;
    for (let i = 0; i < n; i++) { const a = Math.abs(modes[off + i]); if (a > mx) mx = a; }
    umax[j] = mx || 1;
  }
  const weights = res.weights ? decodeFloat32(res.weights) : nodalWeights(nodes, tris, n, m);
  return {
    nodes, tris, modes, n, m, k, umax, weights,
    solutionId: res.solution_id,
    boundary: Uint8Array.from(res.boundary),
    evals: res.eigenvalues,
    polygon: res.polygon,                       // the outer boundary
    loops: res.loops || [res.polygon],          // every boundary loop (holes too)
    info: {
      h: res.h, area: res.area, meshArea: res.mesh_area, perimeter: res.perimeter,
      timeMesh: res.time_mesh, timeTotal: res.time_total,
      eigensolver: res.eigensolver || 'eigsh', engine: res.engineLabel || 'Python',
    },
  };
}

// One third of each triangle's area at each of its vertices (row sums of the P1 mass matrix).
export function nodalWeights(nodes, tris, n, m) {
  const w = new Float32Array(n);
  for (let t = 0; t < m; t++) {
    const i0 = tris[3 * t], i1 = tris[3 * t + 1], i2 = tris[3 * t + 2];
    const ax = nodes[2 * i1] - nodes[2 * i0], ay = nodes[2 * i1 + 1] - nodes[2 * i0 + 1];
    const bx = nodes[2 * i2] - nodes[2 * i0], by = nodes[2 * i2 + 1] - nodes[2 * i0 + 1];
    const a3 = Math.abs(ax * by - ay * bx) / 6;
    w[i0] += a3; w[i1] += a3; w[i2] += a3;
  }
  return w;
}

export function modeValues(sol, j) {
  return sol.modes.subarray(j * sol.n, (j + 1) * sol.n);
}

// Rasterise u (linear on each triangle) into device-pixel images.
// toPx(x, y) -> [px, py] in device pixels.
// mode 'pair'  : returns {pos, neg}, coloured by sign with alpha = |u|/umax,
//                neg being the image of -u (used to animate the sign flip).
// mode 'alpha' : returns {pos} only.
// mode 'opaque': returns {img} with opaque diverging colours inside the domain.
export function rasterize(sol, u, umax, toPx, W, H, mode = 'pair') {
  const { nodes, tris, m } = sol;
  const pos = new ImageData(W, H);
  const neg = mode === 'pair' ? new ImageData(W, H) : null;
  const single = mode === 'alpha';
  const P = pos.data, N = neg ? neg.data : null;
  const inv = 1 / umax;
  for (let t = 0; t < m; t++) {
    const i0 = tris[3 * t], i1 = tris[3 * t + 1], i2 = tris[3 * t + 2];
    const [x0, y0] = toPx(nodes[2 * i0], nodes[2 * i0 + 1]);
    const [x1, y1] = toPx(nodes[2 * i1], nodes[2 * i1 + 1]);
    const [x2, y2] = toPx(nodes[2 * i2], nodes[2 * i2 + 1]);
    const den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
    if (Math.abs(den) < 1e-12) continue;
    const pxmin = Math.max(0, Math.floor(Math.min(x0, x1, x2)));
    const pxmax = Math.min(W - 1, Math.ceil(Math.max(x0, x1, x2)));
    const pymin = Math.max(0, Math.floor(Math.min(y0, y1, y2)));
    const pymax = Math.min(H - 1, Math.ceil(Math.max(y0, y1, y2)));
    if (pxmin > pxmax || pymin > pymax) continue;
    const u0 = u[i0], u1 = u[i1], u2 = u[i2];
    const a0 = (y1 - y2) / den, b0 = (x2 - x1) / den;
    const a1 = (y2 - y0) / den, b1 = (x0 - x2) / den;
    const tol = -1e-7;
    for (let py = pymin; py <= pymax; py++) {
      const Y = py + 0.5 - y2;
      let X = pxmin + 0.5 - x2;
      let l0 = a0 * X + b0 * Y, l1 = a1 * X + b1 * Y;
      for (let px = pxmin; px <= pxmax; px++, l0 += a0, l1 += a1) {
        const l2 = 1 - l0 - l1;
        if (l0 < tol || l1 < tol || l2 < tol) continue;
        const v = (l0 * u0 + l1 * u1 + l2 * u2) * inv;
        const idx = 4 * (py * W + px);
        if (mode === 'opaque') {
          const c = divergingRGB(v);
          P[idx] = c[0]; P[idx + 1] = c[1]; P[idx + 2] = c[2]; P[idx + 3] = 255;
        } else {
          const a = Math.min(255, Math.abs(v) * 255);
          const cp = v >= 0 ? POS_RGB : NEG_RGB, cn = v >= 0 ? NEG_RGB : POS_RGB;
          P[idx] = cp[0]; P[idx + 1] = cp[1]; P[idx + 2] = cp[2]; P[idx + 3] = a;
          if (!single) { N[idx] = cn[0]; N[idx + 1] = cn[1]; N[idx + 2] = cn[2]; N[idx + 3] = a; }
        }
      }
    }
  }
  return mode === 'opaque' ? { img: pos } : { pos, neg };
}

// Per-triangle min/max of u, for fast contour extraction.
export function triRange(sol, u) {
  const { tris, m } = sol;
  const lo = new Float32Array(m), hi = new Float32Array(m);
  for (let t = 0; t < m; t++) {
    const a = u[tris[3 * t]], b = u[tris[3 * t + 1]], c = u[tris[3 * t + 2]];
    lo[t] = Math.min(a, b, c); hi[t] = Math.max(a, b, c);
  }
  return { lo, hi };
}

// Level curve {u = c} as a flat array of segments [x1, y1, x2, y2, ...] in world
// coordinates (marching triangles). For c = 0 the boundary nodes, where u
// vanishes identically, are given the sign of the other vertices of each
// triangle, so that only the interior nodal set is traced.
export function contour(sol, u, range, c) {
  const { nodes, tris, m, boundary } = sol;
  const out = [];
  const nodal = c === 0;
  const val = [0, 0, 0], idx = [0, 0, 0];
  for (let t = 0; t < m; t++) {
    if (!nodal && (range.lo[t] > c || range.hi[t] < c)) continue;
    if (nodal && (range.lo[t] > 0 || range.hi[t] < 0)) continue;
    idx[0] = tris[3 * t]; idx[1] = tris[3 * t + 1]; idx[2] = tris[3 * t + 2];
    val[0] = u[idx[0]] - c; val[1] = u[idx[1]] - c; val[2] = u[idx[2]] - c;
    if (nodal) {
      let s = 0, nb = 0;
      for (let q = 0; q < 3; q++) { if (boundary[idx[q]]) nb++; else s += val[q]; }
      if (nb === 3) continue;
      const eps = (s >= 0 ? 1 : -1) * 1e-30;
      for (let q = 0; q < 3; q++) if (boundary[idx[q]]) val[q] = eps;
    }
    let count = 0;
    let ax = 0, ay = 0;
    for (let e = 0; e < 3; e++) {
      const p = e, q = (e + 1) % 3;
      const vp = val[p], vq = val[q];
      if ((vp > 0) === (vq > 0)) continue;
      const s = vp / (vp - vq);
      const ip = idx[p], iq = idx[q];
      const x = nodes[2 * ip] + s * (nodes[2 * iq] - nodes[2 * ip]);
      const y = nodes[2 * ip + 1] + s * (nodes[2 * iq + 1] - nodes[2 * ip + 1]);
      if (count === 0) { ax = x; ay = y; count = 1; }
      else { out.push(ax, ay, x, y); count = 2; break; }
    }
  }
  return out;
}
