// Planar polygon helpers. Points are [x, y] arrays in world coordinates.

export function orient(a, b, c) {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

function scaleOf(pts) {
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const [x, y] of pts) {
    if (x < xmin) xmin = x; if (x > xmax) xmax = x;
    if (y < ymin) ymin = y; if (y > ymax) ymax = y;
  }
  return Math.max(xmax - xmin, ymax - ymin, 1e-12);
}

function onSeg(a, b, p, tol) {
  return Math.min(a[0], b[0]) - tol <= p[0] && p[0] <= Math.max(a[0], b[0]) + tol &&
         Math.min(a[1], b[1]) - tol <= p[1] && p[1] <= Math.max(a[1], b[1]) + tol;
}

// Closed segments intersect (touching counts).
export function segmentsIntersect(p1, p2, q1, q2, eps) {
  const d1 = orient(q1, q2, p1), d2 = orient(q1, q2, p2);
  const d3 = orient(p1, p2, q1), d4 = orient(p1, p2, q2);
  if (((d1 > eps && d2 < -eps) || (d1 < -eps && d2 > eps)) &&
      ((d3 > eps && d4 < -eps) || (d3 < -eps && d4 > eps))) return true;
  const tol = 1e-12;
  if (Math.abs(d1) <= eps && onSeg(q1, q2, p1, tol)) return true;
  if (Math.abs(d2) <= eps && onSeg(q1, q2, p2, tol)) return true;
  if (Math.abs(d3) <= eps && onSeg(p1, p2, q1, tol)) return true;
  if (Math.abs(d4) <= eps && onSeg(p1, p2, q2, tol)) return true;
  return false;
}

export function signedArea(pts) {
  let s = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i], b = pts[(i + 1) % pts.length];
    s += a[0] * b[1] - b[0] * a[1];
  }
  return s / 2;
}

export function perimeter(pts) {
  let s = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i], b = pts[(i + 1) % pts.length];
    s += Math.hypot(b[0] - a[0], b[1] - a[1]);
  }
  return s;
}

// Is the vertex list acceptable as (the beginning of) a polygon?
// n = 1, 2: points must be distinct. n >= 3: the closed boundary must be simple
// and enclose positive area.
export function isSimple(pts) {
  const n = pts.length;
  if (n <= 1) return true;
  const s = scaleOf(pts);
  const eps = 1e-12 * s * s;
  const minLen = 1e-9 * s;
  if (n === 2) return Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) > minLen;
  for (let i = 0; i < n; i++) {
    const a = pts[i], b = pts[(i + 1) % n];
    if (Math.hypot(b[0] - a[0], b[1] - a[1]) <= minLen) return false;
  }
  for (let i = 0; i < n; i++) {
    const a = pts[i], b = pts[(i + 1) % n];
    for (let j = i + 1; j < n; j++) {
      const c = pts[j], d = pts[(j + 1) % n];
      const adjacentNext = j === i + 1;
      const adjacentWrap = i === 0 && j === n - 1;
      if (adjacentNext || adjacentWrap) {
        // adjacent edges share a vertex; they must not overlap
        let shared, u, v;
        if (adjacentNext) { shared = b; u = a; v = d; } else { shared = a; u = b; v = c; }
        const o = orient(u, shared, v);
        const dot = (u[0] - shared[0]) * (v[0] - shared[0]) + (u[1] - shared[1]) * (v[1] - shared[1]);
        if (Math.abs(o) <= eps && dot > 0) return false;
        if (n === 3) continue;
        continue;
      }
      if (segmentsIntersect(a, b, c, d, eps)) return false;
    }
  }
  return Math.abs(signedArea(pts)) > 1e-10 * s * s;
}

// Add a vertex q. With n >= 3 vertices the natural choice is to insert it
// between the last and the first vertex (continuing the click sequence); if
// that self-intersects, insert it into the edge that keeps the polygon simple
// with the smallest increase in perimeter. Returns the new list or null.
// ok(candidate) decides what is allowed (default: a simple polygon; with holes, also
// clear of them).
export function insertVertex(pts, q, ok = isSimple) {
  const n = pts.length;
  if (n < 3) {
    const cand = [...pts, q];
    return ok(cand) ? cand : null;
  }
  const appended = [...pts, q];
  if (ok(appended)) return appended;
  let best = null, bestCost = Infinity;
  for (let i = 0; i < n; i++) {
    const a = pts[i], b = pts[(i + 1) % n];
    const cost = Math.hypot(q[0] - a[0], q[1] - a[1]) + Math.hypot(q[0] - b[0], q[1] - b[1]) -
                 Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (cost >= bestCost) continue;
    const cand = [...pts.slice(0, i + 1), q, ...pts.slice(i + 1)];
    if (ok(cand)) { best = cand; bestCost = cost; }
  }
  return best;
}

export function closestOnSegment(p, a, b) {
  const abx = b[0] - a[0], aby = b[1] - a[1];
  const L2 = abx * abx + aby * aby;
  let s = L2 > 0 ? ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / L2 : 0;
  s = Math.max(0, Math.min(1, s));
  return { point: [a[0] + s * abx, a[1] + s * aby], s };
}

export function pointInPolygon(p, pts) {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i], [xj, yj] = pts[j];
    if ((yi > p[1]) !== (yj > p[1]) && p[0] < xi + (p[1] - yi) * (xj - xi) / (yj - yi)) inside = !inside;
  }
  return inside;
}

export function bbox(pts) {
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const [x, y] of pts) {
    if (x < xmin) xmin = x; if (x > xmax) xmax = x;
    if (y < ymin) ymin = y; if (y > ymax) ymax = y;
  }
  return { xmin, xmax, ymin, ymax };
}

// A "nice" grid spacing: the smallest of 1, 2, 5 x 10^k that is at least `minWorld`.
export function niceStep(minWorld) {
  const p = Math.pow(10, Math.floor(Math.log10(minWorld)));
  for (const m of [1, 2, 5, 10]) {
    if (m * p >= minWorld * (1 - 1e-12)) return { step: m * p, mant: m === 10 ? 1 : m };
  }
  return { step: 10 * p, mant: 1 };
}

export function formatTick(v, step) {
  if (Math.abs(v) < step * 1e-6) return '0';
  const a = Math.abs(step);
  if (a >= 1e6 || a < 1e-4) return v.toExponential(Math.max(0, Math.round(-Math.log10(a / Math.abs(v)))));
  const dec = Math.max(0, -Math.floor(Math.log10(a) + 1e-9));
  return v.toFixed(dec);
}

// A polygon with holes, loops = [outer, hole, hole, ...]: every loop simple, no two loops
// touching, and every hole inside the outer polygon and outside the other holes. With no
// holes this is isSimple(outer).
export function polygonWithHolesOk(loops) {
  const [P, ...H] = loops;
  if (!isSimple(P)) return false;
  if (!H.length) return true;
  if (P.length < 3) return false;
  for (const h of H) if (h.length < 3 || !isSimple(h)) return false;
  const s = scaleOf(P), eps = 1e-12 * s * s;
  for (let a = 0; a < loops.length; a++) {
    for (let b = a + 1; b < loops.length; b++) {
      const A = loops[a], B = loops[b];
      for (let i = 0; i < A.length; i++) {
        const p1 = A[i], p2 = A[(i + 1) % A.length];
        for (let j = 0; j < B.length; j++) {
          if (segmentsIntersect(p1, p2, B[j], B[(j + 1) % B.length], eps)) return false;
        }
      }
    }
  }
  for (let k = 0; k < H.length; k++) {
    if (!pointInPolygon(H[k][0], P)) return false;
    for (let j = 0; j < H.length; j++) if (j !== k && pointInPolygon(H[k][0], H[j])) return false;
  }
  return true;
}

// Area and perimeter of a polygon with holes.
export function loopsMeasure(loops) {
  let area = 0, perim = 0;
  loops.forEach((L, k) => {
    if (L.length < 3) return;
    area += (k === 0 ? 1 : -1) * Math.abs(signedArea(L));
    perim += perimeter(L);
  });
  return { area, perim };
}
