"""
Dirichlet eigenmodes of a planar drum: a polygon, or a domain bounded by closed curves
(an outer boundary and holes).

Pipeline
--------
1. ``validate_polygon``  checks that the vertex list is a simple polygon of
   positive area and returns it counter-clockwise; ``parse_shape`` does the same for
   curved drums with holes, given as closed polylines with a corner flag per point.
2. ``mesh_polygon``      builds a triangular mesh: boundary nodes spaced ~h along
   each edge (along curves: resampled at ~h, with a node at every corner), a
   hexagonal lattice of interior nodes, scipy Delaunay, removal of triangles that
   are not inside the drum, and a few rounds of Laplacian smoothing.
3. ``assemble_p1``       assembles the P1 (piecewise linear) stiffness matrix K
   and mass matrix M.
4. ``dirichlet_modes``   solves K u = omega M u on the interior nodes
   (shift-invert Lanczos), so that  -Delta u = omega u,  u = 0 on the boundary,
   with the eigenfunctions normalised in L^2:  int u_i u_j dx = delta_ij.

Only numpy and scipy are required. The same file runs natively (serve.py) and in
the browser under Pyodide (js/pyodide-worker.js), where ``solve_payload`` is the
entry point.
"""

from __future__ import annotations

import base64
import math
import sys
import time

import numpy as np
import scipy.linalg
import scipy.linalg.blas
import scipy.sparse as sp
try:
    from scipy.sparse.linalg import eigsh          # ARPACK
except ImportError:                                # e.g. a build without ARPACK
    eigsh = None
from scipy.spatial import Delaunay


class PolygonError(ValueError):
    """Raised when the input is not a usable simple polygon."""


# ---------------------------------------------------------------------------
# Polygon geometry
# ---------------------------------------------------------------------------

def signed_area(P: np.ndarray) -> float:
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _orient(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a, b, p, eps) -> bool:
    return (min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps and
            min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps)


def _segments_intersect(p1, p2, q1, q2, eps) -> bool:
    d1 = _orient(q1, q2, p1)
    d2 = _orient(q1, q2, p2)
    d3 = _orient(p1, p2, q1)
    d4 = _orient(p1, p2, q2)
    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and \
       ((d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)):
        return True
    if abs(d1) <= eps and _on_segment(q1, q2, p1, 1e-12):
        return True
    if abs(d2) <= eps and _on_segment(q1, q2, p2, 1e-12):
        return True
    if abs(d3) <= eps and _on_segment(p1, p2, q1, 1e-12):
        return True
    if abs(d4) <= eps and _on_segment(p1, p2, q2, 1e-12):
        return True
    return False


def is_simple(P: np.ndarray) -> bool:
    """True if the closed polygon P (n x 2) has no self-intersections."""
    n = len(P)
    if n < 3:
        return False
    scale = float(np.max(np.ptp(P, axis=0))) or 1.0
    eps = 1e-12 * scale * scale
    for i in range(n):
        if np.hypot(*(P[(i + 1) % n] - P[i])) <= 1e-12 * scale:
            return False                      # repeated vertex
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        for j in range(i + 1, n):
            c, d = P[j], P[(j + 1) % n]
            if j == i + 1 or (i == 0 and j == n - 1):
                # adjacent edges share one vertex; they must not fold back
                if j == i + 1:
                    shared, u, v = b, a, d
                else:
                    shared, u, v = a, b, c
                if abs(_orient(u, shared, v)) <= eps and \
                   np.dot(u - shared, v - shared) > 0:
                    return False
                continue
            if _segments_intersect(a, b, c, d, eps):
                return False
    return True


def validate_polygon(vertices) -> np.ndarray:
    P = np.asarray(vertices, dtype=float)
    if P.ndim != 2 or P.shape[1] != 2:
        raise PolygonError("vertices must be a list of [x, y] pairs")
    if len(P) < 3:
        raise PolygonError("a polygon needs at least 3 vertices")
    if not np.all(np.isfinite(P)):
        raise PolygonError("vertex coordinates must be finite")
    if not is_simple(P):
        raise PolygonError("the polygon boundary intersects itself")
    A = signed_area(P)
    scale = float(np.max(np.ptp(P, axis=0)))
    if abs(A) <= 1e-10 * scale * scale:
        raise PolygonError("the polygon has zero area")
    return P if A > 0 else P[::-1].copy()


class Edges:
    """The edges A[i] -> B[i] of several closed polygons (a drum with holes, or a curved
    drum's boundary nodes). Accepted wherever a polygon is, by the tests below."""

    def __init__(self, loops):
        self.loops = [np.asarray(L, dtype=float) for L in loops]
        self.A = np.vstack(self.loops)
        self.B = np.vstack([np.roll(L, -1, axis=0) for L in self.loops])
        # the edge that ends where edge i starts
        self.prev = np.concatenate([np.roll(np.arange(len(L)), 1) + off for L, off in
                                    zip(self.loops, np.cumsum([0] + [len(L) for L in self.loops[:-1]]))])
        self._tree = None

    def __len__(self):
        return len(self.A)

    def _with(self, A, B):
        self.A, self.B, self.loops, self._tree = A, B, None, None
        return self

    def tree(self):
        if self._tree is None:
            from scipy.spatial import cKDTree
            self._tree = cKDTree(self.A)
        return self._tree


def _ab(P):
    """Edge start and end points of a polygon (n x 2) or of an Edges object."""
    if isinstance(P, Edges):
        return P.A, P.B
    return P, np.roll(P, -1, axis=0)


def _chunked(fn):
    """Apply fn to blocks of points so that temporaries stay ~ (block x edges) small."""
    def wrapper(pts, P, *args):
        step = max(1, int(2_000_000 // max(len(P), 1)))
        if len(pts) <= step:
            return fn(pts, P, *args)
        return np.concatenate([fn(pts[i:i + step], P, *args) for i in range(0, len(pts), step)])
    wrapper.__doc__ = fn.__doc__
    return wrapper


def points_in_polygon(pts: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Even-odd rule, vectorised over points (holes count as outside)."""
    if isinstance(P, Edges) and len(P) > 64:
        return _points_in_edges_banded(pts, P)
    return _points_in_polygon_all(pts, P)


def _points_in_edges_banded(pts: np.ndarray, E: Edges, bands: int = 64) -> np.ndarray:
    """points_in_polygon for many edges: the plane is cut into horizontal bands, and each
    point is tested only against the edges that reach its band (an edge further away
    cannot cross the horizontal ray from the point). Same result as testing every edge."""
    y1, y2 = E.A[:, 1], E.B[:, 1]
    lo_e, hi_e = np.minimum(y1, y2), np.maximum(y1, y2)
    y = pts[:, 1]
    out = np.zeros(len(pts), dtype=bool)
    lo, hi = float(lo_e.min()), float(hi_e.max())
    if not hi > lo:
        return out
    cuts = np.linspace(lo, hi, bands + 1)
    which = np.clip(np.searchsorted(cuts, y, side="right") - 1, 0, bands - 1)
    inside_range = (y >= lo) & (y <= hi)
    for b in range(bands):
        ip = np.flatnonzero(inside_range & (which == b))
        if not len(ip):
            continue
        ie = np.flatnonzero((lo_e <= cuts[b + 1]) & (hi_e >= cuts[b]))
        if len(ie):
            out[ip] = _points_in_polygon_all(pts[ip], Edges.__new__(Edges)._with(E.A[ie], E.B[ie]))
    return out


@_chunked
def _points_in_polygon_all(pts: np.ndarray, P: np.ndarray) -> np.ndarray:
    E0, E1 = _ab(P)
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    x1, y1 = E0[:, 0][None, :], E0[:, 1][None, :]
    x2, y2 = E1[:, 0][None, :], E1[:, 1][None, :]
    cond = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    crossings = cond & (x < xint)
    return (np.count_nonzero(crossings, axis=1) % 2) == 1


def boundary_distance(pts: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Euclidean distance from each point to the polygon boundary (all loops)."""
    if isinstance(P, Edges) and len(P) > 64:
        return _boundary_distance_tree(pts, P)
    return _boundary_distance_all(pts, P)


def _boundary_distance_tree(pts: np.ndarray, E: Edges, k: int = 8) -> np.ndarray:
    """boundary_distance for many short edges: only the edges at the k vertices nearest
    to each point are tried (a k-d tree finds them). An edge not tried has both ends at
    least r_k away, so it is at least sqrt(r_k^2 - (longest edge / 2)^2) away; points for
    which that does not prove the answer are done with every edge. Same result as
    testing every edge."""
    if not len(pts):
        return np.zeros(0)
    k = min(k, len(E))
    rk, near = E.tree().query(pts, k=k)
    near, rk = near.reshape(len(pts), k), rk.reshape(len(pts), k)[:, -1]
    cand = np.concatenate([near, E.prev[near]], axis=1)
    A = E.A[cand]
    B = E.B[cand]
    X = pts[:, None, :]
    AB = B - A
    L2 = np.sum(AB * AB, axis=2)
    s = np.clip(np.sum((X - A) * AB, axis=2) / L2, 0.0, 1.0)
    proj = A + s[..., None] * AB
    d2 = np.min(np.sum((X - proj) ** 2, axis=2), axis=1)
    half2 = 0.25 * float(np.max(np.sum((E.B - E.A) ** 2, axis=1)))
    redo = np.flatnonzero(rk ** 2 - half2 < d2 * (1 + 1e-12))
    d = np.sqrt(d2)
    if len(redo):
        d[redo] = _boundary_distance_all(pts[redo], E)
    return d


@_chunked
def _boundary_distance_all(pts: np.ndarray, P: np.ndarray) -> np.ndarray:
    E0, E1 = _ab(P)
    A = E0[None, :, :]
    B = E1[None, :, :]
    X = pts[:, None, :]
    AB = B - A
    L2 = np.sum(AB * AB, axis=2)
    s = np.clip(np.sum((X - A) * AB, axis=2) / L2, 0.0, 1.0)
    proj = A + s[..., None] * AB
    return np.sqrt(np.min(np.sum((X - proj) ** 2, axis=2), axis=1))


def signed_distance(pts: np.ndarray, P: np.ndarray) -> np.ndarray:
    d = boundary_distance(pts, P)
    return np.where(points_in_polygon(pts, P), -d, d)


# ---------------------------------------------------------------------------
# Drums with curved boundaries and holes
# ---------------------------------------------------------------------------

class Shape:
    """A drum: an outer boundary loop and holes. Each loop is a closed polyline (n x 2) with
    a flag per vertex, True for a corner (a mesh node is placed exactly there) and False for
    a point of a curved part (curved parts are resampled at the mesh spacing along the
    polyline). The outer loop is counter-clockwise, holes clockwise. A polygon is one loop
    of corners, and is meshed exactly as before."""

    def __init__(self, loops, corners):
        self.loops = [np.asarray(L, dtype=float) for L in loops]
        self.corners = [np.asarray(c, dtype=bool) for c in corners]
        self.is_polygon = len(self.loops) == 1 and bool(self.corners[0].all())

    @staticmethod
    def polygon(P):
        return Shape([P], [np.ones(len(P), dtype=bool)])

    @property
    def outer(self) -> np.ndarray:
        return self.loops[0]

    @property
    def area(self) -> float:
        return float(sum(signed_area(L) for L in self.loops))      # holes are clockwise

    @property
    def perimeter(self) -> float:
        return float(sum(np.sum(np.hypot(*(np.roll(L, -1, axis=0) - L).T)) for L in self.loops))

    def boundary_nodes(self, h: float):
        """The mesh nodes on each loop, and the loops used for the inside tests: the loop
        itself if it is a polygon (its nodes lie on its edges), otherwise the polygon
        through its nodes (the boundary of the mesh)."""
        nodes, tests = [], []
        for L, c in zip(self.loops, self.corners):
            if c.all():
                q = _boundary_points(L, h)
                nodes.append(q)
                tests.append(L)
            else:
                q = _resample_loop(L, c, h)
                nodes.append(q)
                tests.append(q)
        return nodes, tests


def _resample_loop(L: np.ndarray, corners: np.ndarray, h: float) -> np.ndarray:
    """Points along the closed polyline L at spacing about h: every corner is kept, and each
    stretch between consecutive corners is cut into pieces of equal arc length."""
    n = len(L)
    idx = np.flatnonzero(corners)
    single = len(idx) == 0
    if single:
        idx = np.array([0])
    out = []
    for j, a in enumerate(idx):
        b = idx[(j + 1) % len(idx)]
        stop = b if b > a else b + n
        if single or len(idx) == 1:
            stop = a + n
        R = L[np.arange(a, stop + 1) % n]
        if len(R) == 2:                      # a straight piece between two corners
            Lseg = float(np.hypot(*(R[1] - R[0])))
            m = max(1, int(math.ceil(Lseg / h - 1e-9)))
            out.extend(R[0] + (R[1] - R[0]) * (k / m) for k in range(m))
            continue
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(R, axis=0).T))]
        m = max(3 if single else 1, int(math.ceil(s[-1] / h - 1e-9)))
        t = s[-1] * np.arange(m) / m
        out.extend(np.column_stack([np.interp(t, s, R[:, 0]), np.interp(t, s, R[:, 1])]))
    return np.array(out)


def _any_crossing(loops) -> bool:
    """True if two non-adjacent edges of the closed polygons `loops` cross properly."""
    E = Edges(loops)
    A, B = E.A, E.B
    lid = np.concatenate([np.full(len(L), k) for k, L in enumerate(E.loops)])
    pos = np.concatenate([np.arange(len(L)) for L in E.loops])
    nl = np.concatenate([np.full(len(L), len(L)) for L in E.loops])
    scale = float(np.max(np.ptp(A, axis=0))) or 1.0
    tol = 1e-12 * scale * scale

    def orient(u, v, w):
        return (v[..., 0] - u[..., 0]) * (w[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (w[..., 0] - u[..., 0])

    m = len(A)
    step = max(1, 4_000_000 // max(m, 1))
    for i0 in range(0, m, step):
        i = np.arange(i0, min(m, i0 + step))[:, None]
        a, b = A[i[:, 0]][:, None, :], B[i[:, 0]][:, None, :]
        c, d = A[None, :, :], B[None, :, :]
        d1, d2 = orient(c, d, a), orient(c, d, b)
        d3, d4 = orient(a, b, c), orient(a, b, d)
        proper = (((d1 > tol) & (d2 < -tol)) | ((d1 < -tol) & (d2 > tol))) & \
                 (((d3 > tol) & (d4 < -tol)) | ((d3 < -tol) & (d4 > tol)))
        j = np.arange(m)[None, :]
        same = lid[i] == lid[j]
        gap = np.abs(pos[i] - pos[j])
        adjacent = same & ((gap <= 1) | (gap == nl[i] - 1))
        if np.any(proper & ~adjacent & (j > i)):
            return True
    return False


def parse_shape(spec) -> Shape:
    """A drum from a request: a list of [x, y] vertices (a polygon), or
    {"loops": [[[x, y], ...], ...], "corners": [[0/1, ...], ...]} with the outer boundary
    first and then the holes; without "corners" every vertex is a corner."""
    if not isinstance(spec, dict):
        return Shape.polygon(validate_polygon(spec))
    loops_in = spec.get("loops") or []
    corners_in = spec.get("corners") or [None] * len(loops_in)
    if not loops_in:
        raise PolygonError("the drum has no boundary")
    loops, corners = [], []
    for L, c in zip(loops_in, corners_in):
        L = np.asarray(L, dtype=float)
        if L.ndim != 2 or L.shape[1] != 2:
            raise PolygonError("each boundary loop must be a list of [x, y] pairs")
        if not np.all(np.isfinite(L)):
            raise PolygonError("boundary coordinates must be finite")
        c = np.ones(len(L), dtype=bool) if c is None else np.asarray(c, dtype=bool)
        if len(c) != len(L):
            raise PolygonError("one corner flag is needed per boundary point")
        keep = np.r_[np.hypot(*(np.roll(L, -1, axis=0) - L).T) > 1e-12 * (float(np.max(np.ptp(L, axis=0))) or 1.0)]
        L, c = L[keep], c[keep]                  # repeated points (also a repeated first point)
        if len(L) < 3:
            raise PolygonError("a boundary loop needs at least 3 points")
        loops.append(L)
        corners.append(c)
    if len(loops) == 1 and corners[0].all():     # a polygon: exactly the old path
        return Shape.polygon(validate_polygon(loops[0]))
    for k in range(len(loops)):                  # outer counter-clockwise, holes clockwise
        if (signed_area(loops[k]) > 0) != (k == 0):
            loops[k], corners[k] = loops[k][::-1].copy(), corners[k][::-1].copy()
    shape = Shape(loops, corners)
    # check a resampling at about 500 points per loop (what the mesh resolves)
    coarse = [_resample_loop(L, c, max(Shape([L], [c]).perimeter / 500, 1e-12)) for L, c in zip(loops, corners)]
    if _any_crossing(coarse):
        raise PolygonError("the boundary crosses itself (or a hole crosses the boundary)")
    for k in range(1, len(loops)):
        if not points_in_polygon(loops[k][:1], loops[0])[0]:
            raise PolygonError("every hole must lie inside the drum")
        for j in range(1, len(loops)):
            if j != k and points_in_polygon(loops[k][:1], loops[j])[0]:
                raise PolygonError("holes must not lie inside one another")
    scale = float(np.max(np.ptp(loops[0], axis=0)))
    if shape.area <= 1e-10 * scale * scale:
        raise PolygonError("the drum has zero area")
    return shape


def _shape_key(spec):
    """A hashable key for caching solutions of the same drum."""
    import json
    if isinstance(spec, dict):
        return json.dumps({"loops": spec.get("loops"), "corners": spec.get("corners")}, sort_keys=True)
    return tuple(map(tuple, np.asarray(spec, float)))


def _diameter(P: np.ndarray) -> float:
    """Largest distance between two points of P (through the convex hull for many points)."""
    P = np.asarray(P, dtype=float)
    if len(P) > 200:
        from scipy.spatial import ConvexHull
        P = P[ConvexHull(P).vertices]
    return float(np.max(np.hypot(*(P[:, None, :] - P[None, :, :]).transpose(2, 0, 1))))


# ---------------------------------------------------------------------------
# Mesh generation
# ---------------------------------------------------------------------------

def _edge_keys(tri: np.ndarray):
    """All triangle edges as sorted pairs, plus an integer key per edge."""
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]).astype(np.int64)
    e.sort(axis=1)
    n = int(tri.max()) + 1 if len(tri) else 1
    return e, e[:, 0] * n + e[:, 1]


def _edges_of(tri: np.ndarray) -> np.ndarray:
    e, key = _edge_keys(tri)
    _, idx = np.unique(key, return_index=True)
    return e[idx]


def _crossing_bars(p: np.ndarray, bars: np.ndarray, P: np.ndarray, tol: float) -> np.ndarray:
    """Boolean mask of bars that properly cross some polygon edge."""
    ends = np.hstack([p[bars[:, 0]], p[bars[:, 1]]])
    return _crossing_ends(ends, P, tol)


@_chunked
def _crossing_ends(ends: np.ndarray, P: np.ndarray, tol: float) -> np.ndarray:
    E0, E1 = _ab(P)
    a = ends[:, None, 0:2]
    b = ends[:, None, 2:4]
    c = E0[None, :, :]
    d = E1[None, :, :]

    def orient(u, v, w):
        return (v[..., 0] - u[..., 0]) * (w[..., 1] - u[..., 1]) - \
               (v[..., 1] - u[..., 1]) * (w[..., 0] - u[..., 0])

    d1 = orient(c, d, a)
    d2 = orient(c, d, b)
    d3 = orient(a, b, c)
    d4 = orient(a, b, d)
    proper = (((d1 > tol) & (d2 < -tol)) | ((d1 < -tol) & (d2 > tol))) & \
             (((d3 > tol) & (d4 < -tol)) | ((d3 < -tol) & (d4 > tol)))
    return np.any(proper, axis=1)


def _inside_triangles(p: np.ndarray, tri: np.ndarray, P: np.ndarray, h: float, nb: int) -> np.ndarray:
    """Keep the triangles of a Delaunay triangulation that lie inside the polygon.

    Nodes [0, nb) lie on the boundary, the others strictly inside. Since the polygon
    is simply connected, a triangle is inside as soon as its three edges are, and an
    edge with an interior endpoint can only leave the polygon by properly crossing a
    polygon edge, which requires its length to be at least dist(a) + dist(b).
    """
    cent = p[tri].mean(axis=1)
    tri = tri[points_in_polygon(cent, P)]
    if not len(tri):
        return tri
    dist = np.zeros(len(p))
    dist[nb:] = boundary_distance(p[nb:], P)
    bars = _edges_of(tri)
    a, b = bars[:, 0], bars[:, 1]
    L = np.hypot(*(p[a] - p[b]).T)
    bb = (a < nb) & (b < nb)
    bad = np.zeros(len(bars), dtype=bool)
    if np.any(bb):
        # chords between two boundary nodes: the midpoint must not be outside
        mids = (p[a[bb]] + p[b[bb]]) / 2
        bad[bb] = signed_distance(mids, P) > 1e-7 * h
    cand = bb | (L >= dist[a] + dist[b] - 1e-9 * h)
    if np.any(cand):
        bad[cand] |= _crossing_bars(p, bars[cand], P, 1e-10 * h * h)
    if np.any(bad):
        _, key = _edge_keys(tri)
        n = int(tri.max()) + 1
        badkey = bars[bad, 0].astype(np.int64) * n + bars[bad, 1]
        drop = np.isin(key, badkey).reshape(3, -1).any(axis=0)
        tri = tri[~drop]
    # drop degenerate triangles
    x = p[tri]
    det = (x[:, 1, 0] - x[:, 0, 0]) * (x[:, 2, 1] - x[:, 0, 1]) - \
          (x[:, 1, 1] - x[:, 0, 1]) * (x[:, 2, 0] - x[:, 0, 0])
    return tri[np.abs(det) > 1e-10 * h * h]


def _boundary_points(P: np.ndarray, h: float) -> np.ndarray:
    pts = []
    n = len(P)
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        L = float(np.hypot(*(b - a)))
        m = max(1, int(math.ceil(L / h - 1e-9)))
        for k in range(m):
            pts.append(a + (b - a) * (k / m))
    return np.array(pts)


def _hex_lattice(P: np.ndarray, h: float) -> np.ndarray:
    lo = P.min(axis=0)
    hi = P.max(axis=0)
    dy = h * math.sqrt(3) / 2
    ys = np.arange(lo[1], hi[1] + dy, dy)
    rows = []
    for r, y in enumerate(ys):
        off = (h / 2) if (r % 2) else 0.0
        xs = np.arange(lo[0] + off, hi[0] + h, h)
        rows.append(np.column_stack([xs, np.full_like(xs, y)]))
    return np.vstack(rows)


def mesh_polygon(P, target_nodes: int = 4000, smooth_iters: int = 6):
    """Triangulate the CCW simple polygon P, or a Shape (curved loops, holes).

    Returns (nodes, triangles, boundary_mask, h).
    """
    shape = P if isinstance(P, Shape) else Shape.polygon(P)
    A = shape.area
    h = math.sqrt(2.0 * A / (math.sqrt(3.0) * max(int(target_nodes), 50)))

    for _attempt in range(6):
        nodes, tests = shape.boundary_nodes(h)
        bpts = np.vstack(nodes)
        # the region to mesh: the polygon itself, or the polygons through the boundary nodes
        P = tests[0] if len(tests) == 1 and shape.is_polygon else Edges(tests)
        lat = _hex_lattice(shape.outer, h)
        sd = signed_distance(lat, P)
        ipts = lat[sd < -0.55 * h]
        if len(ipts) >= 30:
            break
        h /= 1.6            # very thin polygon: refine until it has an interior
    nb = len(bpts)
    p = np.vstack([bpts, ipts])

    tri = _inside_triangles(p, Delaunay(p).simplices, P, h, nb)

    # Laplacian smoothing of the interior nodes. The nodes start on a regular lattice
    # and move by a fraction of h, so the neighbours of the first triangulation are
    # kept for all passes and the triangulation is rebuilt once, at the end (rebuilding
    # it after every pass gave equally good meshes at 3-4 times the cost).
    n = len(p)
    e = _edges_of(tri)
    Adj = sp.coo_matrix((np.ones(2 * len(e)),
                         (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                        shape=(n, n)).tocsr()
    deg = np.asarray(Adj.sum(axis=1)).ravel()
    idx = np.flatnonzero((np.arange(n) >= nb) & (deg > 0))
    for _ in range(smooth_iters):
        newp = (Adj @ p)[idx] / deg[idx, None]
        ok = signed_distance(newp, P) < -0.25 * h
        p[idx[ok]] = newp[ok]
    if smooth_iters:
        tri = _inside_triangles(p, Delaunay(p).simplices, P, h, nb)

    # orient triangles counter-clockwise
    x = p[tri]
    det = (x[:, 1, 0] - x[:, 0, 0]) * (x[:, 2, 1] - x[:, 0, 1]) - \
          (x[:, 1, 1] - x[:, 0, 1]) * (x[:, 2, 0] - x[:, 0, 0])
    tri[det < 0] = tri[det < 0][:, [0, 2, 1]]

    # drop unused nodes and re-index
    used = np.zeros(len(p), dtype=bool)
    used[tri.ravel()] = True
    newidx = -np.ones(len(p), dtype=np.int64)
    newidx[used] = np.arange(np.count_nonzero(used))
    on_poly = np.zeros(len(p), dtype=bool)
    on_poly[:nb] = True
    p = p[used]
    tri = newidx[tri]
    on_poly = on_poly[used]

    # Dirichlet nodes: every node on the boundary of the meshed region
    e, key = _edge_keys(tri)
    _, idx, counts = np.unique(key, return_index=True, return_counts=True)
    bnd = np.zeros(len(p), dtype=bool)
    bnd[e[idx[counts == 1]].ravel()] = True
    bnd |= on_poly
    return p, tri.astype(np.int64), bnd, h


# ---------------------------------------------------------------------------
# Finite elements
# ---------------------------------------------------------------------------

def assemble_p1(p: np.ndarray, tri: np.ndarray):
    """P1 stiffness K_ij = int grad phi_i . grad phi_j and mass M_ij = int phi_i phi_j."""
    x = p[tri]
    X, Y = x[:, :, 0], x[:, :, 1]
    b = np.stack([Y[:, 1] - Y[:, 2], Y[:, 2] - Y[:, 0], Y[:, 0] - Y[:, 1]], axis=1)
    c = np.stack([X[:, 2] - X[:, 1], X[:, 0] - X[:, 2], X[:, 1] - X[:, 0]], axis=1)
    area = 0.5 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    Ke = (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) / (4.0 * area)[:, None, None]
    Mloc = (np.ones((3, 3)) + np.eye(3)) / 12.0
    Me = area[:, None, None] * Mloc[None, :, :]
    rows = np.repeat(tri, 3, axis=1).ravel()
    cols = np.tile(tri, (1, 3)).ravel()
    n = len(p)
    K = sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(n, n)).tocsr()
    M = sp.coo_matrix((Me.ravel(), (rows, cols)), shape=(n, n)).tocsr()
    return K, M, area


def lanczos_shift_invert(K, M, k: int, tol: float = 1e-10, seed: int = 0):
    """Lowest k eigenpairs of K v = w M v for sparse symmetric positive definite K, M.

    Lanczos iteration for the operator A = K^{-1} M, which is self-adjoint in the
    M-inner product and whose largest eigenvalues 1/w correspond to the smallest w.
    Full reorthogonalisation; the Krylov dimension is enlarged until the Ritz
    residuals |beta_m s_m| are below tol * theta for all k wanted pairs.
    Used when ARPACK (eigsh) is unavailable; needs only numpy and SuperLU.
    """
    from scipy.sparse.linalg import splu
    n = K.shape[0]
    lu = splu(K.tocsc())
    M = M.tocsr()
    rng = np.random.default_rng(seed)
    m = min(n, max(2 * k + 20, k + 40))
    while True:
        Q = np.zeros((n, m))
        MQ = np.zeros((n, m))
        alpha = np.zeros(m)
        beta = np.zeros(m)
        q = rng.standard_normal(n)
        Mq = M @ q
        nq = math.sqrt(float(q @ Mq))
        Q[:, 0], MQ[:, 0] = q / nq, Mq / nq
        b_last = 0.0
        for j in range(m):
            w = lu.solve(MQ[:, j])
            h = MQ[:, :j + 1].T @ w
            w -= Q[:, :j + 1] @ h
            h2 = MQ[:, :j + 1].T @ w           # second pass for orthogonality
            w -= Q[:, :j + 1] @ h2
            alpha[j] = h[j] + h2[j]
            Mw = M @ w
            b = math.sqrt(max(float(w @ Mw), 0.0))
            if j == m - 1:
                b_last = b
                break
            if b <= 1e-12 * max(abs(alpha[j]), 1e-300):
                # invariant subspace found: continue with a fresh orthogonal direction
                w = rng.standard_normal(n)
                for _ in range(2):
                    w -= Q[:, :j + 1] @ (MQ[:, :j + 1].T @ w)
                Mw = M @ w
                nw = math.sqrt(float(w @ Mw))
                beta[j] = 0.0
                Q[:, j + 1], MQ[:, j + 1] = w / nw, Mw / nw
            else:
                beta[j] = b
                Q[:, j + 1], MQ[:, j + 1] = w / b, Mw / b
        T = np.diag(alpha) + np.diag(beta[:m - 1], 1) + np.diag(beta[:m - 1], -1)
        theta, S = np.linalg.eigh(T)
        idx = np.argsort(-theta)[:k]
        theta, S = theta[idx], S[:, idx]
        resid = np.abs(b_last * S[-1, :])
        if m >= n or np.all(resid <= tol * np.abs(theta)):
            return 1.0 / theta, Q @ S
        m = min(n, int(1.6 * m) + 10)


def _lowest_eigenpairs(Kf, Mf, k: int):
    """Returns (w, V, method)."""
    nf = Kf.shape[0]
    if nf <= 600:
        w, V = scipy.linalg.eigh(Kf.toarray(), Mf.toarray())
        return w[:k], V[:, :k], "dense LAPACK"
    # The compiled solver (kac_core: WebAssembly in the browser, a shared library
    # natively), if it is there; otherwise scipy as before.
    try:
        import kac_core
        r = kac_core.lowest_eigenpairs(Kf, Mf, k)
        if r is not None:
            return r[0], r[1], f"C++ shift-invert Lanczos ({kac_core.backend})"
    except ImportError:
        pass
    except Exception as err:                              # fall back to scipy
        print(f"kac_core eigensolver failed ({err}); using scipy", file=sys.stderr)
    try:
        if eigsh is None:
            raise ImportError("ARPACK not available")
        w, V = eigsh(Kf, k=k, M=Mf, sigma=0.0, which="LM")
        return w, V, "ARPACK shift-invert"
    except Exception:
        w, V = lanczos_shift_invert(Kf, Mf, k)
        return w, V, "Lanczos shift-invert"


def dirichlet_modes(vertices, n_modes: int = 40, target_nodes: int = 4000,
                    method: str = "auto") -> dict:
    """Mesh the drum (a vertex list, a parse_shape spec or a Shape) and compute its
    lowest Dirichlet eigenpairs.

    Returns a dict with the mesh, the eigenvalues omega_n (-Delta u_n = omega_n u_n)
    and the eigenfunctions sampled at the mesh nodes (zero on the boundary),
    normalised so that int u_m u_n dx = delta_mn.
    """
    t0 = time.perf_counter()
    shape = vertices if isinstance(vertices, Shape) else parse_shape(vertices)
    P = shape.outer
    n_modes = int(max(1, min(int(n_modes), 400)))
    target_nodes = int(max(200, min(int(target_nodes), 60000)))

    p, tri, bnd, h = mesh_polygon(shape if not shape.is_polygon else P, target_nodes)
    t_mesh = time.perf_counter() - t0

    K, M, area = assemble_p1(p, tri)
    free = np.flatnonzero(~bnd)
    nf = len(free)
    if nf < 3:
        raise PolygonError("the mesh has too few interior nodes; increase the resolution")
    Kf = K[free][:, free].tocsc()
    Mf = M[free][:, free].tocsc()

    k = min(n_modes, nf - 2)
    if method == "lanczos":
        w, V = lanczos_shift_invert(Kf, Mf, k)
        method = "Lanczos shift-invert"
    else:
        w, V, method = _lowest_eigenpairs(Kf, Mf, k)
    order = np.argsort(w)
    w = w[order]
    V = V[:, order]

    # M-orthonormalise (eigsh already does; this guards round-off) and fix signs
    U = np.zeros((k, len(p)))
    for j in range(k):
        v = V[:, j]
        v = v / math.sqrt(float(v @ (Mf @ v)))
        if v[np.argmax(np.abs(v))] < 0:
            v = -v
        U[j, free] = v
    t_total = time.perf_counter() - t0

    if shape.is_polygon:
        outline = P
    else:                                 # the outer boundary at about 512 points, corners kept
        c0 = shape.corners[0]
        outline = _resample_loop(P, c0, Shape([P], [c0]).perimeter / 512)
    return {
        "polygon": P,                     # the outer boundary (the polygon itself for polygons)
        "outline": outline,               # the outer boundary for comparisons (align_to)
        "loops": shape.loops,             # every boundary loop, outer first (oriented)
        "is_polygon": shape.is_polygon,
        "nodes": p,
        "triangles": tri,
        "boundary": bnd,
        "eigenvalues": w,
        "modes": U,
        "h": h,
        "area": float(abs(shape.area)),
        "mesh_area": float(area.sum()),
        "perimeter": shape.perimeter,
        "time_mesh": t_mesh,
        "time_total": t_total,
        "eigensolver": method,
    }


# ---------------------------------------------------------------------------
# The quartic vertex
# ---------------------------------------------------------------------------

def nodal_weights(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Quadrature weights at the nodes: one third of the area of every triangle
    containing the node (the row sums of the P1 mass matrix). With them,
    int f dx ~ sum_x w_x f(x), exact for piecewise-linear f."""
    x = p[tri]
    area = 0.5 * np.abs((x[:, 1, 0] - x[:, 0, 0]) * (x[:, 2, 1] - x[:, 0, 1]) -
                        (x[:, 1, 1] - x[:, 0, 1]) * (x[:, 2, 0] - x[:, 0, 0]))
    w = np.zeros(len(p))
    np.add.at(w, tri.ravel(), np.repeat(area / 3.0, 3))
    return w


def vertex_tensor(modes: np.ndarray, weights: np.ndarray, coupling: float = 1.0,
                  n: int | None = None, chunk_entries: int = 10_000_000) -> np.ndarray:
    """Lambda_ijkl = coupling * int u_i u_j u_k u_l dx for i, j, k, l < n.

    The integral uses the nodal quadrature, so that
        Lambda = coupling * sum_x w_x v_x (x) v_x (x) v_x (x) v_x,   v_x = (u_1(x), ..., u_n(x)),
    a finite orthogonal-type decomposition, and the contraction
    sum_ijk Lambda_ijkl a_i a_j a_k equals coupling * sum_x w_x u_l(x) phi(x)^3 with
    phi = sum a_n u_n exactly (this is what the browser uses for the dynamics).

    Returned as the pair matrix C[(ij), (kl)], i <= j, k <= l, in numpy's
    triu_indices order: the full symmetric tensor without its 24-fold repetition.
    reconstruct.from_pair_matrix converts back for small n.

    C = Z^T Z with Z[x, (ij)] = sqrt(w_x) u_i(x) u_j(x), accumulated over blocks of
    nodes by the BLAS symmetric rank-k update (dsyrk), which computes one triangle
    (half the work of a general product) in place. Under Pyodide this matters:
    numpy's own matrix product is not BLAS-backed there and is ~10x slower than
    scipy's OpenBLAS.
    """
    U = modes if n is None else modes[:n]
    N = U.shape[0]
    iu, ju = np.triu_indices(N)
    P = len(iu)
    used = np.flatnonzero((weights > 0) & np.any(U != 0, axis=0))
    chunk = max(64, int(chunk_entries // max(P, 1)))
    syrk = getattr(scipy.linalg.blas, "dsyrk", None)
    C = np.zeros((P, P), order="F")
    for s in range(0, len(used), chunk):
        idx = used[s:s + chunk]
        Uc = U[:, idx]
        Zt = Uc[iu] * Uc[ju]                       # (P, m): rows are the pair products
        Zt *= np.sqrt(weights[idx])
        if syrk is not None:                       # C += Zt Zt^T, upper triangle
            C = syrk(1.0, Zt.T, beta=1.0, c=C, trans=1, lower=0, overwrite_c=1)
        else:
            C += Zt @ Zt.T
    if syrk is not None:
        _fill_lower(C)
    C *= coupling
    return C.T                                     # symmetric; C-ordered view


def cubic_vertex(modes: np.ndarray, weights: np.ndarray, coupling: float = 1.0,
                 n: int | None = None, m: int | None = None, chunk_entries: int = 10_000_000) -> np.ndarray:
    """Lambda_ijm = coupling * int u_i u_j u_m dx (the phi^3 vertex) for i <= j < n and
    m < m, as a matrix L3[(ij), m] with the pairs in numpy's triu_indices order.

    Same nodal quadrature as vertex_tensor: L3 = Z^T U_m^T with Z[x, (ij)] =
    w_x u_i(x) u_j(x), accumulated over blocks of nodes with BLAS dgemm.
    """
    N = modes.shape[0] if n is None else int(n)
    M = modes.shape[0] if m is None else int(m)
    U = modes[:max(N, M)]
    iu, ju = np.triu_indices(N)
    P = len(iu)
    used = np.flatnonzero((weights > 0) & np.any(U != 0, axis=0))
    chunk = max(64, int(chunk_entries // max(P, 1)))
    gemm = getattr(scipy.linalg.blas, "dgemm", None)
    out = np.zeros((P, M), order="F")
    for s in range(0, len(used), chunk):
        idx = used[s:s + chunk]
        Uc = U[:, idx]
        Zt = Uc[:N][iu] * Uc[:N][ju]                # (P, c): the pair products
        Zt *= weights[idx]
        if gemm is not None:                        # out += Zt Uc[:M]^T
            out = gemm(1.0, Zt, Uc[:M], beta=1.0, c=out, trans_b=1, overwrite_c=1)
        else:
            out += Zt @ Uc[:M].T
    out *= coupling
    return out


def _fill_lower(C: np.ndarray, block: int = 512) -> None:
    """Copy the upper triangle of a square matrix into its lower triangle, in place
    and by blocks (no full-size temporary)."""
    P = C.shape[0]
    for s in range(0, P, block):
        e = min(s + block, P)
        D = C[s:e, s:e]
        C[s:e, s:e] = np.triu(D) + np.triu(D, 1).T
        C[e:, s:e] = C[s:e, e:].T


# ---------------------------------------------------------------------------
# JSON interface shared by serve.py and the in-browser (Pyodide) engine
# ---------------------------------------------------------------------------

def _b64(a: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


_CACHE: dict = {}          # last solutions, for reconstruct requests
_RECON: dict = {}          # last reconstructions' data, for polygon-fit requests
_NEXT_ID = [1]


def _remember(key, r) -> int:
    sid = _NEXT_ID[0]
    _NEXT_ID[0] += 1
    _CACHE[sid] = (key, r)
    for old in sorted(_CACHE)[:-3]:       # keep the three most recent
        del _CACHE[old]
    return sid


def solve_payload(payload: dict) -> dict:
    """Solve a request {domain (or vertices), n_modes, target_nodes} and return a JSON-able
    dict (see parse_shape for the drum).

    Mesh nodes, triangles, quadrature weights and modes are little-endian binary
    arrays in base64.
    """
    spec = payload.get("domain") or payload.get("vertices", [])
    target = int(payload.get("target_nodes", 4000))
    r = dirichlet_modes(spec, n_modes=payload.get("n_modes", 40), target_nodes=target)
    r["weights"] = nodal_weights(r["nodes"], r["triangles"])
    sid = _remember((_shape_key(spec), target), r)
    k, n = r["modes"].shape
    return {
        "solution_id": sid,
        "weights": _b64(r["weights"], "<f4"),        # nodal quadrature weights w_x
        "polygon": r["polygon"].tolist(),
        "loops": [L.tolist() for L in r["loops"]],
        "n_nodes": int(n),
        "n_triangles": int(len(r["triangles"])),
        "n_modes": int(k),
        "nodes": _b64(r["nodes"], "<f4"),            # n x 2, row-major
        "triangles": _b64(r["triangles"], "<u4"),    # m x 3, row-major
        "boundary": r["boundary"].astype(int).tolist(),
        "eigenvalues": r["eigenvalues"].tolist(),    # omega_n, -Delta u = omega u
        "modes": _b64(r["modes"], "<f4"),            # k x n, row-major
        "h": r["h"],
        "area": r["area"],
        "mesh_area": r["mesh_area"],
        "perimeter": r["perimeter"],
        "time_mesh": r["time_mesh"],
        "time_total": r["time_total"],
        "eigensolver": r["eigensolver"],
    }


def reconstruct_payload(payload: dict) -> dict:
    """Compute the vertex tensor of a solved drum and reconstruct the drum from it.

    Request: {solution_id, domain (or vertices), target_nodes, n_lambda, coupling}. The
    reconstruction (reconstruct.py) receives only the eigenvalues and Lambda.
    The comparison with the original polygon (align_to) is done afterwards and
    is reported separately.
    """
    import reconstruct as rc
    return rc._run_sync(reconstruct_payload_async(payload))


async def reconstruct_payload_async(payload: dict, ops=None) -> dict:
    """reconstruct_payload, with the large matrix steps (Lambda, C @ Omega, the power
    iteration) done by ops: reconstruct.LocalOps (numpy, the default) or, in the
    browser, kac_core.PoolOps (a pool of Web Workers). Same result either way.

    power = 4 (the default): the data are omega and Lambda_ijkl. power = 3: the data are
    omega and the cubic vertex Lambda_ijm, i, j < N, m < M = contract * N (at most 400);
    the reconstruction contracts it over m to the quartic pair matrix with coupling
    lambda^2 (reconstruct.contract_cubic) and returns lambda = sqrt of that (lambda > 0
    by convention: odd-p data fix lambda only up to its sign)."""
    import reconstruct as rc
    ops = ops or rc.LocalOps()
    t0 = time.perf_counter()
    spec = payload.get("domain") or payload.get("vertices", [])
    target = int(payload.get("target_nodes", 4000))
    n_lam = int(max(10, min(int(payload.get("n_lambda", 60)), 200)))
    coupling = float(payload.get("coupling", 1.0))
    if not coupling > 0:
        raise PolygonError("the coupling lambda must be positive")
    power = int(payload.get("power", 4))
    if power not in (3, 4):
        raise PolygonError("the interaction must be phi^3 or phi^4")
    contract = int(payload.get("contract", 2))
    if power == 3 and contract not in (1, 2, 4):
        raise PolygonError("the contracted index runs to N, 2N or 4N")
    M = min(contract * n_lam, 400) if power == 3 else n_lam
    key = (_shape_key(spec), target)
    entry = _CACHE.get(payload.get("solution_id"))
    r = entry[1] if entry and entry[0] == key else None
    # about 60 nodes per mode keeps ~14 nodes per wavelength at omega_N (and 30 at
    # omega_M for the contracted index of the cubic vertex)
    target_lam = max(target, 60 * n_lam, 30 * M if power == 3 else 0)
    if r is None or r["modes"].shape[0] < M or target_lam > target:
        r = dirichlet_modes(spec, n_modes=M, target_nodes=target_lam)
        r["weights"] = nodal_weights(r["nodes"], r["triangles"])
    n_lam = min(n_lam, r["modes"].shape[0])
    M = min(M, r["modes"].shape[0])
    omega = r["eigenvalues"][:n_lam]
    iu, ju = np.triu_indices(n_lam)
    dpos = np.flatnonzero(iu == ju)
    if power == 3:
        L3 = cubic_vertex(r["modes"], r["weights"], coupling, n=n_lam, m=M)   # the data
        n_entries = int(L3.size)
        Lnn = L3[dpos, :n_lam].copy()                # Lambda_nnm, kept for the polygon fit
        t_data = time.perf_counter() - t0
        Lam = rc.contract_cubic(L3)                  # part of the reconstruction (data only)
        del L3
    else:
        if hasattr(ops, "vertex_tensor"):
            Lam = await ops.vertex_tensor(r["modes"], r["weights"], coupling, n_lam)
        else:
            Lam = vertex_tensor(r["modes"], r["weights"], coupling, n=n_lam)
        t_data = time.perf_counter() - t0
        n_entries = int(Lam.size)
        Lnn = Lam[np.ix_(dpos, dpos)].copy()         # Lambda_nnmm, kept for the polygon fit
    out = await rc.reconstruct_async(omega, Lam, overwrite=True, ops=ops)  # data only: (omega, Lambda)
    del Lam
    if power == 3:                                   # the contraction carries lambda^2
        out["coupling"] = math.sqrt(max(out["coupling"], 0.0))
    al = rc.align_to(r["outline"], out["boundary"], out["points"])
    diam = _diameter(r["outline"])
    Rm, c, tr = al["rotation"], al["center"], al["translation"]
    place = lambda Z: ((np.asarray(Z) - c) @ Rm.T + tr).tolist()
    # what the polygon fit may use: the data (omega, Lambda_nnmm, coupling estimate) and the
    # reconstructed curve; the original polygon only for the comparison afterwards
    rid = _NEXT_ID[0]
    _NEXT_ID[0] += 1
    _RECON[rid] = {"omega": omega.copy(), "Lnn": Lnn, "coupling": out["coupling"], "power": power,
                   "curve": out["boundary"], "target_nodes": int(target_lam),
                   "original": r["outline"], "original_is_polygon": bool(r["is_polygon"])}
    for old in sorted(_RECON)[:-3]:
        del _RECON[old]
    return {
        "recon_id": rid,
        "n_lambda": n_lam,
        "power": power,
        "contract_m": int(M) if power == 3 else None,   # phi^3: the third index runs to M
        "n_entries": n_entries,
        "omega_max": float(omega[-1]),
        "coupling": coupling,
        "coupling_estimate": out["coupling"],
        "points": out["points"].tolist(),               # reconstructed chart (as the data give it)
        "radii": out["radii"].tolist(),
        "boundaries": [P.tolist() for P in out["boundaries"]],
        "aligned_points": place(out["points"]),         # after the best rigid motion onto the original
        "aligned_boundaries": [place(P) for P in out["boundaries"]],
        "rotation": Rm.tolist(), "center": c.tolist(), "translation": tr.tolist(),
        "reflected": al["reflected"],
        "hausdorff": al["hausdorff"],
        "mean_distance": al["mean_distance"],
        "diameter": diam,
        "area": out["area"], "area_true": r["area"],
        "perimeter": out["perimeter"], "perimeter_true": r["perimeter"],
        "resolution": out["resolution"],
        "n_points": out["n_points"],
        "n_components": out["n_components"],
        "embedding_rms": out["embedding_rms"],
        "uncertainty": (out["uncertainty"] / out["resolution"]).tolist(),   # in wavelengths
        "uncertain": out["uncertain"].tolist(),
        "n_uncertain": int(out["uncertain"].sum()),
        "ambiguous": out["ambiguous"],
        "time_data": t_data,
        "time_reconstruct": out["timings"]["total"],
        "compute": {                                     # what did the work (shown on hover)
            "lambda": "BLAS (cubic vertex)" if power == 3 else
                      getattr(ops, "label", "numpy") if hasattr(ops, "vertex_tensor") else "numpy (BLAS)",
            "states": getattr(ops, "label", "numpy"),
            "embedding": "numpy (the C++ core failed)" if rc._core_failed else
                         "C++" if rc._core is not None and rc._core.available() else "numpy",
        },
    }


def fitpoly_payload(payload: dict) -> dict:
    """Best-fit polygon to the data of a previous reconstruction (polyfit.py).

    Request: {recon_id, n_vertices (optional; omitted or "auto" chooses it)}. The fit
    sees only omega, Lambda_nnmm, the coupling estimate and the reconstructed curve.
    The comparison with the original polygon (align_to) is done afterwards.
    """
    import polyfit
    import reconstruct as rc
    entry = _RECON.get(payload.get("recon_id"))
    if entry is None:
        raise PolygonError("reconstruct the drum first (the reconstruction is no longer cached)")
    nv = payload.get("n_vertices", "auto")
    nv = None if nv in (None, "auto", "", 0) else int(nv)
    if nv is not None and not 3 <= nv <= 30:
        raise PolygonError("the number of vertices must be between 3 and 30")
    f = polyfit.fit_polygon(entry["omega"], entry["Lnn"], entry["coupling"], entry["curve"],
                            entry["target_nodes"], n_fit=min(60, len(entry["omega"])), vertices=nv,
                            power=entry.get("power", 4))
    P = f["polygon"]
    orig = entry["original"]
    al = rc.align_to(orig, P, dense=2000)
    Rm, c, tr = al["rotation"], al["center"], al["translation"]
    Pa = (P - c) @ Rm.T + tr
    diam = _diameter(orig)
    is_poly = entry.get("original_is_polygon", True)
    vdist = np.min(np.hypot(*(Pa[:, None, :] - orig[None, :, :]).transpose(2, 0, 1)), axis=1) if is_poly else None
    return {
        "polygon": P.tolist(),                          # in the reconstructed chart
        "aligned_polygon": Pa.tolist(),                 # after the best rigid motion onto the original
        "rotation": Rm.tolist(), "center": c.tolist(), "translation": tr.tolist(),
        "reflected": al["reflected"],
        "n_vertices": f["n_vertices"],
        "vertices_fixed": nv is not None,
        "n_vertices_original": int(len(orig)) if is_poly else None,   # None: not a polygon
        "angles": f["angles"].tolist(),
        "rms_mismatch": f["rms_mismatch"],
        "max_mismatch": f["max_mismatch"],
        "vertex_mismatch": f["vertex_mismatch"],
        "accuracy_eigenvalues": f["accuracy_eigenvalues"],
        "accuracy_vertex": f["accuracy_vertex"],
        "consistent": f["consistent"],
        "coupling_fit": f["coupling"],
        "coupling_estimate": f["coupling_estimate"],
        "trials": {str(k): v for k, v in f["trials"].items()},
        "n_eigenvalues": f["n_eigenvalues"],
        "n_vertex_entries": f["n_vertex_entries"],
        "power": f["power"],
        "hausdorff": al["hausdorff"],
        "mean_distance": al["mean_distance"],
        "vertex_error": float(vdist.max()) if is_poly else None,   # fitted vertex to nearest original vertex
        "diameter": diam,
        "time": f["time"],
    }


def fitpoly_json(request_json: str) -> str:
    import json
    try:
        return json.dumps(fitpoly_payload(json.loads(request_json)))
    except PolygonError as e:
        return json.dumps({"error": str(e)})
    except Exception as e:
        import traceback
        return json.dumps({"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})


async def reconstruct_json_async(request_json: str) -> str:
    """reconstruct_json for the browser: the large steps go to the Web Worker pool
    (kac_core.pool_ops) if it is running, otherwise everything runs here as before."""
    import json
    try:
        try:
            import kac_core
            ops = kac_core.pool_ops()
        except ImportError:
            kac_core, ops = None, None
        payload = json.loads(request_json)
        if ops is not None:
            try:
                return json.dumps(await reconstruct_payload_async(payload, ops=ops))
            except kac_core.PoolError as err:         # the pool failed: do it all here instead
                print(f"worker pool failed ({err}); reconstructing without it", file=sys.stderr)
        return json.dumps(await reconstruct_payload_async(payload))
    except PolygonError as e:
        return json.dumps({"error": str(e)})
    except Exception as e:
        import traceback
        return json.dumps({"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})


def reconstruct_json(request_json: str) -> str:
    import json
    try:
        return json.dumps(reconstruct_payload(json.loads(request_json)))
    except PolygonError as e:
        return json.dumps({"error": str(e)})
    except Exception as e:
        import traceback
        return json.dumps({"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})


def solve_json(request_json: str) -> str:
    """String-in, string-out wrapper used from JavaScript; errors become {"error": ...}."""
    import json
    try:
        return json.dumps(solve_payload(json.loads(request_json)))
    except PolygonError as e:
        return json.dumps({"error": str(e)})
    except Exception as e:  # report anything else to the page
        import traceback
        return json.dumps({"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})


if __name__ == "__main__":
    # quick accuracy check against exact eigenvalues
    sq = [[0, 0], [1, 0], [1, 1], [0, 1]]
    exact = sorted(math.pi ** 2 * (m * m + n * n) for m in range(1, 8) for n in range(1, 8))[:8]
    for N in (2000, 8000):
        r = dirichlet_modes(sq, 8, N)
        rel = (r["eigenvalues"] - np.array(exact)) / np.array(exact)
        print(f"unit square, {len(r['nodes'])} nodes: rel. errors", np.round(rel, 4))
    r = dirichlet_modes(sq, 8, 8000, method="lanczos")
    rel = (r["eigenvalues"] - np.array(exact)) / np.array(exact)
    print(f"unit square, {len(r['nodes'])} nodes, Lanczos fallback: rel. errors", np.round(rel, 4))
    L = [[-1, -1], [1, -1], [1, 0], [0, 0], [0, 1], [-1, 1]]
    for N in (2000, 8000, 30000):
        r = dirichlet_modes(L, 3, N)
        print(f"L-shape, {len(r['nodes'])} nodes: omega_1 = {r['eigenvalues'][0]:.4f} "
              f"(reference 9.6397), time {r['time_total']:.2f}s")

    # reconstruction of the L-shape from (omega, Lambda) with N = 60 and 80 modes
    for n_lam in (60, 80):
        res = reconstruct_payload({"vertices": L, "target_nodes": 6000, "n_lambda": n_lam, "coupling": 2.5})
        print(f"L-shape reconstructed from N = {n_lam} modes: lambda_hat = {res['coupling_estimate']:.4f} "
              f"(lambda = 2.5), Hausdorff {res['hausdorff']:.3f} = {res['hausdorff'] / res['diameter']:.3f} diam, "
              f"area ratio {res['area'] / res['area_true']:.3f}, {res['time_data'] + res['time_reconstruct']:.1f}s")
