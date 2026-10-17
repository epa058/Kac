"""
Dirichlet eigenmodes of a planar polygon.

Pipeline
--------
1. ``validate_polygon``  checks that the vertex list is a simple polygon of
   positive area and returns it counter-clockwise.
2. ``mesh_polygon``      builds a triangular mesh: boundary nodes spaced ~h along
   each edge, a hexagonal lattice of interior nodes, scipy Delaunay, removal of
   triangles that are not inside the polygon, and a few rounds of Laplacian
   smoothing with re-triangulation.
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
import time

import numpy as np
import scipy.linalg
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


def _chunked(fn):
    """Apply fn to blocks of points so that temporaries stay ~ (block x edges) small."""
    def wrapper(pts, P, *args):
        step = max(1, int(2_000_000 // max(len(P), 1)))
        if len(pts) <= step:
            return fn(pts, P, *args)
        return np.concatenate([fn(pts[i:i + step], P, *args) for i in range(0, len(pts), step)])
    wrapper.__doc__ = fn.__doc__
    return wrapper


@_chunked
def points_in_polygon(pts: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Even-odd rule, vectorised over points."""
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    x1, y1 = P[:, 0][None, :], P[:, 1][None, :]
    Q = np.roll(P, -1, axis=0)
    x2, y2 = Q[:, 0][None, :], Q[:, 1][None, :]
    cond = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    crossings = cond & (x < xint)
    return (np.count_nonzero(crossings, axis=1) % 2) == 1


@_chunked
def boundary_distance(pts: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Euclidean distance from each point to the polygon boundary."""
    A = P[None, :, :]
    B = np.roll(P, -1, axis=0)[None, :, :]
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
    a = ends[:, None, 0:2]
    b = ends[:, None, 2:4]
    c = P[None, :, :]
    d = np.roll(P, -1, axis=0)[None, :, :]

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


def mesh_polygon(P: np.ndarray, target_nodes: int = 4000, smooth_iters: int = 6):
    """Triangulate the CCW simple polygon P.

    Returns (nodes, triangles, boundary_mask, h).
    """
    A = signed_area(P)
    h = math.sqrt(2.0 * A / (math.sqrt(3.0) * max(int(target_nodes), 50)))

    for _attempt in range(6):
        bpts = _boundary_points(P, h)
        lat = _hex_lattice(P, h)
        sd = signed_distance(lat, P)
        ipts = lat[sd < -0.55 * h]
        if len(ipts) >= 30:
            break
        h /= 1.6            # very thin polygon: refine until it has an interior
    nb = len(bpts)
    p = np.vstack([bpts, ipts])

    tri = _inside_triangles(p, Delaunay(p).simplices, P, h, nb)

    # Laplacian smoothing of the interior nodes, with re-triangulation
    for _ in range(smooth_iters):
        n = len(p)
        e = _edges_of(tri)
        Adj = sp.coo_matrix((np.ones(2 * len(e)),
                             (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                            shape=(n, n)).tocsr()
        deg = np.asarray(Adj.sum(axis=1)).ravel()
        movable = np.arange(n) >= nb
        movable &= deg > 0
        newp = p.copy()
        newp[movable] = (Adj @ p)[movable] / deg[movable, None]
        ok = signed_distance(newp[movable], P) < -0.25 * h
        idx = np.flatnonzero(movable)
        p[idx[ok]] = newp[idx[ok]]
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
    """Mesh the polygon and compute its lowest Dirichlet eigenpairs.

    Returns a dict with the mesh, the eigenvalues omega_n (-Delta u_n = omega_n u_n)
    and the eigenfunctions sampled at the mesh nodes (zero on the boundary),
    normalised so that int u_m u_n dx = delta_mn.
    """
    t0 = time.perf_counter()
    P = validate_polygon(vertices)
    n_modes = int(max(1, min(int(n_modes), 400)))
    target_nodes = int(max(200, min(int(target_nodes), 60000)))

    p, tri, bnd, h = mesh_polygon(P, target_nodes)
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

    perim = float(np.sum(np.hypot(*(np.roll(P, -1, axis=0) - P).T)))
    return {
        "polygon": P,
        "nodes": p,
        "triangles": tri,
        "boundary": bnd,
        "eigenvalues": w,
        "modes": U,
        "h": h,
        "area": float(abs(signed_area(P))),
        "mesh_area": float(area.sum()),
        "perimeter": perim,
        "time_mesh": t_mesh,
        "time_total": t_total,
        "eigensolver": method,
    }


# ---------------------------------------------------------------------------
# JSON interface shared by serve.py and the in-browser (Pyodide) engine
# ---------------------------------------------------------------------------

def _b64(a: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


def solve_payload(payload: dict) -> dict:
    """Solve a request {vertices, n_modes, target_nodes} and return a JSON-able dict.

    Mesh nodes, triangles and modes are little-endian binary arrays in base64.
    """
    r = dirichlet_modes(payload.get("vertices", []),
                        n_modes=payload.get("n_modes", 40),
                        target_nodes=payload.get("target_nodes", 4000))
    k, n = r["modes"].shape
    return {
        "polygon": r["polygon"].tolist(),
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
