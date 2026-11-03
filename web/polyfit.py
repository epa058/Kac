"""
Best-fit polygon to the data (omega, Lambda).

The reconstruction in reconstruct.py uses the data alone and is limited by the
resolution 2 pi / sqrt(omega_N). If the drum is *assumed* to be a polygon, its
vertices can be fitted to the data far more precisely: candidate polygons are
solved with the same finite-element model as solver.py, and their vertices are
adjusted until the candidate's eigenvalues match omega_1 ... omega_N
(Levenberg-Marquardt). This is the scheme of Aasen, Bhamre and Kempf, "Shape from
sound" (arXiv:1212.5297): a finite-parameter shape family, spectral data, a Jacobian
from first-order perturbation theory. Here the vertex enters twice: the
starting polygon comes from the data-only reconstruction (points from Lambda), and
the fitted polygon is checked against the gauge-invariant entries
Lambda_nnmm = lambda int u_n^2 u_m^2, which a spectrally equivalent but different
polygon would not reproduce.

The extra precision comes from the polygon assumption, not from the data alone.
The assumption is tested by the fit itself: the number of vertices V is the
smallest for which adding a vertex no longer improves the fit, and the eigenvalue
mismatch is reported next to the discretisation error of the finite-element model,
which sets the attainable accuracy.

Only (omega, Lambda) and the reconstructed curve are used; never the mesh, the
eigenfunctions or the polygon of the drum that produced the data.
"""

from __future__ import annotations

import math
import time

import numpy as np

import solver
import reconstruct as rc


# ---------------------------------------------------------------------------
# Candidate polygons: one mesh, deformed with the vertices
# ---------------------------------------------------------------------------

def mean_value_coordinates(X: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Mean value coordinates (Floater 2003) of points X with respect to the polygon P:
    smooth weights with sum_v w_v(x) P_v = x, so a mesh can follow its polygon."""
    D = P[None, :, :] - X[:, None, :]
    r = np.linalg.norm(D, axis=2)
    Dn = np.roll(D, -1, axis=1)
    a = np.arctan2(D[..., 0] * Dn[..., 1] - D[..., 1] * Dn[..., 0], (D * Dn).sum(2))
    t = np.tan(a / 2)
    w = (np.roll(t, 1, axis=1) + t) / r
    return w / w.sum(1, keepdims=True)


class DeformedMesh:
    """The mesh of a polygon P0, carried along to any polygon with the same number of
    vertices: nodes on an edge stay on that edge at the same fraction, the others move
    with mean value coordinates. Node positions are linear in the vertices,
    p = Phi P, which makes the eigenvalues smooth functions of the vertices."""

    def __init__(self, P0: np.ndarray, target_nodes: int):
        P0 = np.asarray(P0, dtype=float)
        if solver.signed_area(P0) <= 0:
            raise ValueError("the polygon must be counter-clockwise")
        p, tri, bnd, h = solver.mesh_polygon(P0, target_nodes)
        V, n = len(P0), len(p)
        Phi = np.zeros((n, V))
        A, B = P0, np.roll(P0, -1, axis=0)
        AB = B - A
        ib = np.flatnonzero(bnd)
        X = p[ib]
        s = np.clip(((X[:, None, :] - A[None]) * AB[None]).sum(2) / (AB ** 2).sum(1)[None], 0.0, 1.0)
        d = np.linalg.norm(X[:, None, :] - (A[None] + s[..., None] * AB[None]), axis=2)
        e = d.argmin(1)
        on = d[np.arange(len(ib)), e] < 1e-9 * h          # on the polygon (others: boundary of the meshed region)
        ib, e, s = ib[on], e[on], s[np.arange(len(X)), e][on]
        Phi[ib, e] = 1.0 - s
        Phi[ib, (e + 1) % V] += s
        ii = np.setdiff1d(np.arange(n), ib)
        Phi[ii] = mean_value_coordinates(p[ii], P0)
        self.Phi, self.tri, self.bnd, self.V = Phi, tri, bnd, V
        self.free = np.flatnonzero(~bnd)
        self.tri_used = tri[~np.all(bnd[tri], axis=1)]   # triangles with only Dirichlet nodes do not enter

    def nodes(self, P: np.ndarray) -> np.ndarray:
        return self.Phi @ P


def solve(mesh: DeformedMesh, P: np.ndarray, k: int):
    """Lowest k Dirichlet eigenpairs of the deformed mesh. Returns (omega, U, p) with U
    (k x nodes) M-orthonormal, zero on the boundary."""
    p = mesh.nodes(P)
    K, M, area = solver.assemble_p1(p, mesh.tri_used)
    if np.any(area <= 0):
        raise ValueError("the mesh folded over")
    f = mesh.free
    Kf = K[f][:, f].tocsc()
    Mf = M[f][:, f].tocsc()
    w, Vf, _ = solver._lowest_eigenpairs(Kf, Mf, k)
    o = np.argsort(w)
    w, Vf = w[o], Vf[:, o]
    Vf = Vf / np.sqrt(np.einsum('in,in->n', Vf, Mf @ Vf))
    U = np.zeros((len(w), len(p)))
    U[:, f] = Vf.T
    return w, U, p


def eigenvalue_jacobian(mesh: DeformedMesh, p: np.ndarray, w: np.ndarray, U: np.ndarray) -> np.ndarray:
    """d omega_n / d(vertex coordinates), exactly for the discrete problem, from first-order
    perturbation theory: d omega_n = u_n^T (dK - omega_n dM) u_n for M-normalised u_n.

    Per triangle with gradient vector G = sum_j u_j (b_j, c_j) and area A, the form
    u^T (K_e - omega M_e) u = |G|^2 / (4A) - omega A q, q = u^T M_loc u, and
    dA/dx_k = b_k/2, dA/dy_k = c_k/2, dG_x/dy_k = u_{k-1} - u_{k-2},
    dG_y/dx_k = u_{k-2} - u_{k-1}. Returns (k, 2V), columns (x_1, y_1, x_2, ...)."""
    tri = mesh.tri_used
    x = p[tri]
    X, Y = x[:, :, 0], x[:, :, 1]
    b = np.stack([Y[:, 1] - Y[:, 2], Y[:, 2] - Y[:, 0], Y[:, 0] - Y[:, 1]], axis=1)
    c = np.stack([X[:, 2] - X[:, 1], X[:, 0] - X[:, 2], X[:, 1] - X[:, 0]], axis=1)
    A = 0.5 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    Mloc = (np.ones((3, 3)) + np.eye(3)) / 12.0
    n_nodes = len(p)
    idx = tri.ravel().astype(np.intp)          # bincount needs the platform index type (int32 in Pyodide)
    J = np.zeros((len(w), 2 * mesh.V))
    for n in range(len(w)):
        u = U[n][tri]                                         # (T, 3)
        Gx = (u * b).sum(1)
        Gy = (u * c).sum(1)
        G2 = Gx ** 2 + Gy ** 2
        q = np.einsum('tj,jk,tk->t', u, Mloc, u)
        um1 = np.roll(u, 1, axis=1)                           # u_{k-1}
        um2 = np.roll(u, 2, axis=1)                           # u_{k-2}
        dA_x, dA_y = b / 2, c / 2
        coef = (-G2 / (4 * A ** 2) - w[n] * q)[:, None]
        dFx = (Gy[:, None] * (um2 - um1)) / (2 * A[:, None]) + coef * dA_x
        dFy = (Gx[:, None] * (um1 - um2)) / (2 * A[:, None]) + coef * dA_y
        gx = np.bincount(idx, dFx.ravel(), minlength=n_nodes)
        gy = np.bincount(idx, dFy.ravel(), minlength=n_nodes)
        J[n, 0::2] = gx @ mesh.Phi
        J[n, 1::2] = gy @ mesh.Phi
    return J


def vertex_entries(mesh: DeformedMesh, p: np.ndarray, U: np.ndarray, n: int, power: int = 4) -> np.ndarray:
    """int u_i^2 u_j^2 (power 4) or int u_i^2 u_j (power 3) for i, j < n, with the nodal
    quadrature of solver.vertex_tensor and solver.cubic_vertex."""
    wq = solver.nodal_weights(p, mesh.tri_used)
    U2 = U[:n] ** 2
    return (U2 * wq) @ (U[:n] if power == 3 else U2).T


# ---------------------------------------------------------------------------
# Starting polygon from the reconstructed curve
# ---------------------------------------------------------------------------

def _douglas_peucker(pts: np.ndarray, eps: float) -> list:
    if len(pts) < 3:
        return [0, len(pts) - 1]
    a, b = pts[0], pts[-1]
    ab = b - a
    L = float(np.hypot(*ab)) + 1e-300
    d = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / L
    k = int(d.argmax())
    if d[k] > eps:
        left = _douglas_peucker(pts[:k + 1], eps)
        right = _douglas_peucker(pts[k:], eps)
        return left[:-1] + [i + k for i in right]
    return [0, len(pts) - 1]


def initial_polygon(curve: np.ndarray, V: int) -> np.ndarray:
    """A V-gon close to the closed curve: Douglas-Peucker with the tolerance chosen to give
    V vertices, then each edge replaced by the total-least-squares line through the curve
    points nearest to it and consecutive lines intersected (this extrapolates rounded
    corners to sharp ones)."""
    B = rc._resample(np.asarray(curve, dtype=float), 400)
    if solver.signed_area(B) < 0:
        B = B[::-1]
    far = int(np.argmax(np.linalg.norm(B - B.mean(0), axis=1)))
    Bc = np.roll(B, -far, axis=0)
    Bc = np.vstack([Bc, Bc[:1]])
    m = int(np.argmax(np.linalg.norm(Bc - Bc[0], axis=1)))

    def simplify(eps):
        left = _douglas_peucker(Bc[:m + 1], eps)
        right = _douglas_peucker(Bc[m:], eps)
        return (left[:-1] + [i + m for i in right])[:-1]

    lo, hi = 1e-9, float(np.ptp(B, axis=0).max())
    for _ in range(60):
        eps = 0.5 * (lo + hi)
        if len(simplify(eps)) > V:
            lo = eps
        else:
            hi = eps
    P = Bc[simplify(hi)]
    while len(P) < V:                                   # split the longest edge
        k = int(np.argmax(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)))
        P = np.insert(P, k + 1, 0.5 * (P[k] + P[(k + 1) % len(P)]), axis=0)
    for _ in range(20):
        A, Bn = P, np.roll(P, -1, axis=0)
        AB = Bn - A
        s = np.clip(((B[:, None] - A[None]) * AB[None]).sum(2) / np.maximum((AB ** 2).sum(1), 1e-300)[None], 0, 1)
        d = np.linalg.norm(B[:, None] - (A[None] + s[..., None] * AB[None]), axis=2)
        e = d.argmin(1)
        se = s[np.arange(len(B)), e]
        lines = []
        for k in range(len(P)):
            Q = B[(e == k) & (se > 0.1) & (se < 0.9)]
            if len(Q) < 3:
                Q = np.array([A[k], Bn[k]])
            cen = Q.mean(0)
            lines.append((cen, np.linalg.svd(Q - cen)[2][0]))
        Pn = P.copy()
        for k in range(len(P)):
            (c1, u1), (c2, u2) = lines[k - 1], lines[k]
            Mx = np.array([u1, -u2]).T
            if abs(np.linalg.det(Mx)) > 1e-6:
                Pn[k] = c1 + np.linalg.solve(Mx, c2 - c1)[0] * u1
        if not solver.is_simple(Pn) or solver.signed_area(Pn) <= 0 or np.abs(Pn - P).max() < 1e-10:
            break
        P = Pn
    return P


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------

def _usable(P: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(P)) and solver.is_simple(P) and solver.signed_area(P) > 0)


def fit_vertices(omega: np.ndarray, P0: np.ndarray, target_nodes: int,
                 stages=(10, 20, 40, 60), iters: int = 15, max_step: float = 0.05, log=None):
    """Levenberg-Marquardt on the vertices so that the candidate's lowest eigenvalues match
    omega (relative residuals), using the lowest k eigenvalues in turn for each stage k.

    A stage may be given as (k, alpha): the residual then also contains
    sqrt(alpha) (P - P0) / diam, which keeps an early, under-determined stage near the
    starting polygon until the data require otherwise. Steps are limited to max_step
    times the diameter, so the polygon deforms continuously. Returns (P, eigenvalue
    residuals of the last stage)."""
    P = np.asarray(P0, dtype=float).copy()
    anchor = P.ravel().copy()
    mesh = DeformedMesh(P, target_nodes)
    diam = float(np.ptp(P, axis=0).max())
    res = None
    for stage in stages:
        k, alpha = stage if isinstance(stage, tuple) else (stage, 0.0)
        k = min(k, len(omega))
        target = omega[:k]
        sa = math.sqrt(alpha) / diam

        def full(res_w, P):
            return np.r_[res_w, sa * (P.ravel() - anchor)] if alpha > 0 else res_w

        w, U, p = solve(mesh, P, k)
        res = w / target - 1.0
        r = full(res, P)
        mu = 1e-3
        for it in range(iters):
            J = eigenvalue_jacobian(mesh, p, w, U) / target[:, None]
            if alpha > 0:
                J = np.vstack([J, sa * np.eye(J.shape[1])])
            g = J.T @ r
            H = J.T @ J
            accepted = False
            while mu < 1e8:
                dx = -np.linalg.solve(H + mu * np.diag(np.diag(H) + 1e-14 * np.trace(H)), g)
                if np.abs(dx).max() > max_step * diam:
                    mu *= 4
                    continue
                Pn = P + dx.reshape(-1, 2)
                try:
                    if not _usable(Pn):
                        raise ValueError("not simple")
                    wn, Un, pn = solve(mesh, Pn, k)
                    rn_w = wn / target - 1.0
                except (ValueError, RuntimeError, np.linalg.LinAlgError):
                    mu *= 4
                    continue
                rn = full(rn_w, Pn)
                if rn @ rn < r @ r:
                    P, w, U, p, res, r = Pn, wn, Un, pn, rn_w, rn
                    mu = max(mu / 3, 1e-10)
                    accepted = True
                    break
                mu *= 4
            if not accepted:
                break
            step = float(np.abs(dx).max()) / diam
            if step > 0.03 or it % 5 == 4:      # keep the mesh close to the current polygon
                mesh = DeformedMesh(P, target_nodes)
                w, U, p = solve(mesh, P, k)
                res = w / target - 1.0
                r = full(res, P)
            if step < 1e-9:
                break
        if log:
            log(f"    {k} eigenvalues: rms mismatch {math.sqrt(np.mean(res ** 2)):.2e}")
    return P, res


def simple_indices(omega: np.ndarray, rel_gap: float = 1e-2) -> np.ndarray:
    """Eigenvalues separated from both neighbours by a relative gap: for these, Lambda_nnmm
    does not depend on the choice of eigenbasis (only on signs, which cancel)."""
    gap = np.r_[np.inf, np.diff(omega)] / omega
    return (gap > rel_gap) & (np.r_[gap[1:], np.inf] > rel_gap)


def _pairs(simple: np.ndarray, n: int, power: int = 4):
    """The entries (n, m) of the vertex used in the check: Lambda_nnmm is symmetric, so
    n <= m; Lambda_nnm is not, so all n, m. Both eigenvalues simple."""
    iu = np.triu_indices(n) if power == 4 else np.indices((n, n)).reshape(2, -1)
    keep = simple[:n][iu[0]] & simple[:n][iu[1]]
    return iu[0][keep], iu[1][keep]


def _align_signs(a: np.ndarray, d: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Lambda_nnm changes sign with u_m, whose sign is a choice of basis: flip the
    entries a of each column m to agree with d (phi^3 only)."""
    a = a.copy()
    for m in np.unique(j):
        sel = j == m
        if a[sel] @ d[sel] < 0:
            a[sel] = -a[sel]
    return a


def model_accuracy(P: np.ndarray, target_nodes: int, k: int, n_l: int, simple: np.ndarray, power: int = 4):
    """How much the model's eigenvalues and vertex entries change when the mesh is refined
    from target_nodes to 3 target_nodes (rms, relative): mismatches below this carry no
    information about the drum."""
    out = []
    for nodes in (target_nodes, 3 * target_nodes):
        r = solver.dirichlet_modes(P, n_modes=max(k, n_l), target_nodes=nodes)
        wq = solver.nodal_weights(r["nodes"], r["triangles"])
        U2 = r["modes"][:n_l] ** 2
        out.append((r["eigenvalues"][:k], (U2 * wq) @ (r["modes"][:n_l] if power == 3 else U2).T))
    (wa, Ia), (wb, Ib) = out
    i, j = _pairs(simple, n_l, power)
    e_omega = float(np.sqrt(np.mean((wa / wb - 1.0) ** 2)))
    a = _align_signs(Ia[i, j], Ib[i, j], j) if power == 3 else Ia[i, j]
    e_lambda = float(np.sqrt(np.mean((a - Ib[i, j]) ** 2) / np.mean(Ib[i, j] ** 2)))
    return e_omega, e_lambda


def vertex_check(mesh: DeformedMesh, P: np.ndarray, Lnn: np.ndarray, n_l: int, simple: np.ndarray,
                 power: int = 4):
    """Compare the candidate's int u_n^2 u_m^2 with the data Lambda_nnmm (power 4), or its
    int u_n^2 u_m with Lambda_nnm (power 3, signs of u_m matched), simple eigenvalues,
    with the coupling fitted: returns (coupling, relative rms mismatch)."""
    w, U, p = solve(mesh, P, n_l)
    I = vertex_entries(mesh, p, U, n_l, power)
    i, j = _pairs(simple, n_l, power)
    a, d = I[i, j], np.asarray(Lnn)[i, j]
    if power == 3:
        a = _align_signs(a, d, j)
    lam = float((a @ d) / (a @ a))
    return lam, float(np.sqrt(np.mean((lam * a - d) ** 2) / np.mean(d ** 2)))


def interior_angles(P: np.ndarray) -> np.ndarray:
    a = np.roll(P, 1, axis=0) - P
    b = np.roll(P, -1, axis=0) - P
    t = np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))
    return 360.0 - np.mod(t, 360.0)


def fit_polygon(omega, Lnn, lam_hat: float, curve, target_nodes: int, n_fit: int = 60,
                vertices: int | None = None, v_min: int = 3, v_max: int = 14, progress=None,
                power: int = 4) -> dict:
    """Best-fit polygon to the data.

    omega   : eigenvalues omega_1..omega_N (data)
    Lnn     : Lambda_nnmm, n, m < N (data); for power = 3, Lambda_nnm
    lam_hat : coupling estimated from the data (reconstruct.estimate_coupling)
    curve   : the reconstructed boundary (data-only reconstruction), the starting shape
    vertices: fix the number of vertices (an explicit assumption); None chooses it

    Each candidate V-gon is fitted to the lowest 30 eigenvalues and then checked against
    the vertex entries Lambda_nnmm (n, m < 12, simple eigenvalues, coupling fitted). It is
    consistent with the data if both mismatches are within twice the accuracy of the
    finite-element model (their change under mesh refinement), below which mismatches
    carry no information. V is the smallest consistent count, searched from the count
    suggested by a geometric fit to the curve (upwards, giving up after three counts
    without a twofold improvement); vertices left at a straight angle are dropped. If no count up to v_max is consistent, the best one is returned with
    "consistent": False: the data do not support the polygon assumption.
    """
    say = progress or (lambda s: None)
    t0 = time.perf_counter()
    omega = np.asarray(omega, dtype=float)
    Lnn = np.asarray(Lnn, dtype=float)
    n_fit = int(min(n_fit, len(omega)))
    k_s, n_s = min(30, n_fit), int(min(12, len(Lnn)))
    simple = simple_indices(omega)
    curve = np.asarray(curve, dtype=float)
    trials = {}
    failures = {}

    # starting count: fewest vertices whose polygon follows the curve to 1/10 wavelength
    res_len = 2 * math.pi / math.sqrt(omega[-1])
    B = rc._resample(curve, 400)
    V0, P_guess = None, None
    for V in range(v_min, v_max + 1):
        try:
            Pg = initial_polygon(B, V)
        except Exception:
            continue
        P_guess = Pg if P_guess is None or V0 is None else P_guess
        d1 = rc._closest_on_polygon(B, Pg)[1]
        d2 = rc._closest_on_polygon(rc._resample(Pg, 400), B)[1]
        if 0.5 * (d1.mean() + d2.mean()) < 0.1 * res_len:
            V0, P_guess = V, Pg
            break
    if V0 is None:
        V0 = v_max
    e_w, e_l = model_accuracy(P_guess, target_nodes, k_s, n_s, simple, power)
    say(f"model accuracy: eigenvalues {e_w:.1e}, vertex {e_l:.1e}")

    def score(r_w, r_l):
        return max(r_w / (2.0 * e_w), r_l / (2.0 * e_l))

    def screen(V, P0=None):
        if V in trials and P0 is None:
            return trials[V]
        try:
            P, res = fit_vertices(omega, initial_polygon(curve, V) if P0 is None else P0,
                                  target_nodes, stages=(10, k_s), iters=12)
            r_w = float(np.sqrt(np.mean(res ** 2)))
            _, r_l = vertex_check(DeformedMesh(P, target_nodes), P, Lnn, n_s, simple, power)
        except Exception as e:                   # a failed candidate counts as inconsistent
            failures[V] = f"{type(e).__name__}: {e}"
            say(f"  {V} vertices: fit failed ({failures[V]})")
            if V not in trials:
                trials[V] = (math.inf, math.inf, math.inf, None)
            return trials[V]
        sc = score(r_w, r_l)
        if V not in trials or sc < trials[V][0]:
            trials[V] = (sc, r_w, r_l, P)
        say(f"  {V} vertices: eigenvalue mismatch {r_w:.1e}, vertex mismatch {r_l:.1e}"
            f" ({'consistent' if sc <= 1 else 'inconsistent'})")
        return trials[V]

    if vertices is not None:
        V = int(vertices)
        screen(V)
    else:
        say(f"searching the number of vertices from {V0}")
        V = V0
        best, since = screen(V)[0], 0
        # upwards until a count is consistent; give up after three counts without a
        # twofold improvement (the start is then too far from any polygon that fits)
        while best > 1 and V + 1 <= v_max and since < 3:
            V += 1
            sc = screen(V)[0]
            if sc < 0.5 * best:
                best, since = sc, 0
            else:
                best, since = min(best, sc), since + 1
        while V - 1 >= v_min and screen(V - 1)[0] <= 1:
            V -= 1
        ok = [v for v, t in trials.items() if t[0] <= 1]
        V = min(ok) if ok else min(trials, key=lambda v: trials[v][0])
        # a vertex left at an interior angle near 180 degrees is redundant
        while trials[V][3] is not None and V - 1 >= v_min and trials[V][0] <= 1:
            P = trials[V][3]
            dev = np.abs(interior_angles(P) - 180.0)
            k = int(dev.argmin())
            if dev[k] > 10.0:
                break
            if screen(V - 1, np.delete(P, k, axis=0))[0] > 1:
                break
            V -= 1
            say(f"  dropped a vertex at a straight angle: {V} vertices")

    P = trials[V][3]
    if P is None:
        why = "; ".join(f"{v}: {m}" for v, m in sorted(failures.items()))
        raise RuntimeError(f"the polygon fit failed for every vertex count tried ({why})")
    say(f"fitting {V} vertices to {n_fit} eigenvalues")
    stages = tuple(k for k in (20, 40, 60, 80, 100, 120, 150) if k < n_fit) + (n_fit,)
    P, res = fit_vertices(omega, P, target_nodes, stages=stages, iters=15)
    n_l = int(min(20, len(Lnn)))
    lam_fit, r_l = vertex_check(DeformedMesh(P, target_nodes), P, Lnn, n_l, simple, power)
    e_w, e_l = model_accuracy(P, target_nodes, n_fit, n_l, simple, power)
    r_w = float(np.sqrt(np.mean(res ** 2)))
    return {
        "polygon": P,
        "n_vertices": int(V),
        "angles": interior_angles(P),
        "rms_mismatch": r_w,                         # eigenvalues, relative rms
        "max_mismatch": float(np.abs(res).max()),
        "vertex_mismatch": r_l,                      # Lambda_nnmm, relative rms
        "accuracy_eigenvalues": e_w,                 # change of the model under mesh refinement
        "accuracy_vertex": e_l,
        "consistent": bool(r_w <= 2.0 * e_w and r_l <= 2.0 * e_l),
        "coupling": lam_fit,
        "coupling_estimate": float(lam_hat),
        "trials": {int(v): {"eigenvalues": (t[1] if np.isfinite(t[1]) else None),
                            "vertex": (t[2] if np.isfinite(t[2]) else None),
                            "consistent": bool(t[0] <= 1)} for v, t in sorted(trials.items())},
        "n_eigenvalues": n_fit,
        "n_vertex_entries": int(len(_pairs(simple, n_l, power)[0])),
        "power": int(power),
        "time": time.perf_counter() - t0,
    }
