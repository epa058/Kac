"""
Spectral reconstruction of a drum from its eigenvalues and quartic vertex.

Input  (the "data"): eigenvalues omega_1 <= ... <= omega_N of the Dirichlet
Laplacian K = -Delta, and the vertex tensor

    Lambda_ijkl = lambda * int_Omega u_i u_j u_k u_l dx,      i, j, k, l <= N,

in one orthonormal eigenbasis. Nothing else is used: no eigenfunctions, no mesh,
no polygon. Output: an estimate of the coupling lambda, points of the drum in a
plane chart, and the boundary curve, determined up to a rigid motion.

The steps follow the reconstruction in the notes (handoff section 5):

1. lambda from the heat-trace formula  lambda = lim 4 pi t sum_k e^{-t omega_k} Lambda_iikk.
2. The matrices T_kl = (Lambda_ijkl / lambda)_ij are the compressions of the
   multiplication operators M_{u_k u_l}; points of the drum are their (approximate)
   joint spectrum, i.e. characters E(x)_kl = u_k(x) u_l(x).
3. The heat kernel of two characters, k_t(xi, eta)^2 = sum_kl e^{-t(omega_k+omega_l)} xi_kl eta_kl,
   equals p_t(x, y)^2 and gives local distances, |x - y|^2 ~ -4t log(normalised p_t).
4. A planar embedding of the points from the local distances (over-determined
   trilateration, solved by least squares).
5. The distance from each point to the boundary from the heat diagonal
   (van den Berg), and the boundary as the envelope of the inscribed disks.

With finitely many modes the T_kl do not commute exactly, so step 2 needs a
numerical surrogate for characters. We use the local maxima of the quartic form
Q(v) = Lambda(v, v, v, v) on the unit sphere of R^N (the truncated tensor power
method): a maximiser is a band-limited state concentrated near one point x, and
the rank-one matrix v v^T is, up to a positive factor, the character E(x)
smoothed at the scale of the shortest retained wavelength. Steps 3 and 5 use
the scale-free ratios k_t(xi, eta)^2 / (k_t(xi, xi) k_t(eta, eta)), with the
smoothing time of the states calibrated from the data. These are numerical
choices made for truncated data, not part of the theorem, which concerns exact
infinite data. The resolution is set by the wavelength 2 pi / sqrt(omega_N).

Only numpy and scipy are needed; the module also runs under Pyodide, where the
large matrix products go through scipy's BLAS (see mm).
"""

from __future__ import annotations

import math
import time

import numpy as np
import scipy.linalg as sla
from scipy.linalg import blas as _blas, lapack as _lapack
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path


def mm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A @ B for 2-D float64 arrays through BLAS dgemm.

    Native numpy already calls BLAS for @, but under Pyodide (the website) numpy's
    own matrix product is unoptimised C, 5-20x slower than scipy's OpenBLAS, so
    the large products go through scipy.linalg.blas. Computed as (B^T A^T)^T: the
    transposes of C-ordered arrays are Fortran-ordered, so nothing is copied.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    if B.flags.c_contiguous:
        b, tb = B.T, 0
    elif B.flags.f_contiguous:
        b, tb = B, 1
    else:
        b, tb = np.ascontiguousarray(B).T, 0
    if A.flags.c_contiguous:
        a, ta = A.T, 0
    elif A.flags.f_contiguous:
        a, ta = A, 1
    else:
        a, ta = np.ascontiguousarray(A).T, 0
    return _blas.dgemm(1.0, b, a, trans_a=tb, trans_b=ta).T


# ---------------------------------------------------------------------------
# Data layout: Lambda as a "pair matrix"
# ---------------------------------------------------------------------------

def pair_index(N: int):
    """Pairs (i, j), i <= j, in the order used for pair matrices, and the
    multiplicities m_ij (1 on the diagonal, 2 off it)."""
    iu, ju = np.triu_indices(N)
    return iu, ju, np.where(iu == ju, 1.0, 2.0)


def to_pair_matrix(Lam: np.ndarray) -> np.ndarray:
    """Full symmetric tensor (N, N, N, N) -> pair matrix C[(ij), (kl)] = Lambda_ijkl, i<=j, k<=l."""
    N = Lam.shape[0]
    iu, ju, _ = pair_index(N)
    return np.ascontiguousarray(Lam[iu, ju][:, iu, ju])


def from_pair_matrix(C: np.ndarray, N: int) -> np.ndarray:
    """Pair matrix -> full tensor (only for small N; N^4 entries)."""
    iu, ju, _ = pair_index(N)
    pos = np.zeros((N, N), dtype=int)
    pos[iu, ju] = np.arange(len(iu))
    pos[ju, iu] = np.arange(len(iu))
    return C[pos[:, :, None, None], pos[None, None, :, :]]


def _symmetrize(C: np.ndarray, block: int = 512) -> None:
    """C <- (C + C^T) / 2 in place, by blocks (no full-size temporary)."""
    P = C.shape[0]
    for s in range(0, P, block):
        e = min(s + block, P)
        D = C[s:e, s:e]
        D[...] = 0.5 * (D + D.T)
        avg = 0.5 * (C[s:e, e:] + C[e:, s:e].T)
        C[s:e, e:] = avg
        C[e:, s:e] = avg.T


# ---------------------------------------------------------------------------
# Step 1: the coupling
# ---------------------------------------------------------------------------

def estimate_coupling(omega: np.ndarray, C: np.ndarray, n_use: int = 5):
    """lambda = lim_{t->0} 4 pi t sum_k e^{-t omega_k} Lambda_iikk.

    With N modes the limit cannot be taken. Two corrections are applied on a
    window t omega_N in [2, 8]: the missing tail sum_{k>N} is replaced by its
    local Weyl value, which multiplies the sum by 1 - e^{-t omega_c}
    (omega_c = omega_N + half a mean gap); and the remaining boundary bias,
    which is O(t^{3/2}) because u_i^2 vanishes quadratically at the boundary, is
    removed by a linear fit in t^{3/2} extrapolated to t = 0. The estimate is
    averaged over i = 1..n_use.
    """
    N = len(omega)
    iu, ju, _ = pair_index(N)
    d = np.flatnonzero(iu == ju)
    Lkk = C[np.ix_(d[:n_use], d)]                       # [i, k] = Lambda_iikk
    gap = (omega[-1] - omega[0]) / max(N - 1, 1)
    wc = omega[-1] + 0.5 * gap
    ts = np.linspace(2.0, 8.0, 13) / omega[-1]
    est = np.array([np.mean(4 * np.pi * t * (Lkk @ np.exp(-t * omega))) / (1 - np.exp(-t * wc))
                    for t in ts])
    A = np.c_[np.ones_like(ts), ts ** 1.5]
    coef = np.linalg.lstsq(A, est, rcond=None)[0]
    return float(coef[0]), ts, est


# ---------------------------------------------------------------------------
# Step 2: approximate characters (localised states)
# ---------------------------------------------------------------------------

def _low_rank_factor(C: np.ndarray, r_max: int, rng, rel: float = 1e-8):
    """C ~ B B^T for the symmetric positive semidefinite pair matrix C.

    Products of N band-limited eigenfunctions span a space of dimension ~ 4N, so C
    is numerically of low rank: its eigenvalues fall by 10^-7 between ranks 3N and
    4N. Single-pass Nystrom approximation with a stabilising shift (Tropp,
    Yurtsever, Udell and Cevher, SIAM J. Matrix Anal. Appl. 38 (2017) 1454): one
    product C @ Omega with an orthonormal P x r_max test matrix. Eigenvalues below
    rel times the largest are dropped (relative error of B B^T ~ 1e-8).
    """
    P = C.shape[0]
    k = min(P, r_max)
    Om = sla.qr(rng.standard_normal((P, k)), mode="economic")[0]
    Y = mm(C, Om)
    nu = math.sqrt(P) * np.finfo(float).eps * np.linalg.norm(Y)
    Y += nu * Om
    S = mm(Om.T, Y)
    L = sla.cholesky(0.5 * (S + S.T), lower=True)
    F = sla.solve_triangular(L, Y.T, lower=True).T             # Y L^{-T}
    s2, W = sla.eigh(mm(F.T, F))                               # squared singular values of F
    s2, W = s2[::-1], W[:, ::-1]
    ev = np.maximum(s2 - nu, 0.0)
    keep = ev > ev[0] * rel
    B = mm(F, W[:, keep] * (np.sqrt(ev[keep]) / np.sqrt(s2[keep])))
    return B, ev[keep]


def localized_states(Cn: np.ndarray, N: int, n_starts: int, rng, iters: int = 120,
                     tol: float = 1e-11, dedupe: float = 0.98, newton_below: float = 1e-3,
                     trust: float = 0.2):
    """Local maxima of Q(v) = sum Lambda_ijkl v_i v_j v_k v_l / lambda on |v| = 1.

    From random starts, iterate v <- Lambda(v, v, v, .) / |Lambda(v, v, v, .)| (the
    tensor power method; Q is convex, so Q increases at every step: Kofidis and
    Regalia, SIAM J. Matrix Anal. Appl. 23 (2002) 863). Its convergence is linear and
    slow near maxima whose Hessian is nearly flat, so once a step is small
    (1 - |<v_new, v>| < newton_below) a Newton step on the sphere is tried instead.
    With M = Lambda(v, v, ., .) / lambda, m = M v and q = v^T M v = Q(v), the
    Riemannian gradient and Hessian are 4 (m - q v) and 4 P (3M - q) P,
    P = 1 - v v^T, so the step eta (orthogonal to v) solves A eta = m - q v with

        A = -3M + 3(v m^T + m v^T) + q 1 + (1 - 4q) v v^T,

    which is positive definite exactly when v lies in a region where Q is concave
    along the sphere (near a nondegenerate maximum). The Newton step is used only
    if the Cholesky factorisation of A succeeds and |eta| < trust; convergence is
    then quadratic. Maxima reached from several starts are merged when
    |<v, v'>| > dedupe.
    """
    iu, ju, mult = pair_index(N)
    B, _ = _low_rank_factor(Cn, min(Cn.shape[0], 5 * N + 60), rng)
    Bt = np.ascontiguousarray(B.T)
    V = rng.standard_normal((n_starts, N))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    active = np.ones(n_starts, dtype=bool)
    eye = np.eye(N)
    for it in range(iters):
        idx = np.flatnonzero(active)
        if not len(idx):
            break
        Vi = V[idx]
        X = mm(mm(Vi[:, iu] * Vi[:, ju] * mult, B), Bt)          # xi_kl(v) = <v, T_kl v>
        M = np.zeros((len(idx), N, N))
        M[:, iu, ju] = X
        M[:, ju, iu] = X
        m = np.einsum('rkl,rl->rk', M, Vi)                      # Lambda(v, v, v, .) / lambda
        q = np.einsum('rk,rk->r', m, Vi)
        G = m / np.linalg.norm(m, axis=1, keepdims=True)
        step = 1.0 - np.abs(np.einsum('rk,rk->r', G, Vi))
        for a in np.flatnonzero((step < newton_below) & (step >= tol)):
            v, mv, qa = Vi[a], m[a], q[a]
            A = -3.0 * M[a] + 3.0 * (np.outer(v, mv) + np.outer(mv, v)) + qa * eye \
                + (1.0 - 4.0 * qa) * np.outer(v, v)
            _, eta, info = _lapack.dposv(A, mv - qa * v)
            if info == 0 and np.linalg.norm(eta) < trust:
                w = v + eta
                G[a] = w / np.linalg.norm(w)
        V[idx] = G
        active[idx[step < tol]] = False
    sim = np.abs(mm(V, V.T))
    keep = []
    for r in range(len(V)):
        if all(sim[r, u] < dedupe for u in keep):
            keep.append(r)
    return V[keep]


# ---------------------------------------------------------------------------
# Step 3: heat kernel between states, local distances
# ---------------------------------------------------------------------------

def heat_gram(V: np.ndarray, omega: np.ndarray, t: float) -> np.ndarray:
    """G_t(r, s) = v_r^T diag(e^{-t omega}) v_s. For characters xi = v v^T,
    k_t(xi_r, xi_s)^2 = G_t(r, s)^2."""
    return mm(V * np.exp(-t * omega), V.T)


def heat_diag(V: np.ndarray, omega: np.ndarray, t: float) -> np.ndarray:
    """The diagonal G_t(r, r) of heat_gram."""
    return (V * V) @ np.exp(-t * omega)


def local_distances(V: np.ndarray, omega: np.ndarray, t: float):
    """|x_r - x_s|^2 ~ -4 (t + tau_rs) log q_rs with q_rs = |G_rs| / sqrt(G_rr G_ss).

    A state behaves like a delta smoothed by the heat flow for an intrinsic time
    tau_r, which makes G_t(r, r) ~ tau_r / (t + tau_r) in the interior; tau_r is
    read off from that relation and tau_rs is the mean of tau_r and tau_s.
    """
    G = heat_gram(V, omega, t)
    g = np.clip(np.diag(G).copy(), 1e-300, 1 - 1e-12)
    tau = t * g / (1 - g)
    q = np.abs(G) / np.sqrt(np.outer(g, g))
    tb = 0.5 * (tau[:, None] + tau[None, :])
    D = np.sqrt(np.maximum(-4 * (t + tb) * np.log(np.clip(q, 1e-300, 1.0)), 0.0))
    np.fill_diagonal(D, 0.0)
    return D, tau


# ---------------------------------------------------------------------------
# Step 4: planar embedding
# ---------------------------------------------------------------------------

def _smacof(D: np.ndarray, W: np.ndarray, X: np.ndarray, iters: int = 400, tol: float = 1e-10):
    """Weighted stress majorisation: minimise sum W_rs (|X_r - X_s| - D_rs)^2."""
    Vm = -W.copy()
    np.fill_diagonal(Vm, 0.0)
    np.fill_diagonal(Vm, -Vm.sum(1))
    Vp = sla.pinvh(Vm)
    prev = np.inf
    for _ in range(iters):
        dX = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
        stress = float((W * (dX - D) ** 2).sum()) / 2
        if prev - stress < tol * max(prev, 1e-300):
            break
        prev = stress
        dX[dX == 0] = 1e-12
        Bm = -W * D / dX
        np.fill_diagonal(Bm, 0.0)
        np.fill_diagonal(Bm, -Bm.sum(1))
        X = Vp @ (Bm @ X)
    return X, stress


def embed_points(D: np.ndarray, radius: float):
    """Points in R^2 whose distances match D on the pairs with D < radius.

    Initialisation by classical scaling of graph-geodesic distances (Isomap),
    then least squares on the local pairs only. The result is determined up to
    a rigid motion of the plane. Returns (X, radius used, rms misfit, number of
    local pairs, number of connected pieces).
    """
    n = len(D)
    r0 = radius
    while True:
        A = np.where((D < radius) & (D > 0), D, 0.0)
        ncomp, labels = connected_components(csr_matrix(A), directed=False)
        if ncomp == 1 or radius > 1.6 * r0:
            break
        radius *= 1.1
    # Pieces that the local distances do not connect cannot be placed relative to
    # each other: embed each one separately and lay them side by side.
    X = np.zeros((n, 2))
    stress_tot, nloc = 0.0, 0
    xoff = 0.0
    for c in range(ncomp):
        idx = np.flatnonzero(labels == c)
        if len(idx) < 3:
            X[idx] = [xoff, 0.0]
            xoff += radius
            continue
        Ac = A[np.ix_(idx, idx)]
        Dg = shortest_path(csr_matrix(Ac), directed=False)
        m = len(idx)
        J = np.eye(m) - 1.0 / m
        Bc = -0.5 * mm(mm(J, Dg ** 2), J)
        ev, E = sla.eigh(Bc)
        E2 = E[:, -2:] * np.sign(E[np.abs(E[:, -2:]).argmax(0), [-2, -1]])  # fix the signs
        X0 = E2 * np.sqrt(np.maximum(ev[-2:], 0.0))
        W = (Ac > 0).astype(float)
        Xc, stress = _smacof(Ac, W, X0)
        Xc -= Xc.min(0)
        Xc[:, 0] += xoff
        xoff = Xc[:, 0].max() + 2 * radius
        X[idx] = Xc
        stress_tot += stress
        nloc += int(W.sum() / 2)
    rms = math.sqrt(2 * stress_tot / max(nloc, 1))
    return X - X.mean(0), radius, rms, nloc, ncomp


# ---------------------------------------------------------------------------
# Step 5: distance to the boundary and the boundary curve
# ---------------------------------------------------------------------------

def boundary_distances(V: np.ndarray, omega: np.ndarray, ts: np.ndarray,
                       t_cal=(4.0, 8.0, 16.0), deep_frac: float = 0.25, cap: float = 2.0):
    """Distance from each state to the boundary from its heat diagonal.

    Near a straight boundary at distance d, a delta smoothed by the heat flow for
    a time tau has (method of images)

        G_t = A (1 - e^{-d^2/(t+tau)}) / (t + tau),

    the finite-time form of van den Berg's  dist^2 = -lim t log(1 - 4 pi t p_t(x,x)).

    1. The smoothing time tau is common to all states (they are maximisers of the
       same functional), so it is calibrated once, from the deepest states (largest
       G at the longest calibration time), where G_t ~ A / (t + tau).
    2. For each state, A and d are fitted to log G_t over the times ts (small, so
       that only the nearest boundary is felt) by least squares on a grid of d.
    3. Where two boundaries are within reach (corners, narrow parts) the one-wall
       model can fit best with d -> 0; for those states d is taken instead from the
       smallest times with the calibrated A, d^2 = -(t+tau) log(1 - G_t (t+tau)/A).
    4. d is capped at cap * sqrt(t_max + tau), beyond which the boundary is not
       felt; capped values are only lower bounds (flag returned).

    ts and t_cal are absolute times (t_cal in units of 1/omega_N).
    """
    wN = omega[-1]
    tc = np.asarray(t_cal, dtype=float) / wN
    Gc = np.array([heat_diag(V, omega, t) for t in tc])                  # (nc, R)
    deep = Gc[-1] >= np.quantile(Gc[-1], 1 - deep_frac)
    A_s, tau_s = [], []
    for r in np.flatnonzero(deep):
        slope, icpt = np.polyfit(tc, 1.0 / Gc[:, r], 1)                   # 1/G = (t + tau)/A
        if slope > 0:
            A_s.append(1.0 / slope)
            tau_s.append(icpt / slope)
    A = float(np.median(A_s))
    tau = float(max(np.median(tau_s), 0.0))

    G = np.clip(np.array([heat_diag(V, omega, t) for t in ts]), 1e-300, None)
    T = ts[:, None] + tau
    ds = np.geomspace(0.01, 8.0, 300) * math.sqrt(ts[-1])
    base = np.log(-np.expm1(-ds[None, :] ** 2 / T)) - np.log(T)           # (nt, nd)
    res = np.log(G)[:, None, :] - base[:, :, None]                         # (nt, nd, R)
    res -= res.mean(0, keepdims=True)                                      # optimal log A_r
    j = (res ** 2).sum(0).argmin(0)
    d = ds[j]

    collapsed = j <= 2
    if np.any(collapsed):
        alt = np.full(G.shape[1], np.nan)
        for k in range(min(3, len(ts))):
            h = np.clip(G[k] * (ts[k] + tau) / A, 0.0, 1.0 - 1e-12)
            dk = np.sqrt(-(ts[k] + tau) * np.log1p(-h))
            ok = (1.0 - h > 0.02) & np.isnan(alt)
            alt[ok] = dk[ok]
        fill = collapsed & ~np.isnan(alt)
        d[fill] = alt[fill]

    dmax = cap * math.sqrt(ts[-1] + tau)
    return np.minimum(d, dmax), d >= dmax


def _marching_squares(F: np.ndarray):
    """Closed contours of {F = 0} on the grid, as lists of (row, col) float points."""
    ny, nx = F.shape
    pos = F > 0
    # interpolation points on horizontal and vertical grid edges
    def hpt(i, j):   # edge (i,j)-(i,j+1)
        a, b = F[i, j], F[i, j + 1]
        return (i, j + a / (a - b))
    def vpt(i, j):   # edge (i,j)-(i+1,j)
        a, b = F[i, j], F[i + 1, j]
        return (i + a / (a - b), j)
    segs = []
    c = (pos[:-1, :-1].astype(int) | (pos[:-1, 1:].astype(int) << 1) |
         (pos[1:, 1:].astype(int) << 2) | (pos[1:, :-1].astype(int) << 3))
    table = {1: [('t', 'l')], 2: [('t', 'r')], 3: [('l', 'r')], 4: [('r', 'b')], 5: [('t', 'r'), ('b', 'l')],
             6: [('t', 'b')], 7: [('l', 'b')], 8: [('l', 'b')], 9: [('t', 'b')], 10: [('t', 'l'), ('r', 'b')],
             11: [('r', 'b')], 12: [('l', 'r')], 13: [('t', 'r')], 14: [('t', 'l')]}
    for i, j in zip(*np.nonzero((c > 0) & (c < 15))):
        key = {'t': ('h', i, j), 'b': ('h', i + 1, j), 'l': ('v', i, j), 'r': ('v', i, j + 1)}
        for a, b in table[int(c[i, j])]:
            segs.append((key[a], key[b]))
    nbr = {}
    for a, b in segs:
        nbr.setdefault(a, []).append(b)
        nbr.setdefault(b, []).append(a)
    seen, loops = set(), []
    for start in list(nbr):
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [e for e in nbr[cur] if e != prev]
            if not nxt or nxt[0] == start:
                break
            prev, cur = cur, nxt[0]
            if cur in seen:
                break
            seen.add(cur)
            loop.append(cur)
        loops.append([hpt(e[1], e[2]) if e[0] == 'h' else vpt(e[1], e[2]) for e in loop])
    return loops


def disk_union_boundary(X: np.ndarray, rad: np.ndarray, res: int = 320):
    """Outer boundary curves of the union of the disks B(X_r, rad_r), as closed
    polygons, largest first (more than one only if the union is disconnected).

    The curves are the zero set of max_r (rad_r - |x - X_r|) on a grid. Whether two
    disks that overlap, or miss each other, by less than a grid cell come out joined
    would depend on how the grid happens to fall, so such disks are counted as
    connected: if the grid shows more pieces than the graph "gap < one cell" has,
    the level is lowered by half a cell, which joins them."""
    lo = (X - rad[:, None]).min(0)
    hi = (X + rad[:, None]).max(0)
    pad = 0.04 * (hi - lo).max()
    lo, hi = lo - pad, hi + pad
    hstep = (hi - lo).max() / res
    nx = int(np.ceil((hi[0] - lo[0]) / hstep)) + 1
    ny = int(np.ceil((hi[1] - lo[1]) / hstep)) + 1
    gx = lo[0] + hstep * np.arange(nx)
    gy = lo[1] + hstep * np.arange(ny)
    F = np.full((ny, nx), -np.inf)
    GX, GY = np.meshgrid(gx, gy)
    for (x, y), r in zip(X, rad):
        np.maximum(F, r - np.hypot(GX - x, GY - y), out=F)
    E = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    pieces = connected_components(csr_matrix(E < rad[:, None] + rad[None, :] + hstep), directed=False)[0]
    loops = _outer_loops(F, lo, hstep)
    if len(loops) > pieces:
        loops = _outer_loops(F + 0.5 * hstep, lo, hstep)
    loops = [ap for ap in loops if ap[0] >= 0.02 * loops[0][0]] if loops else loops
    return [P for _, P in loops]


def _outer_loops(F: np.ndarray, lo: np.ndarray, hstep: float):
    """(area, polygon) of the outer zero-level curves of F, largest first."""
    loops = []
    for pts in _marching_squares(F):
        if len(pts) < 4:
            continue
        rc = np.array(pts)
        P = np.c_[lo[0] + rc[:, 1] * hstep, lo[1] + rc[:, 0] * hstep]
        loops.append((_poly_area_perimeter(P)[0], P))
    loops.sort(key=lambda ap: -ap[0])
    # keep outer curves only (drop holes, i.e. loops inside a larger loop)
    outer = []
    for a, P in loops:
        if not any(_inside(P.mean(0), Q) for _, Q in outer):
            outer.append((a, P))
    return outer


def _inside(pt, P):
    x, y = pt
    xi, yi = P[:, 0], P[:, 1]
    xj, yj = np.roll(xi, 1), np.roll(yi, 1)
    cond = (yi > y) != (yj > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = xi + (y - yi) * (xj - xi) / (yj - yi)
    return bool(np.count_nonzero(cond & (x < xint)) % 2)


def _poly_area_perimeter(P: np.ndarray):
    x, y = P[:, 0], P[:, 1]
    a = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    per = float(np.sum(np.hypot(*(np.roll(P, -1, axis=0) - P).T)))
    return abs(a), per


# ---------------------------------------------------------------------------
# The whole pipeline
# ---------------------------------------------------------------------------

def reconstruct(omega, Lam, seed: int = 0, n_starts: int | None = None,
                t_dist: float = 8.0, t_fit=(2.0, 4.0, 8.0, 16.0), lipschitz: bool = False,
                overwrite: bool = False, progress=None) -> dict:
    """Reconstruct the drum from (omega, Lambda).

    omega : (N,) eigenvalues, nondecreasing.
    Lam   : pair matrix (P, P), P = N(N+1)/2 (see pair_index), or full tensor (N,N,N,N).
    Times are given in units of 1/omega_N. overwrite=True lets the function scale
    the pair matrix in place instead of copying it.
    """
    t0 = time.perf_counter()
    say = progress or (lambda msg: None)
    omega = np.asarray(omega, dtype=float)
    N = len(omega)
    Lam = np.asarray(Lam, dtype=float)
    C = to_pair_matrix(Lam) if Lam.ndim == 4 else Lam
    P = N * (N + 1) // 2
    if C.shape != (P, P):
        raise ValueError(f"Lambda must be a ({P}, {P}) pair matrix or an (N,N,N,N) tensor for N = {N}")
    rng = np.random.default_rng(seed)
    timings = {}

    say("estimating the coupling")
    lam, _, _ = estimate_coupling(omega, C)
    timings["coupling"] = time.perf_counter() - t0
    # T_kl = Lambda_..kl / lambda (in place when the caller allows it: C can be large)
    Cn = C if overwrite else C.copy()
    Cn *= 1.0 / lam
    _symmetrize(Cn)

    say("finding approximate characters")
    t1 = time.perf_counter()
    V = localized_states(Cn, N, n_starts or 3 * N, rng)
    timings["states"] = time.perf_counter() - t1

    say("heat-kernel distances and embedding")
    t1 = time.perf_counter()
    td = t_dist / omega[-1]
    D, tau = local_distances(V, omega, td)
    tau_med = float(np.median(tau))
    X, radius, stress_rms, nloc, ncomp = embed_points(D, 2.5 * math.sqrt(td + tau_med))
    timings["embedding"] = time.perf_counter() - t1

    say("distances to the boundary")
    t1 = time.perf_counter()
    ts = np.asarray(t_fit, dtype=float) / omega[-1]
    rad, censored = boundary_distances(V, omega, ts)
    # the distance to the boundary is 1-Lipschitz: d(x_r) <= d(x_s) + |x_r - x_s|
    if lipschitz:
        E = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
        rad = np.minimum(rad, (rad[None, :] + E).min(1))
    loops = disk_union_boundary(X, rad)
    timings["boundary"] = time.perf_counter() - t1
    boundary = loops[0] if loops else np.zeros((0, 2))
    area = sum(_poly_area_perimeter(P)[0] for P in loops)
    perim = sum(_poly_area_perimeter(P)[1] for P in loops)
    timings["total"] = time.perf_counter() - t0

    return {
        "n_modes": N,
        "coupling": lam,
        "points": X,                      # states in the reconstructed chart
        "radii": rad,                     # inscribed-disk radius of each point
        "boundary": boundary,             # reconstructed boundary curve (closed polygon)
        "boundaries": loops,              # all outer curves, largest first
        "area": area,
        "perimeter": perim,
        "n_points": int(len(X)),
        "n_local_pairs": nloc,
        "n_components": int(ncomp),       # > 1: parts not connected at this resolution
        "embedding_rms": stress_rms,      # rms misfit of the local distances
        "resolution": 2 * math.pi / math.sqrt(omega[-1]),
        "t_dist": td,
        "tau_states": tau_med,
        "timings": timings,
    }


# ---------------------------------------------------------------------------
# Verification only: compare with the original polygon up to a rigid motion
# ---------------------------------------------------------------------------

def _closest_on_polygon(pts: np.ndarray, P: np.ndarray):
    A = P[None, :, :]
    B = np.roll(P, -1, axis=0)[None, :, :]
    X = pts[:, None, :]
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(2), 1e-300)
    s = np.clip(((X - A) * AB).sum(2) / L2, 0.0, 1.0)
    proj = A + s[..., None] * AB
    d2 = ((X - proj) ** 2).sum(2)
    j = d2.argmin(1)
    return proj[np.arange(len(pts)), j], np.sqrt(d2[np.arange(len(pts)), j])


def _resample(P: np.ndarray, n: int):
    seg = np.hypot(*(np.roll(P, -1, axis=0) - P).T)
    s = np.r_[0, np.cumsum(seg)]
    u = np.linspace(0, s[-1], n, endpoint=False)
    k = np.clip(np.searchsorted(s, u, side="right") - 1, 0, len(P) - 1)
    f = (u - s[k]) / np.maximum(seg[k], 1e-300)
    return P[k] + f[:, None] * (np.roll(P, -1, axis=0)[k] - P[k])


def align_to(original, recon_boundary, recon_points=None, n_angles: int = 24, iters: int = 40,
             dense: int = 0):
    """Rigid motion (rotation, translation, optional reflection) carrying the
    reconstructed boundary onto the original polygon by iterative closest points,
    started from n_angles initial angles in both orientations (all starts are
    iterated together).

    Uses only the two shapes. Returns the aligned boundary and points and the
    distances between the curves (Hausdorff, mean), in the original's units.
    dense > 0 refines the best start with that many points per curve, to convergence
    (for curves that agree far better than the coarse sampling resolves).
    """
    P = np.asarray(original, dtype=float)
    Q = np.asarray(recon_boundary, dtype=float)
    cP = P.mean(0) if len(P) < 3 else _centroid(P)
    cQ = _centroid(Q)
    sq = _resample(Q, 400) - cQ
    sp = _resample(P, 400)
    refl = np.repeat([1.0, -1.0], n_angles)                         # (S,)
    th = np.tile(np.linspace(0, 2 * np.pi, n_angles, endpoint=False), 2)
    A0 = sq[None, :, :] * np.stack([np.ones_like(refl), refl], 1)[:, None, :]   # reflected copies
    a = A0 - A0.mean(1, keepdims=True)
    tr = np.tile(cP, (len(th), 1))

    def place(th, tr):
        c, s_ = np.cos(th)[:, None], np.sin(th)[:, None]
        return np.stack([c * A0[..., 0] - s_ * A0[..., 1], s_ * A0[..., 0] + c * A0[..., 1]], -1) + tr[:, None, :]

    for _ in range(iters):
        Y = place(th, tr)
        tgt = _closest_on_polygon(Y.reshape(-1, 2), P)[0].reshape(Y.shape)
        mt = tgt.mean(1)
        b = tgt - mt[:, None, :]
        # 2-D Procrustes: the best rotation angle in closed form
        th_new = np.arctan2((a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]).sum(1),
                            (a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1]).sum(1))
        ma = A0.mean(1)
        c, s_ = np.cos(th_new), np.sin(th_new)
        tr_new = mt - np.stack([c * ma[:, 0] - s_ * ma[:, 1], s_ * ma[:, 0] + c * ma[:, 1]], 1)
        done = np.allclose(th_new, th, atol=1e-10, rtol=0) and np.allclose(tr_new, tr, atol=1e-10, rtol=0)
        th, tr = th_new, tr_new
        if done:
            break
    Y = place(th, tr)
    d1all = _closest_on_polygon(Y.reshape(-1, 2), P)[1].reshape(len(th), -1)
    best = None
    for k in np.argsort((d1all ** 2).mean(1))[:4]:      # the few best one-sided fits
        d1 = d1all[k]
        d2 = _closest_on_polygon(sp, Y[k])[1]
        score = float(np.mean(d1 ** 2) + np.mean(d2 ** 2))
        if best is None or score < best[0]:
            best = (score, k, d1, d2)
    _, k, d1, d2 = best
    th_k, tr = float(th[k]), tr[k]
    if dense:
        Ad = (_resample(Q, dense) - cQ) * np.array([1.0, refl[k]])
        ad = Ad - Ad.mean(0)
        for _ in range(500):
            c, s_ = math.cos(th_k), math.sin(th_k)
            Y = Ad @ np.array([[c, s_], [-s_, c]]) + tr
            tgt = _closest_on_polygon(Y, P)[0]
            b = tgt - tgt.mean(0)
            th_n = math.atan2((ad[:, 0] * b[:, 1] - ad[:, 1] * b[:, 0]).sum(), (ad * b).sum())
            c, s_ = math.cos(th_n), math.sin(th_n)
            tr_n = tgt.mean(0) - Ad.mean(0) @ np.array([[c, s_], [-s_, c]])
            done = abs(th_n - th_k) < 1e-13 and np.abs(tr_n - tr).max() < 1e-13
            th_k, tr = th_n, tr_n
            if done:
                break
    R = np.array([[np.cos(th_k), -np.sin(th_k)], [np.sin(th_k), np.cos(th_k)]]) @ np.diag([1.0, refl[k]])
    if dense:
        Y = (Q - cQ) @ R.T + tr
        d1 = _closest_on_polygon(_resample(Y, dense), P)[1]
        d2 = _closest_on_polygon(_resample(P, dense), Y)[1]
    out = {
        "rotation": R,                    # x  ->  R (x - center) + translation
        "center": cQ,
        "translation": tr,
        "boundary": (Q - cQ) @ R.T + tr,
        "hausdorff": float(max(d1.max(), d2.max())),
        "mean_distance": float(0.5 * (d1.mean() + d2.mean())),
        "reflected": bool(refl[k] < 0),
    }
    if recon_points is not None:
        out["points"] = (np.asarray(recon_points) - cQ) @ R.T + tr
    return out


def _centroid(P: np.ndarray):
    x, y = P[:, 0], P[:, 1]
    cr = x * np.roll(y, -1) - np.roll(x, -1) * y
    a = cr.sum() / 2
    if abs(a) < 1e-300:
        return P.mean(0)
    return np.array([((x + np.roll(x, -1)) * cr).sum(), ((y + np.roll(y, -1)) * cr).sum()]) / (6 * a)
