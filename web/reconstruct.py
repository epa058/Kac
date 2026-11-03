"""
Spectral reconstruction of a drum from its eigenvalues and vertex (phi^4 or phi^3).

Input  (the "data"): eigenvalues omega_1 <= ... <= omega_N of the Dirichlet
Laplacian K = -Delta, and the vertex tensor

    Lambda_ijkl = lambda * int_Omega u_i u_j u_k u_l dx,      i, j, k, l <= N   (phi^4), or
    Lambda_ijk  = lambda * int_Omega u_i u_j u_k dx,          i, j, k <= N      (phi^3),

in one orthonormal eigenbasis. The phi^3 data are reconstructed directly, by the
procedure with q = 1 (reconstruct_cubic; see the section "phi^3" below), not by
contracting them to phi^4 data. Nothing else is used: no eigenfunctions, no mesh,
no polygon. Output: an estimate of the coupling lambda, points of the drum in a
plane chart, and the boundary curve, determined up to a rigid motion.

The phi^4 steps follow the reconstruction in the notes (handoff section 5):

1. lambda from the heat-trace formula  lambda = lim 4 pi t sum_k e^{-t omega_k} Lambda_iikk.
2. The matrices T_kl = (Lambda_ijkl / lambda)_ij are the compressions of the
   multiplication operators M_{u_k u_l}; points of the drum are their (approximate)
   joint spectrum, i.e. characters E(x)_kl = u_k(x) u_l(x).
3. The heat kernel of two characters, k_t(xi, eta)^2 = sum_kl e^{-t(omega_k+omega_l)} xi_kl eta_kl,
   equals p_t(x, y)^2 and gives local distances, |x - y|^2 ~ -4t log(normalised p_t).
4. A planar embedding of the points from the local distances (over-determined
   trilateration, solved by least squares from glued local pieces or Isomap), and a
   bootstrap estimate of how well the distances determine each point.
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
large matrix products go through scipy's BLAS (see mm). If the compiled core
(kac_core.py) is present, the embedding (glue_patches, _smacof) runs in C++, and in
the browser the large steps (the product C @ Omega and the power iteration) run on a
pool of Web Workers (reconstruct_async with ops = kac_core.pool_ops()). Both give the
same numbers as the code here.
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import scipy.linalg as sla
from scipy.linalg import blas as _blas, lapack as _lapack
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

try:                      # the compiled core (C++): optional, the numpy code below is the fallback
    import kac_core as _core
except ImportError:
    _core = None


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


def _run_sync(coro):
    """Run a coroutine that never waits (all its awaits are LocalOps calls) to its end."""
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    coro.close()
    raise RuntimeError("an asynchronous step was awaited outside an event loop")


class LocalOps:
    """The large steps of the reconstruction, here with numpy and BLAS. In the browser,
    kac_core.PoolOps does the same work on a pool of Web Workers, in blocks."""

    label = "numpy (BLAS)"

    async def matmul(self, A, B):
        return mm(A, B)

    async def power_iterate(self, B, V, N, iters, tol, newton_below, trust):
        return _power_iterate(B, V, N, iters, tol, newton_below, trust)


# ---------------------------------------------------------------------------
# Data layout: Lambda as a "pair matrix"
# ---------------------------------------------------------------------------

_PAIRS = {}


def pair_index(N: int):
    """Pairs (i, j), i <= j, in the order used for pair matrices, and the
    multiplicities m_ij (1 on the diagonal, 2 off it). Cached; do not modify."""
    if N not in _PAIRS:
        iu, ju = np.triu_indices(N)
        _PAIRS.clear()
        _PAIRS[N] = (iu, ju, np.where(iu == ju, 1.0, 2.0))
    return _PAIRS[N]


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


_core_failed = False        # set when the compiled embedding failed and numpy took over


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

async def _low_rank_factor(C: np.ndarray, r_max: int, rng, rel: float = 1e-8, ops=None):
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
    Y = await (ops or LocalOps()).matmul(C, Om)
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


async def localized_states_async(Cn: np.ndarray, N: int, n_starts: int, rng, iters: int = 120,
                                 tol: float = 1e-11, dedupe: float = 0.98, newton_below: float = 1e-3,
                                 trust: float = 0.2, ops=None):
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
    ops = ops or LocalOps()
    B, _ = await _low_rank_factor(Cn, min(Cn.shape[0], 5 * N + 60), rng, ops=ops)
    V = rng.standard_normal((n_starts, N))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    V = await ops.power_iterate(B, V, N, iters, tol, newton_below, trust)
    sim = np.abs(mm(V, V.T))
    keep = []
    for r in range(len(V)):
        if all(sim[r, u] < dedupe for u in keep):
            keep.append(r)
    return V[keep]


def localized_states(Cn: np.ndarray, N: int, n_starts: int, rng, **kw):
    """localized_states_async with the large steps done here."""
    return _run_sync(localized_states_async(Cn, N, n_starts, rng, **kw))


def _power_iterate(B: np.ndarray, V: np.ndarray, N: int, iters: int, tol: float,
                   newton_below: float, trust: float) -> np.ndarray:
    """The iteration of localized_states for the starts V (rows, unit vectors), with
    C / lambda ~ B B^T. Each start is iterated independently of the others (the batch
    only shares the matrix products), so the starts can be split between workers."""
    iu, ju, mult = pair_index(N)
    V = np.array(V, dtype=float)
    Bt = np.ascontiguousarray(B.T)
    n_starts = len(V)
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
    return V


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
    if _core is not None:
        try:
            r = _core.smacof(D, W, X, iters, tol)      # the same iteration in C++
        except np.linalg.LinAlgError:
            raise
        except Exception as err:                       # the compiled core misbehaved: numpy
            print(f"kac_core smacof failed ({type(err).__name__}: {err}); using numpy", file=sys.stderr)
            global _core_failed
            _core_failed = True
            r = None
        if r is not None:
            return r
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


def _cmds(Dsub: np.ndarray) -> np.ndarray:
    """Classical scaling of a small distance matrix to the plane."""
    m = len(Dsub)
    J = np.eye(m) - 1.0 / m
    ev, E = np.linalg.eigh(-0.5 * J @ (Dsub ** 2) @ J)
    E2 = np.array([_canon(e) for e in E[:, -2:].T]).T
    return E2 * np.sqrt(np.maximum(ev[-2:], 0.0))


def _canon(v: np.ndarray) -> np.ndarray:
    """Fix an eigenvector's sign (real) or phase (complex): the first entry of largest
    magnitude becomes real and positive. The C++ embedding (kac_embed.cpp) uses the same
    rule, so the two give the same chart, in the same pose."""
    c = v[np.argmax(np.abs(v))]
    if np.iscomplexobj(v):
        return v * (np.conj(c) / abs(c)) if abs(c) > 0 else v
    return -v if c < 0 else v


def glue_patches(D: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Initial chart from flat pieces glued over their overlaps (the notes' Prop. 6.5).

    Each point's neighbourhood (its local edges) is embedded by classical scaling;
    on such a small piece the distances are Euclidean. Two pieces that share at least
    three points not on a line are related by an orthogonal map, found by Procrustes on
    the shared points. All pieces are oriented at once: their reflections by the sign
    of the leading eigenvector of the matrix of determinants, then their rotations by
    the phase of the leading eigenvector of the Hermitian matrix of relative angles
    (eigenvector synchronisation, as in Cucuringu, Lipman and Singer, ACM TOSN 8 (2012) 19).
    The points and the pieces' translations then follow by linear least squares.
    Unlike Isomap, nothing here assumes that path lengths in the neighbour graph are
    Euclidean distances, which fails for strongly non-convex drums.
    """
    if _core is not None:
        try:
            X = _core.glue(D, A)                        # the same steps in C++
        except np.linalg.LinAlgError:
            raise
        except Exception as err:                        # the compiled core misbehaved: numpy
            print(f"kac_core glue failed ({type(err).__name__}: {err}); using numpy", file=sys.stderr)
            global _core_failed
            _core_failed = True
            X = None
        if X is not None:
            return X
    n = len(A)
    nb = [np.r_[i, np.flatnonzero(A[i] > 0)] for i in range(n)]
    Y = [(_cmds(D[np.ix_(ix, ix)]) if len(ix) >= 3 else None) for ix in nb]
    where = [dict(zip(ix.tolist(), range(len(ix)))) for ix in nb]
    pairs = []
    for i, j in zip(*np.nonzero(np.triu(A > 0, 1))):
        if Y[i] is None or Y[j] is None:
            continue
        com = np.intersect1d(nb[i], nb[j])
        if len(com) < 3:
            continue
        Yi = Y[i][[where[i][k] for k in com]]
        Yj = Y[j][[where[j][k] for k in com]]
        U, S, Vt = np.linalg.svd((Yj - Yj.mean(0)).T @ (Yi - Yi.mean(0)))
        if S[1] < 1e-3 * max(S[0], 1e-300):           # shared points on a line: mirror undetermined
            continue
        pairs.append((i, j, U @ Vt, float(len(com))))  # Yj M ~ Yi, i.e. M = O_j O_i^T
    O = [np.eye(2)] * n
    if pairs:
        Z = np.zeros((n, n))
        for i, j, M, w in pairs:
            Z[i, j] = Z[j, i] = w * np.sign(np.linalg.det(M))
        z = np.sign(_canon(np.linalg.eigh(Z)[1][:, -1]))
        z[z == 0] = 1.0
        H = np.zeros((n, n), dtype=complex)
        for i, j, M, w in pairs:
            Mr = np.diag([1.0, z[j]]) @ M @ np.diag([1.0, z[i]])
            H[i, j] = w * np.exp(1j * math.atan2(Mr[0, 1], Mr[0, 0]))
            H[j, i] = np.conj(H[i, j])
        phi = -np.angle(_canon(np.linalg.eigh(H)[1][:, -1]))
        O = [np.diag([1.0, z[i]]) @ np.array([[math.cos(f), math.sin(f)], [-math.sin(f), math.cos(f)]])
             for i, f in enumerate(phi)]
    used = [i for i in range(n) if Y[i] is not None]
    rows = sum(len(nb[i]) for i in used)
    M = np.zeros((rows + 1, n + len(used)))
    B = np.zeros((rows + 1, 2))
    r = 0
    for c, i in enumerate(used):
        G = Y[i] @ O[i]
        for a, k in enumerate(nb[i]):
            M[r, k] = 1.0
            M[r, n + c] = -1.0
            B[r] = G[a]
            r += 1
    M[rows, 0] = 1.0                                   # fix the translation
    return np.linalg.lstsq(M, B, rcond=None)[0][:n]


def _isomap(Ac: np.ndarray) -> np.ndarray:
    """Classical scaling of graph-geodesic distances, eigenvector signs fixed."""
    Dg = shortest_path(csr_matrix(Ac), directed=False)
    m = len(Ac)
    J = np.eye(m) - 1.0 / m
    ev, E = sla.eigh(-0.5 * mm(mm(J, Dg ** 2), J))
    E2 = E[:, -2:] * np.sign(E[np.abs(E[:, -2:]).argmax(0), [-2, -1]])
    return E2 * np.sqrt(np.maximum(ev[-2:], 0.0))


def _rigid_align(Y: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Y moved onto X by the least-squares rigid motion, reflection allowed."""
    Yc, Xc = Y - Y.mean(0), X - X.mean(0)
    best = None
    for f in (1.0, -1.0):
        Yr = Yc * [1.0, f]
        U, _, Vt = np.linalg.svd(Yr.T @ Xc)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1
            R = U @ Vt
        Z = Yr @ R + X.mean(0)
        e = float(np.sum((Z - X) ** 2))
        if best is None or e < best[0]:
            best = (e, Z)
    return best[1]


def embed_points(D: np.ndarray, radius: float):
    """Points in R^2 whose distances match D on the pairs with D < radius.

    Two initial charts are tried, glued flat pieces (glue_patches) and Isomap; each is
    refined by least squares on the local pairs (SMACOF), and the one with the smaller
    stress is kept (Isomap on ties). The result is determined up to a rigid motion of
    the plane. Returns (X, radius used, rms misfit, number of local pairs, number of
    connected pieces, extra), extra = {"A": local distances, "labels": piece of each
    point, "init": chart kept for each piece}.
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
    inits = []
    for c in range(ncomp):
        idx = np.flatnonzero(labels == c)
        if len(idx) < 3:
            X[idx] = [xoff, 0.0]
            xoff += radius
            continue
        Ac = A[np.ix_(idx, idx)]
        W = (Ac > 0).astype(float)
        Xi, si = _smacof(Ac, W, _isomap(Ac))
        try:
            Xg, sg = _smacof(Ac, W, glue_patches(D[np.ix_(idx, idx)], Ac))
        except (np.linalg.LinAlgError, ValueError):
            Xg, sg = None, math.inf
        if sg < 0.99 * si:
            Xc, stress = Xg, sg
            inits.append("glued pieces")
        else:
            Xc, stress = Xi, si
            inits.append("isomap")
        Xc = Xc - Xc.min(0)
        Xc[:, 0] += xoff
        xoff = Xc[:, 0].max() + 2 * radius
        X[idx] = Xc
        stress_tot += stress
        nloc += int(W.sum() / 2)
    rms = math.sqrt(stress_tot / max(nloc, 1))        # stress already sums over unordered pairs
    return X - X.mean(0), radius, rms, nloc, ncomp, {"A": A, "labels": labels, "init": inits}


def embedding_uncertainty(D: np.ndarray, A: np.ndarray, X: np.ndarray, labels: np.ndarray,
                          n_boot: int = 5, sigma_min: float = 0.05, seed: int = 0) -> np.ndarray:
    """How well the local distances determine each point (parametric bootstrap).

    The local distances are perturbed by independent relative errors of size sigma,
    the larger of their rms misfit after embedding and sigma_min (the measured
    accuracy of the distances is about 5 %), and re-embedded from glued pieces;
    the rms displacement of each point after the best rigid motion is returned.
    Thin parts of a drum (strips about two points wide) bend under such errors, and
    a configuration can then fit the distances as well as the true one: large
    values flag parts whose shape the data do not determine at this resolution.
    """
    n = len(D)
    out = np.zeros(n)
    rng = np.random.default_rng(seed)
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if len(idx) < 4:
            continue
        Dc, Ac, Xc = D[np.ix_(idx, idx)], A[np.ix_(idx, idx)], X[idx]
        iu = np.triu_indices(len(idx), 1)
        m = Ac[iu] > 0
        dX = np.hypot(*(Xc[iu[0][m]] - Xc[iu[1][m]]).T)
        sig = max(float(np.sqrt(np.mean(((dX - Ac[iu][m]) / Ac[iu][m]) ** 2))), sigma_min)
        W = (Ac > 0).astype(float)
        disp = []
        for _ in range(n_boot):
            E = np.zeros_like(Dc)
            E[iu] = rng.standard_normal(len(iu[0]))
            Db = np.maximum(Dc * (1.0 + sig * (E + E.T)), 0.0)
            Ab = np.where(Ac > 0, Db, 0.0)
            try:
                Xb, _ = _smacof(Ab, W, glue_patches(Db, Ab))
            except (np.linalg.LinAlgError, ValueError):
                continue
            disp.append(np.hypot(*(_rigid_align(Xb, Xc) - Xc).T))
        if disp:
            out[idx] = np.sqrt(np.mean(np.square(disp), axis=0))
    return out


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


def disk_union_boundary(X: np.ndarray, rad: np.ndarray, res: int = 320, join_gap: float | None = None):
    """Outer boundary curves of the union of the disks B(X_r, rad_r), as closed
    polygons, largest first (more than one only if the union is disconnected).

    The curves are the zero set of max_r (rad_r - |x - X_r|) on a grid. Two disks that
    miss each other by less than join_gap (or overlap by less than a grid cell) are
    joined, where this connects otherwise separate clusters of disks, by a bridge: the
    capsule of the smaller radius around the segment between the closest pair of
    centres. Such gaps are within the error of the radii. The decision uses the disks
    themselves, not the grid, so it does not depend on how the chart is placed.
    Without join_gap, the older rule is used: if the grid shows more pieces than the
    graph "gap < one cell" has, the level is lowered by half a cell."""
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
    gap = E - rad[:, None] - rad[None, :]
    if join_gap is not None:
        tol = max(float(join_gap), hstep)
        # clusters of disks that overlap by more than a grid cell; join clusters through
        # their closest pair while it is within tol (Kruskal), one bridge per junction
        _, comp = connected_components(csr_matrix(gap < -hstep), directed=False)
        parent = list(range(comp.max() + 1))

        def root(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k

        cand = np.argwhere(np.triu(gap < tol, 1) & (comp[:, None] != comp[None, :]))
        bridges = []
        for i, j in cand[np.argsort(gap[cand[:, 0], cand[:, 1]])]:
            ri, rj = root(comp[i]), root(comp[j])
            if ri != rj:
                parent[ri] = rj
                bridges.append((i, j))
        for i, j in bridges:
            a, b = X[i], X[j]
            rho = float(min(rad[i], rad[j]))
            x0, y0 = np.minimum(a, b) - rho
            x1, y1 = np.maximum(a, b) + rho
            ci = slice(max(int((x0 - lo[0]) / hstep), 0), min(int((x1 - lo[0]) / hstep) + 2, nx))
            ri = slice(max(int((y0 - lo[1]) / hstep), 0), min(int((y1 - lo[1]) / hstep) + 2, ny))
            px, py = GX[ri, ci] - a[0], GY[ri, ci] - a[1]
            d = b - a
            s_ = np.clip((px * d[0] + py * d[1]) / max(float(d @ d), 1e-300), 0.0, 1.0)
            np.maximum(F[ri, ci], rho - np.hypot(px - s_ * d[0], py - s_ * d[1]), out=F[ri, ci])
        loops = _outer_loops(F, lo, hstep)
    else:
        pieces = connected_components(csr_matrix(gap < hstep), directed=False)[0]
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
# phi^3: the procedure with q = 1, directly from the cubic vertex
# ---------------------------------------------------------------------------
#
# The data are omega_n and Lambda_ijk = lambda int u_i u_j u_k, i, j, k <= N. The vertex
# operators are the N x N matrices V_k = (Lambda_ijk)_ij, the compressions of
# multiplication by lambda u_k, and a point of the drum is the array
# iota(x) = (lambda u_k(x))_k. Nothing is contracted: each step is the procedure's
# step for q = 1, evaluated at finite times as for phi^4.

def cubic_apply(L3: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Lambda(v, v, .) for the rows v of V: the vector (sum_ij Lambda_ijk v_i v_j)_k,
    i.e. the expectation values <psi_v|V_k|psi_v>. L3[(ij), k] = Lambda_ijk, i <= j."""
    N = L3.shape[1]
    iu, ju, mult = pair_index(N)
    return mm(V[:, iu] * V[:, ju] * mult, L3)


def _cubic_hessians(L3: np.ndarray, V: np.ndarray) -> np.ndarray:
    """The matrices Lambda(., ., v) = sum_k v_k V_k for the rows v of V, (n, N, N)."""
    N = L3.shape[1]
    iu, ju, _ = pair_index(N)
    h = mm(V, L3.T)                                   # (n, P)
    H = np.empty((len(V), N, N))
    H[:, iu, ju] = h
    H[:, ju, iu] = h
    return H


def cubic_states(L3: np.ndarray, n_starts: int, rng, iters: int = 150, tol: float = 1e-11,
                 newton_below: float = 1e-3, trust: float = 0.2, dedupe: float = 0.98):
    """Approximate joint eigenvectors of the V_k, and their eigenvalue arrays.

    The states are the local maxima of T(v) = Lambda(v, v, v) = lambda int psi_v^3 on
    |v| = 1 (lambda > 0). As for phi^4, a large T forces psi_v to concentrate near a
    point, and at a critical point the gradient condition reads

        xi(v) := Lambda(v, v, .) = T(v) v,

    so the expectation array xi(v)_k = <psi_v|V_k|psi_v> = lambda int psi_v^2 u_k is
    parallel to the state itself. It is the candidate point: an average of the arrays
    iota(x) = lambda u(x) over psi_v^2, with its scale lambda |u(x)| kept (unlike the
    rank-one arrays of phi^4, which have trace 1).

    Iteration from random starts: the power step v <- xi(v) / |xi(v)|. T is cubic, not
    convex, so the step is not guaranteed to increase T; a step that lowered it is taken
    back halfway at the next iteration. Once the step is small, a Newton step on the
    sphere is tried: with m = xi(v), mu = T(v) and H = Lambda(., ., v), the Riemannian
    gradient and Hessian are 3 (m - mu v) and 3 P (2H - mu) P, P = 1 - v v^T, so the step
    eta (orthogonal to v) solves A eta = m - mu v with

        A = mu 1 - 2H + 2 (v m^T + m v^T) + (1 - 3 mu) v v^T,

    positive definite exactly near a nondegenerate maximum (Cholesky test), and is
    used if |eta| < trust (otherwise the next attempt for that start waits 5 steps). Maxima reached from several starts are merged when
    <v, v'> > dedupe. Returns the states V (rows), the arrays Xi = xi(V) and T(V).
    """
    N = L3.shape[1]
    V = rng.standard_normal((n_starts, N))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    prev_V = V.copy()
    prev_mu = np.full(n_starts, -np.inf)
    active = np.ones(n_starts, dtype=bool)
    wait = np.zeros(n_starts, dtype=int)             # iteration of the next Newton attempt
    for it in range(iters):
        idx = np.flatnonzero(active)
        if not len(idx):
            break
        Vi = V[idx]
        m = cubic_apply(L3, Vi)
        mu = np.einsum('rk,rk->r', m, Vi)
        worse = mu < prev_mu[idx] - 1e-12 * np.abs(prev_mu[idx])
        if worse.any():                               # take the last step back halfway
            w = idx[worse]
            Vb = prev_V[w] + 0.5 * (V[w] - prev_V[w])
            V[w] = Vb / np.linalg.norm(Vb, axis=1, keepdims=True)
        ok = np.flatnonzero(~worse)
        if not len(ok):
            continue
        Vo, mo, muo = Vi[ok], m[ok], mu[ok]
        G = mo / np.linalg.norm(mo, axis=1, keepdims=True)
        step = 1.0 - np.einsum('rk,rk->r', G, Vo)      # small only near a maximum (T > 0)
        near = np.flatnonzero((np.abs(step) < newton_below) & (np.abs(step) >= tol)
                               & (wait[idx[ok]] <= it))
        if len(near):                                  # Newton steps, all at once
            v, ma, mua = Vo[near], mo[near], muo[near]
            A = -2.0 * _cubic_hessians(L3, v)
            A += 2.0 * (v[:, :, None] * ma[:, None, :] + ma[:, :, None] * v[:, None, :]) \
                + (1.0 - 3.0 * mua)[:, None, None] * (v[:, :, None] * v[:, None, :])
            A[:, np.arange(N), np.arange(N)] += mua[:, None]
            rhs = ma - mua[:, None] * v
            for b in range(len(near)):                 # Cholesky: positive definite near a maximum
                _, eta, info = _lapack.dposv(A[b], rhs[b])
                if info == 0 and np.linalg.norm(eta) < trust:
                    u = v[b] + eta
                    G[near[b]] = u / np.linalg.norm(u)
                else:                                  # not near a maximum yet: retry later
                    wait[idx[ok][near[b]]] = it + 5
        rows = idx[ok]
        prev_V[rows] = Vo
        prev_mu[rows] = muo
        V[rows] = G
        active[rows[np.abs(step) < tol]] = False
    Xi = cubic_apply(L3, V)
    mu = np.einsum('rk,rk->r', Xi, V)
    keep = []
    for r in np.argsort(-mu):
        if mu[r] <= 0:
            continue
        if all(float(V[r] @ V[u]) < dedupe for u in keep):
            keep.append(r)
    keep = np.array(keep, dtype=int)
    return V[keep], Xi[keep], mu[keep]


def heat_pairing(Xi: np.ndarray, omega: np.ndarray, t: float) -> np.ndarray:
    """The procedure's k_t for q = 1: k_t(xi_r, xi_s) = sum_k e^{-t omega_k} xi_rk xi_sk.
    For points, k_t(iota(x), iota(y)) = lambda^2 p_t(x, y)."""
    return mm(Xi * np.exp(-t * omega), Xi.T)


def cubic_coupling(Xi: np.ndarray, omega: np.ndarray, times=(1.5, 2.0, 3.0)):
    """lambda-hat = sup over the points of lim_{t->0} (4 pi t k_t(xi, xi))^{1/2}.

    A point xi = lambda int psi^2 u is the array of a point smeared over psi^2; in the
    interior it behaves as lambda e^{-tau K / 2} delta_x for a smoothing time tau, so
    k_t(xi, xi) ~ lambda^2 / (4 pi (t + tau)). For each point, 1 / k_t is fitted by a
    line in t at the given times (units of 1/omega_N, early enough that the deepest
    points do not yet feel the wall): lambda_r = (4 pi / slope)^{1/2}, tau_r = intercept /
    slope. Returns lambda-hat = max_r lambda_r, the smoothing time of the deepest points
    (median of tau_r over the top quarter of lambda_r), and the lambda_r.
    """
    ts = np.asarray(times, dtype=float) / omega[-1]
    inv = 1.0 / np.array([(Xi * Xi) @ np.exp(-t * omega) for t in ts])      # (nt, R)
    A = np.c_[ts, np.ones_like(ts)]
    coef = np.linalg.lstsq(A, inv, rcond=None)[0]                           # (2, R)
    slope, icpt = coef
    good = slope > 0
    lam_r = np.full(len(slope), np.nan)
    lam_r[good] = np.sqrt(4 * np.pi / slope[good])
    tau_r = np.where(good, icpt / np.where(good, slope, 1.0), np.nan)
    lam = float(np.nanmax(lam_r))
    top = good & (lam_r >= np.nanquantile(lam_r, 0.75))
    tau = float(max(np.nanmedian(tau_r[top]), 0.0))
    return lam, tau, lam_r


def cubic_wall_distances(Xi: np.ndarray, omega: np.ndarray, lam: float, tau: float,
                         times=(1.5, 2.0, 3.0, 4.0, 6.0, 8.0), cap: float = 2.0, floor: float = 0.02):
    """delta-hat = (lim_{t->0} -t log(1 - 4 pi t k_t(xi, xi) / lambda-hat^2))^{1/2}.

    With the smoothing time, s = t + tau plays the role of t: at each time,
    d^2(s) = -s log(1 - h), h = 4 pi s k_t(xi, xi) / lambda-hat^2, which near a straight
    wall equals the squared distance at every s. Near other walls it is
    d^2 - s log C(s) with a slowly varying factor C (curvature, corners, a second
    wall), so the limit is taken by fitting a line in s and evaluating it at s = 0.
    Times where 1 - h < floor (the wall not felt yet) are not used; a point with no
    usable time gets the cap, cap * (t_max + tau)^{1/2}, a lower bound (flag returned).
    """
    ts = np.asarray(times, dtype=float) / omega[-1]
    S = ts + tau
    K = np.array([(Xi * Xi) @ np.exp(-t * omega) for t in ts])              # (nt, R)
    h = 4 * np.pi * S[:, None] * K / lam ** 2
    use = (1.0 - h) > floor
    with np.errstate(divide="ignore", invalid="ignore"):
        d2 = np.where(use, -S[:, None] * np.log(np.where(use, 1.0 - h, 1.0)), np.nan)
    dmax = cap * math.sqrt(ts[-1] + tau)
    d = np.full(Xi.shape[0], dmax)
    for r in range(Xi.shape[0]):
        m = use[:, r]
        if m.sum() >= 2:
            b, a = np.polyfit(S[m], d2[m, r], 1)
            d[r] = math.sqrt(max(a, 0.0))
        elif m.sum() == 1:
            d[r] = math.sqrt(max(float(d2[m, r][0]), 0.0))
    capped = d >= dmax
    return np.minimum(d, dmax), capped


# ---------------------------------------------------------------------------
# The whole pipeline
# ---------------------------------------------------------------------------

def reconstruct(omega, Lam, **kw) -> dict:
    """Reconstruct the drum from (omega, Lambda); see reconstruct_async."""
    return _run_sync(reconstruct_async(omega, Lam, **kw))


def _chart(V, omega, t_dist, uncertainty, seed, say, timings):
    """Local distances between the states, the planar chart and its uncertainty."""
    t1 = time.perf_counter()
    td = t_dist / omega[-1]
    D, tau = local_distances(V, omega, td)
    tau_med = float(np.median(tau))
    X, radius, stress_rms, nloc, ncomp, emb = embed_points(D, 2.5 * math.sqrt(td + tau_med))
    timings["embedding"] = time.perf_counter() - t1
    resolution = 2 * math.pi / math.sqrt(omega[-1])
    if uncertainty:
        say("how well the distances determine the points")
        t1 = time.perf_counter()
        unc = embedding_uncertainty(D, emb["A"], X, emb["labels"], seed=seed)
        timings["uncertainty"] = time.perf_counter() - t1
    else:
        unc = np.zeros(len(X))
    uncertain = unc > 0.5 * resolution
    return {
        "points": X,                      # states in the reconstructed chart
        "n_points": int(len(X)),
        "n_local_pairs": nloc,
        "n_components": int(ncomp),       # > 1: parts not connected at this resolution
        "embedding_rms": stress_rms,      # rms misfit of the local distances
        "embedding_init": emb["init"],    # initial chart kept for each piece
        "uncertainty": unc,               # bootstrap position uncertainty of each point
        "uncertain": uncertain,           # points with uncertainty above half a wavelength
        "ambiguous": bool(uncertain.mean() >= 0.1 or np.median(unc) > 0.3 * resolution),
        "resolution": resolution,
        "t_dist": td,
        "tau_states": tau_med,
    }


def _domain(out, rad, lipschitz=False):
    """The union of the disks B(X_r, rad_r) and its boundary curves (into out)."""
    X, resolution = out["points"], out["resolution"]
    # the distance to the boundary is 1-Lipschitz: d(x_r) <= d(x_s) + |x_r - x_s|
    if lipschitz:
        E = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
        rad = np.minimum(rad, (rad[None, :] + E).min(1))
    loops = disk_union_boundary(X, rad, join_gap=0.1 * resolution)
    out.update({
        "radii": rad,                                       # inscribed-disk radius of each point
        "boundary": loops[0] if loops else np.zeros((0, 2)),  # reconstructed boundary curve
        "boundaries": loops,                                # all outer curves, largest first
        "area": sum(_poly_area_perimeter(P)[0] for P in loops),
        "perimeter": sum(_poly_area_perimeter(P)[1] for P in loops),
    })
    return out


async def reconstruct_async(omega, Lam, seed: int = 0, n_starts: int | None = None,
                            t_dist: float = 8.0, t_fit=(2.0, 4.0, 8.0, 16.0), lipschitz: bool = False,
                            uncertainty: bool = True, overwrite: bool = False, progress=None,
                            ops=None) -> dict:
    """Reconstruct the drum from (omega, Lambda) (phi^4).

    omega : (N,) eigenvalues, nondecreasing.
    Lam   : pair matrix (P, P), P = N(N+1)/2 (see pair_index), or full tensor (N,N,N,N).
    Times are given in units of 1/omega_N. overwrite=True lets the function scale
    the pair matrix in place instead of copying it. uncertainty=False skips the
    bootstrap estimate of the position uncertainty. ops does the large matrix steps
    (LocalOps by default; kac_core.PoolOps in the browser): the result is the same.
    """
    t0 = time.perf_counter()
    global _core_failed
    _core_failed = False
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
    V = await localized_states_async(Cn, N, n_starts or 3 * N, rng, ops=ops)
    timings["states"] = time.perf_counter() - t1

    say("heat-kernel distances and embedding")
    out = _chart(V, omega, t_dist, uncertainty, seed, say, timings)

    say("distances to the boundary")
    t1 = time.perf_counter()
    rad, censored = boundary_distances(V, omega, np.asarray(t_fit, dtype=float) / omega[-1])
    _domain(out, rad, lipschitz)
    timings["boundary"] = time.perf_counter() - t1
    timings["total"] = time.perf_counter() - t0
    out.update({"power": 4, "n_modes": N, "coupling": lam, "timings": timings})
    return out


def reconstruct_cubic(omega, L3, **kw) -> dict:
    """Reconstruct the drum from (omega, Lambda_ijk); see reconstruct_cubic_async."""
    return _run_sync(reconstruct_cubic_async(omega, L3, **kw))


async def reconstruct_cubic_async(omega, L3, seed: int = 0, n_starts: int | None = None,
                                  t_dist: float = 8.0, t_coupling=(1.5, 2.0, 3.0),
                                  t_wall=(1.5, 2.0, 3.0, 4.0, 6.0, 8.0), lipschitz: bool = False,
                                  uncertainty: bool = True, progress=None, ops=None) -> dict:
    """Reconstruct the drum from (omega, Lambda_ijk) (phi^3), by the procedure with q = 1.

    omega : (N,) eigenvalues, nondecreasing.
    L3    : (P, N) matrix L3[(ij), k] = Lambda_ijk, pairs i <= j in pair_index order.
    Step 1: the points xi_r = Lambda(v_r, v_r, .) from the maxima of Lambda(v, v, v)
    (cubic_states). Step 2: the heat pairing k_t(xi, eta) = sum_k e^{-t omega_k} xi_k eta_k;
    lambda-hat from the points (cubic_coupling); local distances from the normalised
    pairing, which is the same for xi_r and v_r (xi_r = T(v_r) v_r). Step 3: delta-hat
    from k_t(xi, xi) / lambda-hat^2 (cubic_wall_distances). Steps 4 and 5 as for phi^4.
    The sign of lambda is not determined by phi^3 data; lambda > 0 is the convention.
    """
    t0 = time.perf_counter()
    global _core_failed
    _core_failed = False
    say = progress or (lambda msg: None)
    omega = np.asarray(omega, dtype=float)
    N = len(omega)
    L3 = np.asarray(L3, dtype=float)
    if L3.shape != (N * (N + 1) // 2, N):
        raise ValueError(f"Lambda_ijk must be a ({N * (N + 1) // 2}, {N}) matrix for N = {N}")
    rng = np.random.default_rng(seed)
    timings = {}

    say("finding approximate joint eigenvectors of the V_k")
    V, Xi, T = cubic_states(L3, n_starts or 3 * N, rng)
    timings["states"] = time.perf_counter() - t0

    say("the coupling from the heat kernel of the points")
    t1 = time.perf_counter()
    lam, tau, lam_r = cubic_coupling(Xi, omega, t_coupling)
    timings["coupling"] = time.perf_counter() - t1

    say("heat-kernel distances and embedding")
    out = _chart(V, omega, t_dist, uncertainty, seed, say, timings)

    say("distances to the boundary")
    t1 = time.perf_counter()
    rad, capped = cubic_wall_distances(Xi, omega, lam, tau, t_wall)
    _domain(out, rad, lipschitz)
    timings["boundary"] = time.perf_counter() - t1
    timings["total"] = time.perf_counter() - t0
    out.update({"power": 3, "n_modes": N, "coupling": lam,
                "coupling_points": lam_r,        # lambda_r of each point; lambda-hat is their sup
                "tau_points": tau,               # smoothing time of the deepest points
                "timings": timings})
    return out


# ---------------------------------------------------------------------------
# Verification only: compare with the original polygon up to a rigid motion
# ---------------------------------------------------------------------------

def _closest_on_polygon(pts: np.ndarray, P: np.ndarray):
    """The closest point of the closed polygon P to each point, and the distance."""
    if len(P) > 200:                                   # a dense outline (a curved drum)
        return _closest_on_outline(pts, P)
    step = max(1, 2_000_000 // max(len(P), 1))        # rows per block (memory)
    if len(pts) > step:
        parts = [_closest_on_polygon(pts[i:i + step], P) for i in range(0, len(pts), step)]
        return np.concatenate([q for q, _ in parts]), np.concatenate([d for _, d in parts])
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


def _closest_on_outline(pts: np.ndarray, P: np.ndarray, k: int = 8):
    """_closest_on_polygon for a polygon with many short edges: first only the edges at the
    k vertices nearest to each point are tried (a k-d tree finds them); points for which
    that does not prove the answer exact are done in full."""
    from scipy.spatial import cKDTree
    n = len(P)
    k = min(k, n)
    rk, near = cKDTree(P).query(pts, k=k)
    near, rk = near.reshape(len(pts), k), rk.reshape(len(pts), k)[:, -1]
    seg = np.concatenate([near, (near - 1) % n], axis=1)          # the edges at those vertices
    A = P[seg]
    AB = P[(seg + 1) % n] - A
    X = pts[:, None, :]
    L2 = np.maximum((AB ** 2).sum(2), 1e-300)
    s = np.clip(((X - A) * AB).sum(2) / L2, 0.0, 1.0)
    proj = A + s[..., None] * AB
    d2 = ((X - proj) ** 2).sum(2)
    j = d2.argmin(1)
    i = np.arange(len(pts))
    q, d2 = proj[i, j], d2[i, j]
    # an edge not tried has both ends at least rk away, so it is at least
    # sqrt(rk^2 - (longest edge / 2)^2) away
    half = 0.5 * float(np.sqrt(np.max(np.sum((np.roll(P, -1, axis=0) - P) ** 2, axis=1))))
    redo = np.flatnonzero(rk ** 2 - half ** 2 < d2 * (1 + 1e-12))
    if len(redo):
        step = max(1, 2_000_000 // n)
        for a in range(0, len(redo), step):
            b = redo[a:a + step]
            X = pts[b][:, None, :]
            A = P[None, :, :]
            AB = np.roll(P, -1, axis=0)[None, :, :] - A
            s = np.clip(((X - A) * AB).sum(2) / np.maximum((AB ** 2).sum(2), 1e-300), 0.0, 1.0)
            pr = A + s[..., None] * AB
            dd = ((X - pr) ** 2).sum(2)
            jj = dd.argmin(1)
            q[b], d2[b] = pr[np.arange(len(b)), jj], dd[np.arange(len(b)), jj]
    return q, np.sqrt(d2)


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
