"""The compiled core of the Kac viewer (C++, see kac_*.cpp), as seen from Python.

Everything here is optional: each function returns None when no compiled core is
available, and solver.py / reconstruct.py then use their own numpy code, which gives
the same numbers.

Where the compiled core comes from:

  - in the browser (Pyodide): the WebAssembly build, which js/pyodide-worker.js loads
    before Python and exposes as the JavaScript object ``kacCore``; for the large steps
    of the reconstruction it also starts a pool of Web Workers, ``kacPool``, each
    running the same module (js/kac_pool.js, js/kac_helper.js);
  - natively (python serve.py): a shared library next to this file, ``kac_core.dll``
    (Windows), ``libkac_core.dylib`` (macOS) or ``libkac_core.so``.

Functions:
  lowest_eigenpairs(Kf, Mf, k)   the eigensolver (kac_eigs.cpp)
  glue(D, A), smacof(D, W, X)    the planar embedding (kac_embed.cpp)
  pool_ops()                     the large steps on the worker pool (kac_kernels.cpp),
                                 browser only; None natively, where numpy's BLAS is
                                 already multi-threaded
"""

from __future__ import annotations

import ctypes
import math
import os
import sys

import numpy as np

TOL = 1e-10
SEED = 0

_lib = None          # ctypes library (native)
_js = None           # the JavaScript object kacCore (Pyodide)
_tried = False
backend = None       # "wasm", "native" or None, for reporting

_ip = ctypes.POINTER(ctypes.c_int)
_dp = ctypes.POINTER(ctypes.c_double)


def _load():
    global _lib, _js, _tried, backend
    if _tried:
        return
    _tried = True
    if sys.platform == "emscripten":                      # Pyodide
        try:
            import js
            core = getattr(js, "kacCore", None)
            if core is not None:
                _js, backend = core, "wasm"
        except ImportError:
            pass
        return
    here = os.path.dirname(os.path.abspath(__file__))
    name = {"win32": "kac_core.dll", "darwin": "libkac_core.dylib"}.get(sys.platform, "libkac_core.so")
    path = os.path.join(here, name)
    if not os.path.exists(path):
        return
    try:
        lib = ctypes.CDLL(path)
    except OSError:
        return
    lib.kac_eigs_csc.argtypes = [ctypes.c_int, _ip, _ip, _dp, _ip, _ip, _dp, ctypes.c_int,
                                 ctypes.c_double, ctypes.c_int, _dp, _dp, _dp]
    lib.kac_glue.argtypes = [ctypes.c_int, _dp, _dp, _dp]
    lib.kac_smacof.argtypes = [ctypes.c_int, _dp, _dp, _dp, ctypes.c_int, ctypes.c_double, _dp]
    lib.kac_lambda_rows.argtypes = [ctypes.c_int, ctypes.c_int, _dp, _dp, ctypes.c_double,
                                    ctypes.c_int, ctypes.c_int, ctypes.c_int, _dp]
    lib.kac_matmul_rows.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _dp, _dp, _dp]
    lib.kac_power_iterate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, _dp, _dp,
                                      ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double]
    for f in ("kac_eigs_csc", "kac_glue", "kac_smacof", "kac_lambda_rows", "kac_matmul_rows",
              "kac_power_iterate"):
        getattr(lib, f).restype = ctypes.c_int
    _lib, backend = lib, "native"


def available() -> bool:
    _load()
    return _lib is not None or _js is not None


def _d(a: np.ndarray):
    return a.ctypes.data_as(_dp)


def _i(a: np.ndarray):
    return a.ctypes.data_as(_ip)


def _f64(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def _to_js(a: np.ndarray):
    from pyodide.ffi import to_js
    return to_js(memoryview(np.ascontiguousarray(a).ravel()))   # 1-d buffer -> typed array (a copy)


# The results of the WebAssembly calls arrive as JsProxy objects; Python frees them like
# any other object (a JsProxy has no destroy(): that is the JavaScript side's PyProxy).
def _from_js(arr, shape) -> np.ndarray:
    return np.frombuffer(arr.to_py(), dtype=np.float64).reshape(shape).copy()


# ---------------------------------------------------------------------------------------
# The eigensolver
# ---------------------------------------------------------------------------------------

def _csc(A):
    A = A.tocsc()
    return (np.ascontiguousarray(A.indptr, dtype=np.int32),
            np.ascontiguousarray(A.indices, dtype=np.int32),
            np.ascontiguousarray(A.data, dtype=np.float64))


def lowest_eigenpairs(Kf, Mf, k: int):
    """(w, V, info) with w ascending and V[:, j] M-orthonormal, or None if unavailable."""
    _load()
    if _lib is None and _js is None:
        return None
    n = Kf.shape[0]
    Kp, Ki, Kx = _csc(Kf)
    Mp, Mi, Mx = _csc(Mf)
    if _lib is not None:
        w = np.empty(k)
        V = np.empty((k, n))                               # row j = eigenvector j
        info = np.zeros(5)
        rc = _lib.kac_eigs_csc(n, _i(Kp), _i(Ki), _d(Kx), _i(Mp), _i(Mi), _d(Mx), int(k), TOL, SEED,
                               _d(w), _d(V), _d(info))
    else:
        res = _js.eigs(n, *(_to_js(a) for a in (Kp, Ki, Kx, Mp, Mi, Mx)), int(k), TOL, SEED)
        rc = int(res.rc)
        if rc == 0:
            w = _from_js(res.w, (k,))
            V = _from_js(res.V, (k, n))
            info = _from_js(res.info, (5,))
    if rc != 0:
        raise RuntimeError(f"kac_eigs failed with code {rc}")
    return w, V.T, {"factor": info[0], "lanczos": info[1], "ritz": info[2], "steps": int(info[3]),
                    "passes": int(info[4])}


# ---------------------------------------------------------------------------------------
# The planar embedding
# ---------------------------------------------------------------------------------------

def glue(D: np.ndarray, A: np.ndarray):
    """reconstruct.glue_patches in C++: n x 2 positions, or None if unavailable."""
    _load()
    if _lib is None and _js is None:
        return None
    n = len(A)
    D, A = _f64(D), _f64(A)
    if _lib is not None:
        X = np.empty((n, 2))
        rc = _lib.kac_glue(n, _d(D), _d(A), _d(X))
    else:
        res = _js.glue(n, _to_js(D), _to_js(A))
        rc = int(res.rc)
        X = _from_js(res.X, (n, 2)) if rc == 0 else None
    if rc != 0:
        raise np.linalg.LinAlgError(f"kac_glue failed with code {rc}")
    return X


def smacof(D: np.ndarray, W: np.ndarray, X: np.ndarray, iters: int, tol: float):
    """reconstruct._smacof in C++: (X, stress), or None if unavailable."""
    _load()
    if _lib is None and _js is None:
        return None
    n = len(D)
    D, W = _f64(D), _f64(W)
    X = np.array(X, dtype=np.float64, order="C")
    if _lib is not None:
        out = np.zeros(2)
        rc = _lib.kac_smacof(n, _d(D), _d(W), _d(X), int(iters), float(tol), _d(out))
        stress = float(out[0])
    else:
        res = _js.smacof(n, _to_js(D), _to_js(W), _to_js(X), int(iters), float(tol))
        rc = int(res.rc)
        if rc == 0:
            X = _from_js(res.X, (n, 2))
            stress = float(res.stress)
    if rc != 0:
        raise np.linalg.LinAlgError(f"kac_smacof failed with code {rc}")
    return X, stress


# ---------------------------------------------------------------------------------------
# The large steps on a pool of workers
# ---------------------------------------------------------------------------------------

def _triangle_blocks(P: int, parts: int):
    """Row blocks [r0, r1) for the upper triangle of a P x P matrix: block rows r0..r1,
    columns r0..P, cut so that the blocks (rectangles of (r1 - r0) x (P - r0) entries)
    are about equally large. About `parts` blocks."""
    parts = max(1, min(parts, P))

    def cut(T):
        blocks, r0 = [], 0
        while r0 < P:
            r1 = min(P, r0 + max(1, int(math.ceil(T / (P - r0)))))
            blocks.append((r0, r1))
            r0 = r1
        return blocks

    lo, hi = 1.0, float(P) * P                       # the block size: bisect for `parts` blocks
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if len(cut(mid)) > parts:
            lo = mid
        else:
            hi = mid
    return cut(hi)


def _even_blocks(n: int, parts: int):
    parts = max(1, min(parts, n))
    edges = np.linspace(0, n, parts + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a]


async def _in_order(blocks, start, window):
    """Start start(*block) for the blocks, at most `window` at a time, and yield
    (block, result) in the order of the blocks."""
    from collections import deque
    queue, rest = deque(), iter(blocks)
    for b in rest:
        queue.append((b, start(*b)))
        if len(queue) >= window:
            break
    while queue:
        b, job = queue.popleft()
        res = await job
        nxt = next(rest, None)
        if nxt is not None:
            queue.append((nxt, start(*nxt)))
        yield b, res


class PoolError(RuntimeError):
    """The worker pool failed (it did not start, or a worker crashed)."""


class PoolOps:
    """The three large steps of the reconstruction, cut into blocks that the workers of
    a pool compute side by side. ``pool`` runs the C++ kernels: in the browser it is the
    JavaScript kacPool (Web Workers), for tests natively it can be ThreadPool below.
    The blocks are put together here, so the result is the same matrix as numpy's."""

    def __init__(self, pool):
        self.pool = pool
        self.size = max(1, int(pool.size))
        self.label = f"C++ on {self.size} {getattr(pool, 'kind', 'workers')}"

    async def vertex_tensor(self, modes: np.ndarray, weights: np.ndarray, coupling: float, n: int):
        """solver.vertex_tensor: the pair matrix C[(ij),(kl)] = coupling * sum_x w_x u_i u_j u_k u_l."""
        U = modes[:n]
        used = np.flatnonzero((weights > 0) & np.any(U != 0, axis=0))
        U, w = _f64(U[:, used]), _f64(weights[used])
        P = n * (n + 1) // 2
        await self.pool.share("U", U)
        await self.pool.share("w", w)
        blocks = _triangle_blocks(P, 3 * self.size)
        jobs = [self.pool.lambda_rows(n, len(used), float(coupling), r0, r1, r0) for r0, r1 in blocks]
        C = np.empty((P, P))
        for (r0, r1), job in zip(blocks, jobs):
            C[r0:r1, r0:] = await job
        for r0, r1 in blocks:                    # the lower triangle from the upper one
            Dg = C[r0:r1, r0:r1]
            Dg[...] = np.triu(Dg) + np.triu(Dg, 1).T
            C[r1:, r0:r1] = C[r0:r1, r1:].T
        await self.pool.drop("U")
        await self.pool.drop("w")
        return C

    async def matmul(self, A: np.ndarray, B: np.ndarray):
        """A @ B, by blocks of rows of A. Each block of A is copied to a worker, so only
        2 x size blocks are under way at a time (A can be the 200 MB pair matrix)."""
        B = _f64(B)
        await self.pool.share("B", B)
        blocks = _even_blocks(A.shape[0], 4 * self.size)
        out = np.empty((A.shape[0], B.shape[1]))
        start = lambda r0, r1: self.pool.matmul_rows(_f64(A[r0:r1]), B.shape[0], B.shape[1])
        async for (r0, r1), res in _in_order(blocks, start, 2 * self.size):
            out[r0:r1] = res
        await self.pool.drop("B")
        return out

    async def power_iterate(self, B: np.ndarray, V: np.ndarray, N: int, iters: int, tol: float,
                            newton_below: float, trust: float):
        """reconstruct._power_iterate, by blocks of starts."""
        B = _f64(B)
        await self.pool.share("B", B)
        blocks = _even_blocks(len(V), 3 * self.size)
        jobs = [self.pool.power_iterate(N, B.shape[1], _f64(V[a:b]), iters, tol, newton_below, trust)
                for a, b in blocks]
        out = np.empty_like(V)
        for (a, b), job in zip(blocks, jobs):
            out[a:b] = await job
        await self.pool.drop("B")
        return out


class _JsPool:
    """The browser's kacPool, with numpy in and out. Its failures become PoolError."""

    kind = "Web Workers"

    def __init__(self, js_pool):
        self.js = js_pool
        self.size = int(js_pool.size)

    async def share(self, key, a):
        try:
            await self.js.share(key, _to_js(a.ravel()))
        except Exception as err:
            raise PoolError(str(err)) from err

    async def drop(self, key):
        try:
            await self.js.drop(key)
        except Exception as err:
            raise PoolError(str(err)) from err

    # The task methods start the work at once (a JavaScript promise) and return an
    # awaitable for the result, so that all blocks are queued before the first is awaited.
    @staticmethod
    async def _result(promise, shape):
        try:
            res = await promise
        except Exception as err:
            raise PoolError(str(err)) from err
        return _from_js(res, shape)

    def lambda_rows(self, N, m, coupling, r0, r1, c0):
        P = N * (N + 1) // 2
        return self._result(self.js.lambdaRows(N, m, coupling, r0, r1, c0), (r1 - r0, P - c0))

    def matmul_rows(self, A, n, k):
        return self._result(self.js.matmulRows(A.shape[0], n, k, _to_js(A.ravel())), (A.shape[0], k))

    def power_iterate(self, N, r, V, iters, tol, newton_below, trust):
        return self._result(self.js.powerIterate(N, r, V.shape[0], _to_js(V.ravel()), iters, tol,
                                                 newton_below, trust), V.shape)


def pool_ops():
    """PoolOps on the browser's worker pool, or None (natively, or if the pool failed)."""
    if sys.platform != "emscripten":
        return None
    try:
        import js
        p = getattr(js, "kacPool", None)
        if p is None or int(p.size) < 1:
            return None
        return PoolOps(_JsPool(p))
    except Exception:
        return None


class ThreadPool:
    """A native stand-in for the browser's pool (threads running the same C++ kernels),
    used to test PoolOps without a browser."""

    kind = "threads"

    def __init__(self, size: int = 4):
        import concurrent.futures as cf
        _load()
        if _lib is None:
            raise RuntimeError("the native kac_core library is not available")
        self.size = size
        self.ex = cf.ThreadPoolExecutor(size)
        self.shared = {}

    async def share(self, key, a):
        self.shared[key] = _f64(a)

    async def drop(self, key):
        self.shared.pop(key, None)

    def _job(self, fn):
        import asyncio
        return asyncio.wrap_future(self.ex.submit(fn))

    def lambda_rows(self, N, m, coupling, r0, r1, c0):
        P = N * (N + 1) // 2
        U, w = self.shared["U"], self.shared["w"]

        def run():
            out = np.empty((r1 - r0, P - c0))
            if _lib.kac_lambda_rows(N, m, _d(U), _d(w), coupling, r0, r1, c0, _d(out)) != 0:
                raise RuntimeError("kac_lambda_rows failed")
            return out
        return self._job(run)

    def matmul_rows(self, A, n, k):
        B = self.shared["B"]

        def run():
            out = np.empty((A.shape[0], k))
            if _lib.kac_matmul_rows(A.shape[0], n, k, _d(A), _d(B), _d(out)) != 0:
                raise RuntimeError("kac_matmul_rows failed")
            return out
        return self._job(run)

    def power_iterate(self, N, r, V, iters, tol, newton_below, trust):
        B = self.shared["B"]

        def run():
            out = np.array(V, dtype=np.float64, order="C")
            if _lib.kac_power_iterate(N, r, len(out), _d(B), _d(out), iters, tol, newton_below, trust) < 0:
                raise RuntimeError("kac_power_iterate failed")
            return out
        return self._job(run)
