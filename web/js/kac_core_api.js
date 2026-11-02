// JavaScript side of the compiled core (kac_eigs.cpp, kac_embed.cpp, kac_kernels.cpp built
// with Emscripten as kac_core.js + kac_core.wasm, and as kac_core_simd.js + .wasm with
// WebAssembly SIMD). For classic workers: js/pyodide-worker.js and js/kac_helper.js.
//
//   importScripts('kac_core_api.js');
//   const core = await loadKacCore();          // picks the SIMD build if the browser has it
//   core.eigs(n, Kp, Ki, Kx, Mp, Mi, Mx, k, tol, seed)   -> { rc, w, V, info }
//   core.glue(n, D, A)                         -> { rc, X }
//   core.smacof(n, D, W, X, iters, tol)        -> { rc, X, stress, iters }
//
// Arrays are typed arrays in numpy's row-major order (Int32Array for indices, Float64Array
// otherwise); results are fresh Float64Arrays. The pointer-level helpers (put, alloc,
// read, free) are used by js/kac_helper.js for the large kernels.

// The smallest module that uses a SIMD instruction (as in the wasm-feature-detect library).
const KAC_SIMD_TEST = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3,
  2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11]);

async function loadKacCore() {
  const simd = typeof WebAssembly === 'object' && WebAssembly.validate(KAC_SIMD_TEST);
  importScripts(simd ? 'kac_core_simd.js' : 'kac_core.js');
  const mod = await createKacCore();

  const put = (arr) => {
    const bytes = arr.BYTES_PER_ELEMENT;
    const p = mod._malloc(Math.max(1, arr.length * bytes));
    if (!p) throw new Error('out of memory in the compiled core');
    if (bytes === 4) mod.HEAP32.set(arr, p >> 2);
    else mod.HEAPF64.set(arr, p >> 3);
    return p;
  };
  const alloc = (count) => {
    const p = mod._malloc(Math.max(1, count * 8));
    if (!p) throw new Error('out of memory in the compiled core');
    return p;
  };
  const read = (p, count) => mod.HEAPF64.slice(p >> 3, (p >> 3) + count);  // after the call: the heap may have grown
  const free = (p) => mod._free(p);

  // run fn with the given inputs copied in and `outs` output buffers allocated; free all
  const call = (inputs, outs, fn) => {
    const ptrs = [];
    try {
      const ins = inputs.map((a) => { const p = put(a); ptrs.push(p); return p; });
      const os = outs.map((n) => { const p = alloc(n); ptrs.push(p); return p; });
      return fn(ins, os);
    } finally {
      for (const p of ptrs) free(p);
    }
  };

  return {
    simd, mod, put, alloc, read, free,

    eigs(n, Kp, Ki, Kx, Mp, Mi, Mx, k, tol = 1e-10, seed = 0) {
      return call([Kp, Ki, Kx, Mp, Mi, Mx], [k, n * k, 5], (a, [pw, pV, pInfo]) => {
        const rc = mod._kac_eigs_csc(n, ...a, k, tol, seed, pw, pV, pInfo);
        if (rc !== 0) return { rc };
        return { rc, w: read(pw, k), V: read(pV, n * k), info: read(pInfo, 5) };
      });
    },

    glue(n, D, A) {
      return call([D, A], [2 * n], ([pD, pA], [pX]) => {
        const rc = mod._kac_glue(n, pD, pA, pX);
        return rc !== 0 ? { rc } : { rc, X: read(pX, 2 * n) };
      });
    },

    smacof(n, D, W, X, iters, tol) {
      return call([D, W, X], [2], ([pD, pW, pX], [pOut]) => {
        const rc = mod._kac_smacof(n, pD, pW, pX, iters, tol, pOut);
        if (rc !== 0) return { rc };
        const out = read(pOut, 2);
        return { rc, X: read(pX, 2 * n), stress: out[0], iters: out[1] };
      });
    },
  };
}
