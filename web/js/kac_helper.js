// A worker of the pool (js/kac_pool.js): runs the large kernels of the compiled core
// (kac_kernels.cpp) on the blocks it is sent.
//
// Messages in:  {type: 'share', id, key, data}   keep `data` (Float64Array) under `key`
//               {type: 'drop', id, key}
//               {type: 'lambdaRows' | 'matmulRows' | 'powerIterate', id, ...}
// Messages out: {type: 'ready', simd} | {type: 'failed', error}
//               {type: 'done', id, data?} | {type: 'error', id, error}

importScripts('kac_core_api.js');

let core = null;
const shared = new Map();   // key -> pointer into the module's memory

const ready = loadKacCore().then(
  (c) => { core = c; self.postMessage({ type: 'ready', simd: c.simd }); return true; },
  (err) => { self.postMessage({ type: 'failed', error: String(err) }); return false; },
);

function sharedPtr(key) {
  const p = shared.get(key);
  if (p === undefined) throw new Error(`no shared array "${key}"`);
  return p;
}

// run a kernel that writes `count` doubles; returns them as a fresh Float64Array
function withOutput(count, fn) {
  const out = core.alloc(count);
  try {
    const rc = fn(out);
    if (rc < 0) throw new Error(`kernel failed (${rc})`);
    return core.read(out, count);
  } finally {
    core.free(out);
  }
}

const OPS = {
  share(m) {
    if (shared.has(m.key)) core.free(shared.get(m.key));
    shared.set(m.key, core.put(m.data));
  },
  drop(m) {
    if (shared.has(m.key)) { core.free(shared.get(m.key)); shared.delete(m.key); }
  },
  lambdaRows(m) {
    const P = m.N * (m.N + 1) / 2;
    return withOutput((m.r1 - m.r0) * (P - m.c0), (out) => core.mod._kac_lambda_rows(
      m.N, m.m, sharedPtr('U'), sharedPtr('w'), m.coupling, m.r0, m.r1, m.c0, out));
  },
  matmulRows(m) {
    const pA = core.put(m.A);
    try {
      return withOutput(m.rows * m.k, (out) => core.mod._kac_matmul_rows(m.rows, m.n, m.k, pA, sharedPtr('B'), out));
    } finally {
      core.free(pA);
    }
  },
  powerIterate(m) {
    const pV = core.put(m.V);
    try {
      const rc = core.mod._kac_power_iterate(m.N, m.r, m.s, sharedPtr('B'), pV, m.iters, m.tol,
        m.newtonBelow, m.trust);
      if (rc < 0) throw new Error(`kac_power_iterate failed (${rc})`);
      return core.read(pV, m.s * m.N);
    } finally {
      core.free(pV);
    }
  },
};

self.onmessage = async (e) => {
  const m = e.data;
  if (!(await ready)) {
    self.postMessage({ type: 'error', id: m.id, error: 'the compiled core did not load' });
    return;
  }
  try {
    const data = OPS[m.type](m);
    if (data) self.postMessage({ type: 'done', id: m.id, data }, [data.buffer]);
    else self.postMessage({ type: 'done', id: m.id });
  } catch (err) {
    self.postMessage({ type: 'error', id: m.id, error: String(err && err.message ? err.message : err) });
  }
};
