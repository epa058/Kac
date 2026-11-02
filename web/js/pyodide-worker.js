// Web Worker that runs ../solver.py, ../reconstruct.py and ../polyfit.py in the browser with
// Pyodide (CPython compiled to WebAssembly, with numpy and scipy). Used when no
// local Python server is available, e.g. on GitHub Pages.
//
// Messages in:  {type: 'solve' | 'reconstruct' | 'fitpoly', id, payload}
// Messages out: {type: 'status', text} | {type: 'ready', versions}
//               {type: 'result', id, json} | {type: 'error', id, message}

const PYODIDE_VERSION = '0.27.7';
const INDEX_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

let pyodide = null;

const status = (text) => self.postMessage({ type: 'status', text });

// Python errors arrive as full tracebacks; keep the final "XxxError: message" line.
function shortError(err) {
  const s = String(err && err.message ? err.message : err).trim();
  if (!s.includes('Traceback')) return s;
  const lines = s.split('\n').map((l) => l.trim()).filter(Boolean);
  const last = [...lines].reverse().find((l) => /^[A-Za-z_][\w.]*(Error|Exception|Exit)\b/.test(l));
  return last || lines[lines.length - 1];
}

// The compiled core (C++ built as WebAssembly: kac_core.js/.wasm, or kac_core_simd.js/.wasm
// where the browser has WebAssembly SIMD), seen from Python as two global objects (see
// kac_core.py):
//   kacCore  the eigensolver and the planar embedding, called directly;
//   kacPool  a pool of Web Workers (kac_pool.js, kac_helper.js) for the large steps of the
//            reconstruction, which Python awaits (solver.reconstruct_json_async).
// Optional: without them Python uses numpy and scipy, with the same results.
// ?core=off on the page turns all of it off, ?pool=off only the pool (to compare speeds).
async function loadCompiledCore() {
  const q = new URL(self.location.href).searchParams;
  if (q.get('core') === 'off') return 'numpy/scipy (C++ turned off)';
  try {
    importScripts('kac_core_api.js', 'kac_pool.js');
    self.kacCore = await loadKacCore();
  } catch (err) {
    console.warn('compiled core not available; using numpy/scipy:', err);
    return 'numpy/scipy';
  }
  let pool = 'no worker pool';
  if (q.get('pool') !== 'off') {
    const n = Math.max(1, Math.min(8, (self.navigator && self.navigator.hardwareConcurrency) || 2));
    self.kacPool = new KacPool(n);                 // its workers start on first use
    pool = `pool of ${n} workers`;
  }
  return `C++ (WebAssembly${self.kacCore.simd ? ' SIMD' : ''}, ${pool})`;
}

async function init() {
  status('Downloading the Python runtime…');
  importScripts(INDEX_URL + 'pyodide.js');
  const compiled = await loadCompiledCore();
  pyodide = await self.loadPyodide({ indexURL: INDEX_URL });
  status('Loading numpy and scipy…');
  await pyodide.loadPackage(['numpy', 'scipy']);
  const missing = ['numpy', 'scipy'].filter((name) => !(name in pyodide.loadedPackages));
  if (missing.length) {
    throw new Error(`could not download ${missing.join(' and ')} from cdn.jsdelivr.net ` +
                    '(offline, or blocked by a network filter or browser extension?)');
  }
  status('Loading the solver…');
  for (const name of ['solver.py', 'reconstruct.py', 'polyfit.py', 'kac_core.py']) {
    const resp = await fetch(new URL(`../${name}`, self.location.href), { cache: 'no-cache' });
    if (!resp.ok) throw new Error(`could not fetch ${name} (HTTP ${resp.status})`);
    pyodide.FS.writeFile(`/home/pyodide/${name}`, await resp.text());
  }
  const versions = pyodide.runPython(`
import sys, json
if '/home/pyodide' not in sys.path:
    sys.path.insert(0, '/home/pyodide')
import numpy, scipy, solver, reconstruct, polyfit
json.dumps({'python': sys.version.split()[0], 'numpy': numpy.__version__, 'scipy': scipy.__version__})
`);
  return { ...JSON.parse(versions), compiled };
}

const ready = init().then(
  (versions) => { self.postMessage({ type: 'ready', versions, pyodide: PYODIDE_VERSION }); return true; },
  (err) => {
    console.error(err);
    self.postMessage({ type: 'error', id: null, message: `Python failed to load: ${shortError(err)}` });
    return false;
  },
);

const ENTRY = { solve: 'solver.solve_json', reconstruct: 'solver.reconstruct_json', fitpoly: 'solver.fitpoly_json' };
// run as coroutines, so that Python can await the worker pool
const ASYNC_ENTRY = { reconstruct: 'solver.reconstruct_json_async' };

self.onmessage = async (e) => {
  const msg = e.data;
  if (!(msg.type in ENTRY)) return;
  const ok = await ready;
  if (!ok) {
    self.postMessage({ type: 'error', id: msg.id, message: 'the in-browser Python runtime did not load' });
    return;
  }
  try {
    pyodide.globals.set('_kac_request', JSON.stringify(msg.payload));
    const json = msg.type in ASYNC_ENTRY
      ? await pyodide.runPythonAsync(`await ${ASYNC_ENTRY[msg.type]}(_kac_request)`)
      : pyodide.runPython(`${ENTRY[msg.type]}(_kac_request)`);
    self.postMessage({ type: 'result', id: msg.id, json });
  } catch (err) {
    console.error(err);
    self.postMessage({ type: 'error', id: msg.id, message: shortError(err) });
  }
};
