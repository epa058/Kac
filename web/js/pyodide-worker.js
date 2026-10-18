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

async function init() {
  status('Downloading the Python runtime…');
  importScripts(INDEX_URL + 'pyodide.js');
  pyodide = await self.loadPyodide({ indexURL: INDEX_URL });
  status('Loading numpy and scipy…');
  await pyodide.loadPackage(['numpy', 'scipy']);
  const missing = ['numpy', 'scipy'].filter((name) => !(name in pyodide.loadedPackages));
  if (missing.length) {
    throw new Error(`could not download ${missing.join(' and ')} from cdn.jsdelivr.net ` +
                    '(offline, or blocked by a network filter or browser extension?)');
  }
  status('Loading the solver…');
  for (const name of ['solver.py', 'reconstruct.py', 'polyfit.py']) {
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
  return JSON.parse(versions);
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
    const json = pyodide.runPython(`${ENTRY[msg.type]}(_kac_request)`);
    self.postMessage({ type: 'result', id: msg.id, json });
  } catch (err) {
    console.error(err);
    self.postMessage({ type: 'error', id: msg.id, message: shortError(err) });
  }
};
