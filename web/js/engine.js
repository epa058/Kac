// Where the eigenmodes are computed.
//
//  - 'server':  the page was opened through serve.py, which answers api/health
//               and runs solver.py natively.
//  - 'pyodide': no server (e.g. GitHub Pages): solver.py runs in the browser in a
//               Web Worker, with numpy and scipy compiled to WebAssembly.
//
// ?engine=pyodide or ?engine=server in the URL forces a choice.

class ServerEngine {
  constructor() {
    this.kind = 'server';
    this.label = 'Python (local server)';
    this.ready = Promise.resolve(true);
  }
  solve(payload) { return this._post('api/solve', payload); }
  reconstruct(payload) { return this._post('api/reconstruct', payload); }
  fitPolygon(payload) { return this._post('api/fitpoly', payload); }
  async _post(url, payload) {
    const resp = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const res = await resp.json();
    if (!resp.ok || res.error) throw new Error(res.error || `server error ${resp.status}`);
    return res;
  }
}

class PyodideEngine {
  constructor(onStatus) {
    this.kind = 'pyodide';
    this.label = 'Python in your browser (Pyodide)';
    this.onStatus = onStatus;
    this.pending = new Map();
    this.nextId = 1;
    this.statusText = 'starting…';
    this.failed = null;
    // ?core=off turns the compiled (C++) core off, ?pool=off only its worker pool
    const url = new URL('./pyodide-worker.js', import.meta.url);
    const q = new URLSearchParams(location.search);
    for (const key of ['core', 'pool']) if (q.get(key)) url.searchParams.set(key, q.get(key));
    this.worker = new Worker(url);
    this.ready = new Promise((resolve) => { this._resolveReady = resolve; });
    this.worker.onmessage = (e) => this._onMessage(e.data);
    this.worker.onerror = (e) => this._fail(e.message || 'the solver worker crashed');
  }
  _setStatus(text, state) {
    this.statusText = text;
    if (this.onStatus) this.onStatus(text, state);
  }
  _fail(message) {
    this.failed = message;
    this._setStatus(message, 'error');
    this._resolveReady(false);
    for (const { reject } of this.pending.values()) reject(new Error(message));
    this.pending.clear();
  }
  _onMessage(m) {
    if (m.type === 'status') this._setStatus(m.text, 'loading');
    else if (m.type === 'ready') {
      const v = m.versions;
      this.versions = v;
      this._setStatus(`ready (Pyodide ${m.pyodide}, Python ${v.python}, scipy ${v.scipy}, compiled core: ${v.compiled})`, "ready");
      this._resolveReady(true);
    } else if (m.type === 'result') {
      const p = this.pending.get(m.id);
      if (!p) return;
      this.pending.delete(m.id);
      let res;
      try { res = JSON.parse(m.json); } catch (err) { p.reject(err); return; }
      if (res.error) {
        if (res.traceback) console.error(res.traceback);
        p.reject(new Error(res.error));
      } else p.resolve(res);
    } else if (m.type === 'error') {
      if (m.id === null) { this._fail(m.message); return; }
      const p = this.pending.get(m.id);
      if (p) { this.pending.delete(m.id); p.reject(new Error(m.message)); }
    }
  }
  solve(payload) { return this._request('solve', payload); }
  reconstruct(payload) { return this._request('reconstruct', payload); }
  fitPolygon(payload) { return this._request('fitpoly', payload); }
  async _request(type, payload) {
    const ok = await this.ready;
    if (!ok) throw new Error(this.failed || 'the in-browser Python runtime did not load');
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ type, id, payload });
    });
  }
}

async function serverAvailable() {
  try {
    const r = await fetch('api/health', { cache: 'no-store' });
    if (!r.ok) return false;
    const j = await r.json();
    return !!(j && j.ok);
  } catch {
    return false;
  }
}

export async function createEngine(onStatus) {
  const forced = new URLSearchParams(location.search).get('engine');
  const staticHost = location.hostname.endsWith('github.io');   // no server to ask
  if (forced !== 'pyodide' && (forced === 'server' || (!staticHost && await serverAvailable()))) {
    const eng = new ServerEngine();
    if (onStatus) onStatus('ready', 'ready');
    return eng;
  }
  return new PyodideEngine(onStatus);
}
