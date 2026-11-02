// A pool of Web Workers (js/kac_helper.js) for the large steps of the reconstruction:
// the vertex tensor, the product C @ Omega and the power iteration. Python (Pyodide, in
// js/pyodide-worker.js) cuts each step into blocks and awaits the results; see
// kac_core.PoolOps. The workers start on first use.
//
//   self.kacPool = new KacPool(size)
//   await kacPool.share(key, Float64Array)   every worker keeps a copy (U, w, B)
//   await kacPool.drop(key)
//   kacPool.lambdaRows(N, m, coupling, r0, r1, c0)                 -> Promise<Float64Array>
//   kacPool.matmulRows(rows, n, k, A)                               -> Promise<Float64Array>
//   kacPool.powerIterate(N, r, s, V, iters, tol, newtonBelow, trust) -> Promise<Float64Array>

class KacPool {
  constructor(size) {
    this.size = Math.max(1, size | 0);
    this.workers = null;
    this.idle = [];
    this.queue = [];
    this.pending = new Map();
    this.nextId = 1;
    this.started = null;
  }

  _start() {
    if (this.started) return this.started;
    this.workers = [];
    const loads = [];
    for (let i = 0; i < this.size; i++) {
      const w = new Worker(new URL('kac_helper.js', self.location.href));
      this.workers.push(w);
      loads.push(new Promise((resolve, reject) => {
        w.onmessage = (e) => {
          if (e.data.type === 'ready') {
            w.onmessage = (ev) => this._onMessage(w, ev.data);
            w.onerror = (ev) => this._onCrash(w, ev);
            resolve();
          } else if (e.data.type === 'failed') reject(new Error(e.data.error));
        };
        w.onerror = (e) => reject(new Error(e.message || 'a pool worker failed to start'));
      }));
    }
    this.started = Promise.all(loads).then(
      () => { this.idle = this.workers.slice(); },
      (err) => { this.broken = err; for (const w of this.workers) w.terminate(); throw err; },
    );
    return this.started;
  }

  // a worker died (e.g. out of memory): fail its task and everything waiting, so that the
  // caller can fall back to computing locally instead of waiting for ever
  _onCrash(w, e) {
    const err = new Error(`a pool worker crashed: ${e.message || 'unknown error'}`);
    for (const [id, p] of this.pending) { this.pending.delete(id); p.reject(err); }
    this.queue = [];
    this.broken = err;
  }

  _onMessage(w, m) {
    const p = this.pending.get(m.id);
    if (p) {
      this.pending.delete(m.id);
      if (m.type === 'error') p.reject(new Error(m.error));
      else p.resolve(m.data);
    }
    if (p && p.task) {          // a task finished: this worker is free for the next one
      this.idle.push(w);
      this._dispatch();
    }
  }

  _dispatch() {
    while (this.idle.length && this.queue.length) {
      const w = this.idle.shift();
      const { msg, transfer } = this.queue.shift();
      w.postMessage(msg, transfer);
    }
  }

  // a task for any one worker
  _task(msg, transfer = []) {
    if (this.broken) return Promise.reject(this.broken);
    const id = this.nextId++;
    const promise = new Promise((resolve, reject) => this.pending.set(id, { resolve, reject, task: true }));
    this._start().then(() => {
      this.queue.push({ msg: { ...msg, id }, transfer });
      this._dispatch();
    }, (err) => {
      const p = this.pending.get(id);
      if (p) { this.pending.delete(id); p.reject(err); }
    });
    return promise;
  }

  // a message for every worker (sent at once, so it arrives before any later task)
  async _all(msg) {
    if (this.broken) throw this.broken;
    await this._start();
    const done = this.workers.map((w) => {
      const id = this.nextId++;
      const p = new Promise((resolve, reject) => this.pending.set(id, { resolve, reject, task: false }));
      w.postMessage({ ...msg, id });
      return p;
    });
    await Promise.all(done);
  }

  share(key, data) { return this._all({ type: 'share', key, data }); }
  drop(key) { return this._all({ type: 'drop', key }); }

  lambdaRows(N, m, coupling, r0, r1, c0) {
    return this._task({ type: 'lambdaRows', N, m, coupling, r0, r1, c0 });
  }
  matmulRows(rows, n, k, A) {
    A = own(A);
    return this._task({ type: 'matmulRows', rows, n, k, A }, [A.buffer]);
  }
  powerIterate(N, r, s, V, iters, tol, newtonBelow, trust) {
    V = own(V);
    return this._task({ type: 'powerIterate', N, r, s, V, iters, tol, newtonBelow, trust }, [V.buffer]);
  }
}

// an array that owns its whole buffer, so that the buffer can be handed to a worker
function own(a) {
  return a.byteOffset === 0 && a.byteLength === a.buffer.byteLength ? a : a.slice();
}
