// Nonlinear (phi^p, p = 3 or 4) membrane, Galerkin-truncated to the computed modes.
//
//   phi_tt - Delta phi + lambda/(p-1)! phi^(p-1) = 0,   phi = 0 on the boundary,
//
// from the action  int (1/2 phi_t^2 - 1/2 |grad phi|^2 - lambda/p! phi^p).
// With phi = sum_n a_n(t) u_n(x) this is, for p = 4,
//
//   a_l'' + omega_l a_l + (1/6) sum_ijk Lambda_ijkl a_i a_j a_k = 0,
//   Lambda_ijkl = lambda int u_i u_j u_k u_l dx,
//
// and for p = 3,  a_l'' + omega_l a_l + (1/2) sum_ij Lambda_ijl a_i a_j = 0 with
// Lambda_ijl = lambda int u_i u_j u_l dx.
//
// The force is evaluated on the mesh, e.g. (1/6) sum_ijk Lambda_ijkl a_i a_j a_k =
// (lambda/6) sum_x w_x u_l(x) phi(x)^3, with the same nodal quadrature weights w_x
// that solver.vertex_tensor and solver.cubic_vertex use, so the two are identical.
//
// For p = 3 the potential (lambda/6) phi^3 is unbounded below: a large enough field
// runs away to phi -> -infinity (for lambda > 0) in finite time. The run stops there
// and records the time (this.escaped).
//
// Time stepping: Strang splitting, exact harmonic rotation of every mode for
// dt and a nonlinear kick of dt/2 on each side (symplectic; exact when lambda = 0).
//
// Timeline: the state at any time t is computed on a fixed grid of steps h from
// t = 0, with checkpoints every M steps, and one partial step from the last grid
// point to t. So the state at t is the same whether it is reached by playing or by
// dragging the time slider, forwards or backwards.

export class PhiPDynamics {
  constructor(sol, power = 4) {
    this.sol = sol;
    this.power = power === 3 ? 3 : 4;
    this.k = sol.k;
    this.n = sol.n;
    this.nu = Float64Array.from(sol.evals, (w) => Math.sqrt(w));
    this.a = new Float64Array(this.k);
    this.b = new Float64Array(this.k);       // da/dt
    this.f = new Float64Array(this.k);       // cubic force at the current a
    this.phi = new Float32Array(this.n);     // phi at the nodes
    this.g = new Float64Array(this.n);
    this.lambda = 0;
    this.t = 0;
    this.phiMax = 0;
  }

  // phi(x, 0) = amp * u_j(x) / max|u_j|,  phi_t(x, 0) = 0
  reset(j, amp, lambda) {
    this.lambda = lambda;
    this.a.fill(0); this.b.fill(0);
    this.a[j] = amp / this.sol.umax[j];
    this.t = 0;
    this.escaped = null;
    this.amp0 = amp;
    this._force();
    this.E0 = this.energy().total;
    // Fixed step: resolves the fastest mode and the local nonlinear frequency, the
    // square root of V''(phi) = lambda/2 phi^2 (p = 4) or lambda |phi| (p = 3), with
    // |phi| allowed to grow to 1.5 times its initial peak.
    const A = 1.5 * amp;
    const stiff = this.sol.evals[this.k - 1] + (this.power === 3 ? Math.abs(lambda) * A : 0.5 * Math.abs(lambda) * A * A);
    this.h = 0.45 / Math.sqrt(stiff);
    this.M = 64;
    this.ckpt = [this._save()];              // states at steps 0, M, 2M, ...
    this.gridN = 0;                          // the last grid state computed, at step gridN
    this.gridA = Float64Array.from(this.a);
    this.gridB = Float64Array.from(this.b);
  }

  _save() { return { a: Float64Array.from(this.a), b: Float64Array.from(this.b) }; }

  // The state at time T >= 0 (see the timeline note above).
  seek(T) {
    T = Math.max(0, T);
    if (this.lambda === 0) {                 // linear: one exact rotation from t = 0
      this.a.set(this.ckpt[0].a); this.b.set(this.ckpt[0].b); this._force();
      this._step(T);
      this.t = T;
      return;
    }
    const h = this.h, M = this.M;
    const n = Math.floor(T / h + 1e-9);
    // start from the latest stored state at or before step n
    const c = Math.min(Math.floor(n / M), this.ckpt.length - 1);
    if (this.gridN > n || c * M > this.gridN) {
      this.gridN = c * M;
      this.gridA.set(this.ckpt[c].a); this.gridB.set(this.ckpt[c].b);
    }
    this.a.set(this.gridA); this.b.set(this.gridB); this._force();
    let s = this.gridN;
    for (; s < n; s++) {
      if (this.escaped && (s + 1) * h >= this.escaped.t - 1e-12) break;   // nothing to compute past it
      const back = this._save();
      this._step(h);
      if (this._runaway()) {                 // keep the last state before the escape
        this.escaped = { t: (s + 1) * h };
        this.a.set(back.a); this.b.set(back.b); this._force();
        break;
      }
      if ((s + 1) % M === 0 && (s + 1) / M === this.ckpt.length) this.ckpt.push(this._save());
    }
    this.gridN = s; this.gridA.set(this.a); this.gridB.set(this.b);
    const tau = T - s * h;                   // partial step to T, for display only
    this.t = s * h;
    if (s === n && tau > 1e-12) {
      const back = this._save();
      this._step(tau);
      if (this._runaway()) { this.a.set(back.a); this.b.set(back.b); this._force(); this.t = s * h; }
      else this.t = T;
    }
  }

  // the field has left the bounded region (p = 3: over the barrier of the cubic potential)
  _runaway() {
    if (!Number.isFinite(this.phiMax)) return true;
    return this.power === 3 && this.phiMax > 30 * Math.max(this.amp0, 1e-12);
  }

  _field() {
    const { k, n } = this;
    const U = this.sol.modes, phi = this.phi;
    phi.fill(0);
    for (let l = 0; l < k; l++) {
      const al = this.a[l];
      if (al === 0) continue;
      const off = l * n;
      for (let x = 0; x < n; x++) phi[x] += al * U[off + x];
    }
    let m = 0;
    for (let x = 0; x < n; x++) { const v = Math.abs(phi[x]); if (v > m) m = v; }
    this.phiMax = m;
  }

  _force() {
    this._field();
    const { k, n } = this;
    const U = this.sol.modes, w = this.sol.weights, phi = this.phi, g = this.g;
    if (this.power === 3) {
      const c = this.lambda / 2;
      for (let x = 0; x < n; x++) { const p = phi[x]; g[x] = c * w[x] * p * p; }
    } else {
      const c = this.lambda / 6;
      for (let x = 0; x < n; x++) { const p = phi[x]; g[x] = c * w[x] * p * p * p; }
    }
    for (let l = 0; l < k; l++) {
      const off = l * n;
      let s = 0;
      for (let x = 0; x < n; x++) s += U[off + x] * g[x];
      this.f[l] = s;
    }
  }

  _step(dt) {
    const { k, a, b, f, nu } = this;
    for (let l = 0; l < k; l++) b[l] -= 0.5 * dt * f[l];
    for (let l = 0; l < k; l++) {
      const c = Math.cos(nu[l] * dt), s = Math.sin(nu[l] * dt);
      const al = a[l], bl = b[l];
      a[l] = al * c + bl * s / nu[l];
      b[l] = -al * nu[l] * s + bl * c;
    }
    this._force();
    for (let l = 0; l < k; l++) b[l] -= 0.5 * dt * f[l];
    this.t += dt;
  }

  // energy = sum_l (b_l^2 + omega_l a_l^2)/2 + (lambda/p!) sum_x w_x phi^p
  energy() {
    const { k, a, b } = this;
    const modes = new Float64Array(k);
    let quad = 0;
    for (let l = 0; l < k; l++) {
      modes[l] = 0.5 * (b[l] * b[l] + this.sol.evals[l] * a[l] * a[l]);
      quad += modes[l];
    }
    const w = this.sol.weights, phi = this.phi;
    let q = 0;
    if (this.power === 3) for (let x = 0; x < this.n; x++) { const p = phi[x]; q += w[x] * p * p * p; }
    else for (let x = 0; x < this.n; x++) { const p = phi[x] * phi[x]; q += w[x] * p * p; }
    const inter = this.lambda / (this.power === 3 ? 6 : 24) * q;
    return { modes, quadratic: quad, interaction: inter, total: quad + inter };
  }

  // Self-coupling Lambda_j..j / lambda = int u_j^p (nodal quadrature).
  selfCoupling(j) {
    const U = this.sol.modes, w = this.sol.weights, off = j * this.n;
    let s = 0;
    if (this.power === 3) for (let x = 0; x < this.n; x++) { const u = U[off + x]; s += w[x] * u * u * u; }
    else for (let x = 0; x < this.n; x++) { const u = U[off + x]; s += w[x] * u * u * u * u; }
    return s;
  }

  // A coupling that shifts the frequency of mode j by `shift` (relative) at peak
  // amplitude 1, for a single mode (the other modes left out):
  //   p = 4, x'' + nu^2 x + b x^3 = 0, b = lambda s/6:  dnu/nu = 3 b X^2/(8 nu^2);
  //   p = 3, x'' + nu^2 x + a x^2 = 0, a = lambda s/2:  dnu/nu = 5 a^2 X^2/(12 nu^4)
  //   (Landau-Lifshitz, Mechanics, section 28), with X = 1/max|u_j|, s = int u_j^p.
  // These are single-mode estimates. With all modes, p = 3 comes out larger (a 9 % shift
  // on the square for 5 % here), and the field escapes over the cubic barrier from about
  // twice this amplitude (the single-mode barrier would be at 2.9 times).
  couplingForShift(j, shift) {
    const s = Math.abs(this.selfCoupling(j)) || 1e-12, w = this.sol.evals[j], X = 1 / this.sol.umax[j];
    return this.power === 3 ? Math.sqrt(shift * 48 / 5) * w / (s * X) : shift * 16 * w / (s * X * X);
  }
}
