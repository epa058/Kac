// Nonlinear (phi^4) membrane, Galerkin-truncated to the computed modes.
//
//   phi_tt - Delta phi + (lambda/6) phi^3 = 0,   phi = 0 on the boundary,
//
// from the action  int (1/2 phi_t^2 - 1/2 |grad phi|^2 - lambda/4! phi^4).
// With phi = sum_n a_n(t) u_n(x) this is
//
//   a_l'' + omega_l a_l + (1/6) sum_ijk Lambda_ijkl a_i a_j a_k = 0,
//   Lambda_ijkl = lambda int u_i u_j u_k u_l dx.
//
// The cubic term is evaluated on the mesh, (1/6) sum_ijk Lambda_ijkl a_i a_j a_k =
// (lambda/6) sum_x w_x u_l(x) phi(x)^3, with the same nodal quadrature weights w_x
// that solver.vertex_tensor uses for Lambda, so the two are identical.
//
// Time stepping: Strang splitting, exact harmonic rotation of every mode for
// dt and a nonlinear kick of dt/2 on each side (symplectic; exact when lambda = 0).
//
// Timeline: the state at any time t is computed on a fixed grid of steps h from
// t = 0, with checkpoints every M steps, and one partial step from the last grid
// point to t. So the state at t is the same whether it is reached by playing or by
// dragging the time slider, forwards or backwards.

export class Phi4Dynamics {
  constructor(sol) {
    this.sol = sol;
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
    this._force();
    this.E0 = this.energy().total;
    // Fixed step: resolves the fastest mode and the local nonlinear frequency
    // sqrt(lambda/2)|phi|, with |phi| allowed to grow to 1.5 times its initial peak.
    const stiff = this.sol.evals[this.k - 1] + 0.5 * Math.abs(lambda) * (1.5 * amp) ** 2;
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
    for (let s = this.gridN; s < n; s++) {
      this._step(h);
      if ((s + 1) % M === 0 && (s + 1) / M === this.ckpt.length) this.ckpt.push(this._save());
    }
    this.gridN = n; this.gridA.set(this.a); this.gridB.set(this.b);
    const tau = T - n * h;                   // partial step to T, for display only
    if (tau > 1e-12) this._step(tau);
    this.t = T;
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
    const c = this.lambda / 6;
    for (let x = 0; x < n; x++) { const p = phi[x]; g[x] = c * w[x] * p * p * p; }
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

  // Advance by T. The step resolves the fastest mode and the local nonlinear
  // frequency sqrt(lambda/2) |phi|: dt <= 0.5 / sqrt(omega_max + lambda/2 max phi^2).
  advance(T) {
    if (T <= 0) return;
    if (this.lambda === 0) {               // linear: one exact rotation
      this._step(T);
      return;
    }
    let left = T;
    let guard = 0;
    while (left > 1e-15 && guard++ < 20000) {
      const stiff = this.sol.evals[this.k - 1] + 0.5 * this.lambda * this.phiMax * this.phiMax;
      const dt = Math.min(left, 0.5 / Math.sqrt(stiff));
      this._step(dt);
      left -= dt;
    }
  }

  // energy = sum_l (b_l^2 + omega_l a_l^2)/2 + (lambda/24) sum_x w_x phi^4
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
    for (let x = 0; x < this.n; x++) { const p = phi[x] * phi[x]; q += w[x] * p * p; }
    const inter = this.lambda / 24 * q;
    return { modes, quadratic: quad, interaction: inter, total: quad + inter };
  }

  // Self-coupling Lambda_jjjj / lambda = int u_j^4 (nodal quadrature).
  selfCoupling(j) {
    const U = this.sol.modes, w = this.sol.weights, off = j * this.n;
    let s = 0;
    for (let x = 0; x < this.n; x++) { const u = U[off + x]; s += w[x] * u * u * u * u; }
    return s;
  }
}

// Relative frequency shift of a single mode u_j with peak amplitude amp under the
// cubic term (Duffing: x'' + nu^2 x + beta x^3 = 0 has nu_eff ~ nu + 3 beta X^2 / (8 nu)),
// with beta = Lambda_jjjj / 6 and X = amp / max|u_j|.
export function duffingShift(lambda, selfCoupling, omega, amp, umax) {
  const X = amp / umax;
  return lambda * selfCoupling * X * X / (16 * omega);
}
