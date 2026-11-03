// The sound of the drum, played while the animation runs (Web Audio).
//
// Every mode l is a sine tone at
//
//   f_l = c * K * sqrt(omega_l),
//
// the frequency of a real membrane up to the factor K, which plays the role of
// (wave speed) / 2 pi and is the same for every drum: a drum twice as large sounds
// exactly an octave lower, and at equal area the shape sets the pitch (the disk is the
// lowest, Faber-Krahn). K puts mode 1 of the unit disk at 150 Hz.
//
// c = 1 unless the drum would leave the audible range. Then the whole spectrum is
// shifted by the smallest factor that brings it back: up until f_1 = F_MIN, or down
// until the 40th mode is at F_MAX. All frequency ratios are kept, and the shift is
// reported (pitchOf). The first 40 modes span less than a factor of about 6 for any
// drum (Weyl's law with Faber-Krahn), so both conditions can always be met.
//
// While the animation plays, the loudness of each mode follows its share of the
// energy, E_l = (a_l'^2 + omega_l a_l^2) / 2, and with the phi^3 / phi^4 interaction
// its pitch follows the frequency shift that the interaction causes. The shift is
// measured from the phase of a_l + i a_l'/sqrt(omega_l) between frames, against the
// advance of the linear mode, and averaged over about one period. So the sound warbles as energy moves between modes and
// their frequencies shift; the playback speed sets how fast it warbles, not its pitch.

export const K = 150 / 2.404825557695773;    // Hz per unit of sqrt(omega): j_{0,1} = 2.4048...
export const F_MIN = 80;                       // lowest allowed f_1 (Hz)
export const F_MAX = 4000;                     // highest allowed frequency of mode 40 (Hz)
export const N_RANGE = 40;                     // modes kept inside [F_MIN, F_MAX]
const F_TOP = 16000;                           // modes above this are left out
const NAMES = ['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'];

// The nearest note (equal temperament, A4 = 440 Hz), e.g. "G3".
export function noteName(f) {
  const n = Math.round(12 * Math.log2(f / 440) + 69);
  return `${NAMES[((n % 12) + 12) % 12]}${Math.floor(n / 12) - 1}`;
}

// The frequencies for the eigenvalues evals, and how far they were shifted.
export function pitchOf(evals) {
  const nu = Array.from(evals, (w) => Math.sqrt(Math.max(w, 0)));
  const top = Math.min(N_RANGE, nu.length) - 1;
  const f1 = K * nu[0], ftop = K * nu[top];
  let c = 1;
  if (f1 < F_MIN) c = F_MIN / f1;
  else if (ftop > F_MAX) c = F_MAX / ftop;
  return {
    f1Physical: f1, f1: c * f1, topMode: top + 1, ftopPhysical: ftop, ftop: c * ftop,
    factor: c, semitones: 12 * Math.log2(c), freqs: nu.map((v) => c * K * v),
  };
}

// One line for the panel: the pitch, and the shift if there is one.
export function describePitch(p) {
  const hz = (f) => (f >= 1000 ? `${(f / 1000).toFixed(f >= 10000 ? 0 : 1)} kHz` : `${Math.round(f)} Hz`);
  if (p.factor > 1 + 1e-9) {
    return `f₁ = ${hz(p.f1Physical)}: raised ${p.semitones.toFixed(1)} semitones to ${hz(p.f1)} (${noteName(p.f1)}) ` +
      'to stay audible';
  }
  if (p.factor < 1 - 1e-9) {
    return `mode ${p.topMode} at ${hz(p.ftopPhysical)}: lowered ${(-p.semitones).toFixed(1)} semitones ` +
      `(f₁ = ${hz(p.f1)}, ${noteName(p.f1)}) to stay audible`;
  }
  return `f₁ = ${hz(p.f1)} (${noteName(p.f1)}), mode ${p.topMode} at ${hz(p.ftop)}: true pitch`;
}

export class DrumSound {
  constructor() {
    this.ctx = null;
    this.enabled = false;
    this.volume = 0.6;
    this.pitch = null;
    this.voices = [];          // { osc, gain, f } per mode
    this.shift = null;         // relative frequency shift per mode
    this.prev = null;          // phases at the previous frame
    this.sounding = false;
  }

  static get supported() { return !!(window.AudioContext || window.webkitAudioContext); }

  // Called from a click (browsers only allow sound after a user gesture).
  async setEnabled(on) {
    if (on && !this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AC();
      this.master = this.ctx.createGain();
      this.master.gain.value = 0;
      // a limiter, in case many modes peak together
      const lim = this.ctx.createDynamicsCompressor();
      lim.threshold.value = -6; lim.knee.value = 6; lim.ratio.value = 12;
      lim.attack.value = 0.003; lim.release.value = 0.25;
      this.master.connect(lim).connect(this.ctx.destination);
      if (this.pitch) this._build();
    }
    this.enabled = on;
    if (this.ctx) {
      if (on && this.ctx.state === 'suspended') await this.ctx.resume();
      this._master();
    }
  }

  setVolume(v) { this.volume = v; this._master(); }

  // The drum's eigenvalues (null: no drum). Returns the pitch (pitchOf) or null.
  setDrum(evals) {
    this.pitch = evals && evals.length ? pitchOf(evals) : null;
    this.prev = null;
    if (this.ctx) this._build();
    return this.pitch;
  }

  _build() {
    for (const v of this.voices) { try { v.osc.stop(); } catch (e) { /* not started */ } v.osc.disconnect(); v.gain.disconnect(); }
    this.voices = [];
    if (!this.pitch) return;
    const t = this.ctx.currentTime;
    for (const f of this.pitch.freqs) {
      if (f > F_TOP) break;
      const osc = this.ctx.createOscillator();
      osc.type = 'sine';
      osc.frequency.value = f;
      const gain = this.ctx.createGain();
      gain.gain.value = 0;
      osc.connect(gain).connect(this.master);
      osc.start(t);
      this.voices.push({ osc, gain, f });
    }
    this.shift = new Float64Array(this.voices.length);
  }

  _master() {
    if (!this.ctx) return;
    const on = this.enabled && this.sounding;
    this.master.gain.setTargetAtTime(on ? 0.3 * this.volume : 0, this.ctx.currentTime, on ? 0.02 : 0.05);
  }

  // Once per animation frame. s: { playing, j (the selected mode), dyn (PhiPDynamics or
  // null when the interaction is off) }.
  update(s) {
    const sounding = !!(s.playing && this.pitch && this.voices.length && s.j != null);
    if (sounding !== this.sounding) { this.sounding = sounding; this._master(); }
    if (!this.ctx || !this.enabled || !sounding) { this.prev = null; return; }
    const now = this.ctx.currentTime, V = this.voices, n = V.length;
    const d = s.dyn;
    if (!d) {                                   // linear: the selected mode alone
      for (let l = 0; l < n; l++) {
        V[l].gain.gain.setTargetAtTime(l === s.j ? 1 : 0, now, 0.03);
        V[l].osc.frequency.setTargetAtTime(V[l].f, now, 0.03);
      }
      this.prev = null;
      return;
    }
    const k = Math.min(n, d.k), a = d.a, b = d.b, nu = d.nu;
    let tot = 0;
    const E = new Float64Array(k);
    for (let l = 0; l < k; l++) { E[l] = 0.5 * (b[l] * b[l] + nu[l] * nu[l] * a[l] * a[l]); tot += E[l]; }
    if (!(tot > 0)) tot = 1;
    // phases, and the frequency shift since the last frame
    const th = new Float64Array(k);
    for (let l = 0; l < k; l++) th[l] = Math.atan2(-b[l] / nu[l], a[l]);
    const p = this.prev;
    const dt = p && p.dyn === d ? d.t - p.t : 0;
    for (let l = 0; l < k; l++) {
      const g = Math.sqrt(E[l] / tot);
      let sh = this.shift[l];
      if (dt > 0 && nu[l] * dt < 2 * Math.PI && g > 0.03) {
        let dev = th[l] - p.th[l] - nu[l] * dt;            // against the linear advance
        dev -= 2 * Math.PI * Math.round(dev / (2 * Math.PI));
        const r = Math.max(-0.5, Math.min(2, dev / (nu[l] * dt)));
        // averaged over about one period of the mode: within a period the phase of an
        // anharmonic oscillation does not advance evenly, and only its mean is a pitch
        sh += (1 - Math.exp(-nu[l] * dt / (2 * Math.PI))) * (r - sh);
      } else if (dt > 0) {
        sh *= Math.exp(-nu[l] * dt / (2 * Math.PI));     // too quiet to measure: relax
      }
      this.shift[l] = sh;
      V[l].gain.gain.setTargetAtTime(g, now, 0.03);
      V[l].osc.frequency.setTargetAtTime(V[l].f * (1 + sh), now, 0.03);
    }
    for (let l = k; l < n; l++) V[l].gain.gain.setTargetAtTime(0, now, 0.03);
    this.prev = { dyn: d, t: d.t, th };
  }
}
