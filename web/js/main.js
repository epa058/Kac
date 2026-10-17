// Application state and UI wiring.

import { Plane2D } from './view2d.js';
import { isSimple, signedArea, perimeter, bbox } from './geometry.js';
import { buildSolution, modeValues, triRange, contour, rasterize } from './field.js';
import { createEngine } from './engine.js';
import { Phi4Dynamics, duffingShift } from './dynamics.js';

const $ = (id) => document.getElementById(id);
const SUB = '₀₁₂₃₄₅₆₇₈₉';
const sub = (n) => String(n).split('').map((c) => SUB[+c]).join('');
const fmt = (v, p = 5) => (Math.abs(v) >= 1e6 || (Math.abs(v) < 1e-3 && v !== 0)) ? v.toExponential(p - 1) : Number(v.toPrecision(p)).toString();

const PRESETS = {
  square: [[0, 0], [1, 0], [1, 1], [0, 1]],
  rect: [[0, 0], [2, 0], [2, 1], [0, 1]],
  L: [[-1, -1], [1, -1], [1, 0], [0, 0], [0, 1], [-1, 1]],
  tri: [[0, 0], [1, 0], [0.5, Math.sqrt(3) / 2]],
  hex: Array.from({ length: 6 }, (_, k) => [Math.cos(k * Math.PI / 3), Math.sin(k * Math.PI / 3)]),
  star: Array.from({ length: 10 }, (_, k) => {
    const r = k % 2 === 0 ? 1 : 0.42, th = Math.PI / 2 + k * Math.PI / 5;
    return [r * Math.cos(th), r * Math.sin(th)];
  }),
};

const state = {
  pts: [], undo: [], redo: [], snap: false,
  locked: false, busy: false, view3d: false,
  sol: null, modeData: null,
  playing: false, t: 0, speed: 1,
  levels: 6, showFill: true, height: 1, wire: false,
  polyVersion: 0,
  // phi^4 interaction
  phi4: false, lambdaExp: 0, lambdaRef: 1, ampExp: 0, dyn: null, fieldVersion: 0,
  // reconstruction from (omega, Lambda)
  solveParams: null, recon: null, reconShow: true, reconPoints: true, reconDisks: false,
};
const lambdaValue = () => state.lambdaRef * Math.pow(10, state.lambdaExp);
const ampValue = () => Math.pow(10, state.ampExp);
const nice1 = (x) => { const p = Math.pow(10, Math.floor(Math.log10(x))); return Math.round(x / p) * p; };
const pct = (x) => `${(100 * x).toFixed(Math.abs(x) < 0.01 ? 2 : 1)} %`;

let toastTimer = null;
const app = {
  state,
  pushUndo() {
    state.undo.push(state.pts.map((p) => [...p]));
    if (state.undo.length > 300) state.undo.shift();
    state.redo = [];
  },
  setPolygon(pts) {
    state.pts = pts;
    state.polyVersion++;
    onPolygonChanged();
  },
  deleteVertex(i) {
    const cand = state.pts.filter((_, k) => k !== i);
    if (cand.length >= 3 && !isSimple(cand)) { app.toast('Deleting that vertex would make the boundary cross itself.'); return; }
    app.pushUndo();
    app.setPolygon(cand);
  },
  toast(msg, isError = false) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.toggle('error', isError);
    el.classList.remove('hidden');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add('hidden'), isError ? 6000 : 3200);
  },
};

const plane = new Plane2D($('plane'), app);
plane.view.scale = Math.min(plane.W, plane.H) / 12;

// The 3D view is loaded on demand so that the 2D editor works even without WebGL.
let scene3d = null;
let scene3dPolyVersion = -1;
async function getScene3D() {
  if (scene3d) return scene3d;
  const { Scene3D } = await import('./view3d.js');
  scene3d = new Scene3D($('three'));
  scene3d.resize(window.innerWidth, window.innerHeight);
  scene3d.setHeightScale(state.height);
  scene3d.setWireframe(state.wire);
  if (state.sol) {
    scene3d.setSolution(state.sol);
    if (state.modeData) scene3d.showMode(state.modeData.u, state.modeData.umax, state.modeData.nodal);
  }
  applyRecon();
  return scene3d;
}

// ------------------------------------------------------------------ polygon
function onPolygonChanged() {
  const pts = state.pts, n = pts.length;
  let info;
  if (n === 0) info = 'No vertices yet. Click on the plane to add some.';
  else if (n < 3) info = `${n} vert${n === 1 ? 'ex' : 'ices'} · add ${3 - n} more`;
  else info = `${n} vertices · area ${fmt(Math.abs(signedArea(pts)), 4)} · perimeter ${fmt(perimeter(pts), 4)}`;
  $('polyInfo').textContent = info;
  refreshButtons();
  plane.dirty = true;
  if (state.view3d && scene3d) { scene3d.setPolygon(pts); scene3dPolyVersion = state.polyVersion; }
}

function refreshButtons() {
  const n = state.pts.length;
  const ed = !state.locked && !state.busy;
  $('btnUndo').disabled = !ed || !state.undo.length;
  $('btnRedo').disabled = !ed || !state.redo.length;
  $('btnClear').disabled = !ed || !n;
  $('preset').disabled = !ed;
  $('btnContinue').disabled = !ed || n < 3 || !isSimple(state.pts);
  $('btnContinue').classList.toggle('hidden', state.locked);
  $('btnEdit').classList.toggle('hidden', !state.locked);
  $('btnEdit').disabled = state.busy;
  $('nModes').disabled = !ed;
  $('meshRes').disabled = !ed;
}

function undo() {
  if (state.locked || !state.undo.length) return;
  state.redo.push(state.pts.map((p) => [...p]));
  app.setPolygon(state.undo.pop());
}
function redo() {
  if (state.locked || !state.redo.length) return;
  state.undo.push(state.pts.map((p) => [...p]));
  app.setPolygon(state.redo.pop());
}

$('btnUndo').onclick = undo;
$('btnRedo').onclick = redo;
$('btnClear').onclick = () => { app.pushUndo(); app.setPolygon([]); };
$('snap').onchange = (e) => { state.snap = e.target.checked; plane.dirty = true; };
$('preset').onchange = (e) => {
  const p = PRESETS[e.target.value];
  e.target.value = '';
  if (!p || state.locked) return;
  app.pushUndo();
  app.setPolygon(p.map((q) => [...q]));
  plane.fitTo(state.pts);
};

// -------------------------------------------------------------------- solve
// The engine (local Python server, or Python running in the browser) is chosen
// at start-up; the in-browser runtime starts downloading straight away.
let engine = null;
function onEngineStatus(text, st) {
  const el = $('engineInfo');
  const who = engine ? engine.label : 'Solver';
  el.textContent = `${who}: ${text}`;
  el.classList.toggle('error-text', st === 'error');
  if (state.busy && st !== 'ready') $('busyText').textContent = text;
}
const enginePromise = createEngine(onEngineStatus).then((e) => {
  engine = e;
  onEngineStatus(e.kind === 'server' ? 'ready' : e.statusText, e.kind === 'server' ? 'ready' : 'loading');
  return e;
});

$('btnContinue').onclick = async () => {
  if (state.pts.length < 3 || !isSimple(state.pts)) return;
  const nModes = Math.max(1, Math.min(400, parseInt($('nModes').value, 10) || 40));
  $('nModes').value = nModes;
  state.busy = true; refreshButtons();
  plane.hover = null; plane.dirty = true;
  $('busy').classList.remove('hidden');
  try {
    const eng = await enginePromise;
    const ok = await Promise.race([eng.ready, Promise.resolve('pending')]);
    if (ok === 'pending') {
      $('busyText').textContent = eng.statusText || 'Loading Python…';
      $('busyNote').textContent = 'First visit: downloading Python, numpy and scipy (about 30 MB). Later visits use the browser cache.';
    } else {
      $('busyText').textContent = 'Meshing and solving…';
    }
    const ready = await eng.ready;
    if (!ready) throw new Error(eng.failed || 'the solver is not available');
    $('busyText').textContent = 'Meshing and solving…';
    $('busyNote').textContent = eng.kind === 'pyodide' ? 'Running solver.py in your browser.' : '';
    await new Promise((r) => setTimeout(r, 30));   // let the overlay paint
    const target = parseInt($('meshRes').value, 10);
    const res = await eng.solve({ vertices: state.pts, n_modes: nModes, target_nodes: target });
    res.engineLabel = eng.label;
    state.solveParams = { vertices: state.pts.map((p) => [...p]), target };
    showSolution(buildSolution(res));
  } catch (err) {
    app.toast(`Could not compute the modes: ${err.message}`, true);
  } finally {
    state.busy = false;
    $('busy').classList.add('hidden');
    $('busyText').textContent = 'Meshing and solving…';
    $('busyNote').textContent = '';
    refreshButtons();
  }
};

$('btnEdit').onclick = () => {
  state.locked = false;
  state.sol = null; state.modeData = null; state.dyn = null;
  state.recon = null; applyRecon();
  setPlaying(false);
  plane.setField(null);
  if (scene3d) scene3d.setSolution(null);
  $('modes').classList.add('hidden');
  $('player').classList.add('hidden');
  refreshButtons();
  plane.dirty = true;
};

function showSolution(sol) {
  state.sol = sol;
  state.locked = true;
  state.t = 0;
  const i = sol.info;
  $('solveInfo').innerHTML =
    `${sol.k} modes · ${sol.n.toLocaleString()} nodes · ${sol.m.toLocaleString()} triangles<br>` +
    `P1 finite elements, h ≈ ${fmt(i.h, 3)} · ${i.eigensolver}<br>` +
    `solved in ${i.timeTotal.toFixed(2)} s · ${i.engine}`;
  buildModeList(sol);
  $('modes').classList.remove('hidden');
  $('player').classList.remove('hidden');
  if (scene3d) scene3d.setSolution(sol);
  // phi^4: the default coupling gives mode 1 a 5 % Duffing shift at amplitude 1
  state.dyn = new Phi4Dynamics(sol);
  const s1 = state.dyn.selfCoupling(0);
  state.lambdaRef = nice1(0.05 * 16 * sol.evals[0] * sol.umax[0] * sol.umax[0] / s1);
  updateLambdaLabel();
  state.recon = null; applyRecon();
  $('reconInfo').innerHTML = 'Uses only the eigenvalues ω₁…ω_N and the vertex Λ_ijkl (i, j, k, l ≤ N) at the current λ; ' +
    'the mesh and eigenfunctions are not passed to the reconstruction.';
  $('reconToggles').classList.add('hidden');
  selectMode(0);
  refreshButtons();
}

// ------------------------------------------------------------ mode list
let thumbQueue = [];
function buildModeList(sol) {
  const list = $('modeList');
  list.innerHTML = '';
  thumbQueue = [];
  for (let j = 0; j < sol.k; j++) {
    const item = document.createElement('div');
    item.className = 'mode-item';
    item.dataset.j = j;
    const cv = document.createElement('canvas');
    const w = sol.evals[j];
    item.innerHTML = `<div class="meta"><div class="name">u${sub(j + 1)}</div>` +
      `<div>ω${sub(j + 1)} = ${fmt(w)}</div><div class="muted">√ω${sub(j + 1)} = ${fmt(Math.sqrt(w))}</div></div>`;
    item.prepend(cv);
    item.onclick = () => selectMode(j);
    list.appendChild(item);
    thumbQueue.push([cv, j]);
  }
  list.scrollTop = 0;
  requestAnimationFrame(drawThumbBatch);
}

function drawThumbBatch() {
  const sol = state.sol;
  if (!sol) return;
  const t0 = performance.now();
  while (thumbQueue.length && performance.now() - t0 < 12) {
    const [cv, j] = thumbQueue.shift();
    drawThumb(cv, sol, j);
  }
  if (thumbQueue.length) requestAnimationFrame(drawThumbBatch);
}

function drawThumb(cv, sol, j) {
  const S = 64, dpr = window.devicePixelRatio || 1, pad = 5;
  cv.width = Math.round(S * dpr); cv.height = Math.round(S * dpr);
  const bb = bbox(sol.polygon);
  const w = bb.xmax - bb.xmin, h = bb.ymax - bb.ymin;
  const sc = Math.min((S - 2 * pad) / w, (S - 2 * pad) / h);
  const cx = (bb.xmin + bb.xmax) / 2, cy = (bb.ymin + bb.ymax) / 2;
  const toCss = (x, y) => [S / 2 + (x - cx) * sc, S / 2 - (y - cy) * sc];
  const toPx = (x, y) => { const q = toCss(x, y); return [q[0] * dpr, q[1] * dpr]; };
  const u = modeValues(sol, j);
  const { img } = rasterize(sol, u, sol.umax[j], toPx, cv.width, cv.height, 'opaque');
  const ctx = cv.getContext('2d');
  ctx.putImageData(img, 0, 0);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const nodal = contour(sol, u, triRange(sol, u), 0);
  ctx.beginPath();
  for (let i = 0; i < nodal.length; i += 4) {
    const a = toCss(nodal[i], nodal[i + 1]), b = toCss(nodal[i + 2], nodal[i + 3]);
    ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]);
  }
  ctx.strokeStyle = 'rgba(0,0,0,0.38)'; ctx.lineWidth = 0.7; ctx.stroke();
  ctx.beginPath();
  sol.polygon.forEach((p, i) => { const q = toCss(p[0], p[1]); if (i) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); });
  ctx.closePath();
  ctx.strokeStyle = '#111'; ctx.lineWidth = 1.2; ctx.stroke();
}

function selectMode(j) {
  const sol = state.sol;
  if (!sol || j < 0 || j >= sol.k) return;
  const u = modeValues(sol, j);
  const umax = sol.umax[j];
  const range = triRange(sol, u);
  const nodal = contour(sol, u, range, 0);
  state.modeData = { j, u, umax, range, nodal };
  for (const el of $('modeList').children) el.classList.toggle('selected', +el.dataset.j === j);
  const sel = $('modeList').children[j];
  if (sel) sel.scrollIntoView({ block: 'nearest' });
  updateModeLabel();
  if (scene3d) { scene3d.showMode(u, umax, nodal); scene3d.setAmplitude(amplitude()); }
  if (state.phi4) restartDynamics();
  else { pushField(); refreshDisplays(); }
}

function updateModeLabel() {
  const md = state.modeData;
  if (!md) return;
  const j = md.j, w = state.sol.evals[j], s = sub(j + 1);
  $('modeLabel').innerHTML = state.phi4
    ? `<b>Mode ${j + 1}</b> &nbsp;ω${s} = ${fmt(w)} &nbsp;·&nbsp; φ(x, 0) = A u${s}(x)/max|u${s}|, φₜ(x, 0) = 0` +
      ` &nbsp;·&nbsp; φₜₜ − Δφ + (λ/6) φ³ = 0 on ${state.sol.k} modes`
    : `<b>Mode ${j + 1}</b> &nbsp;ω${s} = ${fmt(w)} &nbsp;·&nbsp; u(x, t) = u${s}(x) cos(√ω${s} t)` +
      ` &nbsp;·&nbsp; period 2π/√ω${s} = ${fmt(2 * Math.PI / Math.sqrt(w), 4)}`;
}

function amplitude() {
  const md = state.modeData;
  if (!md) return 1;
  return Math.cos(Math.sqrt(state.sol.evals[md.j]) * state.t);
}

function pushField() {
  const md = state.modeData;
  if (!md) { plane.setField(null); return; }
  if (state.phi4 && state.dyn) {
    const d = state.dyn, range = triRange(state.sol, d.phi);
    plane.setField({ sol: state.sol, j: md.j, u: d.phi, umax: ampValue(), range,
                     nodal: contour(state.sol, d.phi, range, 0), amp: 1, levels: state.levels,
                     showFill: state.showFill, dynamic: true, version: ++state.fieldVersion });
    return;
  }
  plane.setField({ sol: state.sol, j: md.j, u: md.u, umax: md.umax, range: md.range, nodal: md.nodal,
                   amp: amplitude(), levels: state.levels, showFill: state.showFill });
}

// Bring whichever view is visible up to date with the current time.
function refreshDisplays() {
  const md = state.modeData;
  if (!md) return;
  if (!state.view3d) { pushField(); return; }
  if (!scene3d) return;
  if (state.phi4 && state.dyn) {
    const d = state.dyn, range = triRange(state.sol, d.phi);
    scene3d.amp = 1;
    scene3d.showMode(d.phi, ampValue(), contour(state.sol, d.phi, range, 0));
  } else {
    scene3d.setAmplitude(amplitude());
  }
}

// ------------------------------------------------------------ phi^4 interaction
function restartDynamics() {
  const md = state.modeData;
  if (!md || !state.dyn) return;
  state.dyn.reset(md.j, ampValue(), lambdaValue());
  state.t = 0;
  updateTime();
  refreshDisplays();
  updatePhi4Info();
}

function updateLambdaLabel() {
  $('lambdaVal').textContent = fmt(lambdaValue(), 3);
}

function updatePhi4Info() {
  const d = state.dyn, md = state.modeData;
  if (!state.phi4 || !d || !md) return;
  const E = d.energy();
  const j = md.j;
  const delta = duffingShift(d.lambda, d.selfCoupling(j), state.sol.evals[j], ampValue(), state.sol.umax[j]);
  const other = E.quadratic > 0 ? 1 - E.modes[j] / E.quadratic : 0;
  $('phi4Info').innerHTML =
    `Duffing shift of mode ${j + 1} ≈ ${pct(delta)} · energy in other modes ${pct(other)} · ` +
    `interaction energy ${pct(E.interaction / E.total)} · energy drift ${pct((E.total - d.E0) / d.E0)}`;
  drawEnergyBars(E);
}

function drawEnergyBars(E) {
  const cv = $('energyBars');
  const dpr = window.devicePixelRatio || 1, W = 300, H = 44;
  if (cv.width !== W * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const k = E.modes.length, bw = W / k;
  const tot = E.quadratic || 1;
  const j = state.modeData ? state.modeData.j : -1;
  for (let l = 0; l < k; l++) {
    const h = Math.sqrt(Math.max(0, E.modes[l] / tot)) * (H - 2);
    ctx.fillStyle = l === j ? '#2563eb' : '#d97706';
    ctx.fillRect(l * bw + 0.5, H - h, Math.max(1, bw - 1), h);
  }
}

$('phi4').onchange = (e) => {
  state.phi4 = e.target.checked && !!state.dyn;
  $('amp').disabled = !state.phi4;
  $('phi4Panel').classList.toggle('hidden', !state.phi4);
  if (state.modeData) selectMode(state.modeData.j);
};
$('lambda').oninput = (e) => {
  state.lambdaExp = parseFloat(e.target.value);
  updateLambdaLabel();
  if (state.phi4) restartDynamics();
};
$('amp').oninput = (e) => {
  state.ampExp = parseFloat(e.target.value);
  $('ampVal').textContent = ampValue().toFixed(ampValue() < 0.1 ? 3 : 2);
  if (state.phi4) restartDynamics();
};

// ------------------------------------------------------- reconstruction
function applyRecon() {
  const r = state.recon;
  const o = r && state.reconShow ? {
    boundaries: r.aligned_boundaries, points: r.aligned_points, radii: r.radii,
    showPoints: state.reconPoints, showDisks: state.reconDisks,
  } : null;
  plane.setRecon(o);
  if (scene3d) scene3d.setRecon(o);
}

function showReconInfo(r) {
  const diam = r.diameter;
  $('reconInfo').innerHTML =
    `<span class="swatch"></span>reconstructed boundary, placed on the original by the best rigid motion` +
    `${r.reflected ? ' (with a reflection)' : ''} for comparison<br>` +
    `<b>λ̂ = ${fmt(r.coupling_estimate, 5)}</b> (λ = ${fmt(r.coupling, 5)})<br>` +
    `${r.n_points} points from N = ${r.n_lambda} modes, ω_N = ${fmt(r.omega_max, 4)}; ` +
    `resolution 2π/√ω_N = ${fmt(r.resolution, 3)}<br>` +
    `Hausdorff distance ${fmt(r.hausdorff, 3)} = ${fmt(r.hausdorff / diam, 2)} × diameter; ` +
    `mean ${fmt(r.mean_distance, 3)}; area ${fmt(r.area / r.area_true, 3)} × original` +
    `${r.n_components > 1 ? `<br>${r.n_components} pieces not connected at this resolution` : ''}<br>` +
    `Λ: ${Math.round(Math.sqrt(r.n_entries)).toLocaleString()}² stored entries · ` +
    `${r.time_data.toFixed(1)} s data + ${r.time_reconstruct.toFixed(1)} s reconstruction`;
  $('reconToggles').classList.remove('hidden');
}

$('btnRecon').onclick = async () => {
  if (!state.sol || state.busy || !state.solveParams) return;
  const N = parseInt($('nLambda').value, 10);
  state.busy = true; refreshButtons();
  $('btnRecon').disabled = true;
  $('busy').classList.remove('hidden');
  $('busyText').textContent = `Computing Λ_ijkl for N = ${N} modes and reconstructing…`;
  try {
    const eng = await enginePromise;
    $('busyNote').textContent = eng.kind === 'pyodide'
      ? 'Running in your browser; N ≥ 80 can take a minute or more.' : '';
    await new Promise((r) => setTimeout(r, 30));
    const res = await eng.reconstruct({
      solution_id: state.sol.solutionId, vertices: state.solveParams.vertices,
      target_nodes: state.solveParams.target, n_lambda: N, coupling: lambdaValue(),
    });
    state.recon = res;
    applyRecon();
    showReconInfo(res);
  } catch (err) {
    app.toast(`Reconstruction failed: ${err.message}`, true);
  } finally {
    state.busy = false;
    $('btnRecon').disabled = false;
    $('busy').classList.add('hidden');
    $('busyText').textContent = 'Meshing and solving…';
    $('busyNote').textContent = '';
    refreshButtons();
  }
};
$('showRecon').onchange = (e) => { state.reconShow = e.target.checked; applyRecon(); };
$('showPoints').onchange = (e) => { state.reconPoints = e.target.checked; applyRecon(); };
$('showDisks').onchange = (e) => { state.reconDisks = e.target.checked; applyRecon(); };

// ------------------------------------------------------- time and display
// One simulated time unit per real second would make high modes a blur on
// small domains, so the clock runs at a rate that gives mode 1 a 2 s period at
// speed 1x. Relative frequencies between modes are exact.
function baseRate() {
  const w1 = state.sol ? state.sol.evals[0] : 1;
  return (2 * Math.PI / Math.sqrt(w1)) / 2;
}

function setPlaying(on) {
  state.playing = on && !!state.modeData;
  $('btnPlay').textContent = state.playing ? '❚❚' : '▶';
}
$('btnPlay').onclick = () => setPlaying(!state.playing);
$('btnReset').onclick = () => {
  if (state.phi4) { restartDynamics(); return; }
  state.t = 0; updateTime(); refreshDisplays();
};
$('speed').oninput = (e) => {
  state.speed = Math.exp(parseFloat(e.target.value));
  $('speedVal').textContent = `${state.speed < 1 ? state.speed.toFixed(2) : state.speed.toFixed(1)}×`;
};
$('levels').oninput = (e) => { state.levels = +e.target.value; $('levelsVal').textContent = state.levels; refreshDisplays(); };
$('fill').onchange = (e) => { state.showFill = e.target.checked; refreshDisplays(); };
$('height').oninput = (e) => {
  state.height = +e.target.value;
  $('heightVal').textContent = state.height.toFixed(2);
  if (scene3d) scene3d.setHeightScale(state.height);
};
$('wire').onchange = (e) => { state.wire = e.target.checked; if (scene3d) scene3d.setWireframe(state.wire); };
$('btnFit').onclick = () => { if (scene3d) scene3d.fitCamera(); };

function updateTime() { $('timeVal').textContent = `t = ${state.t.toFixed(3)}`; }

// --------------------------------------------------------------- 2D / 3D
async function setView3d(on) {
  if (on) {
    let s;
    try { s = await getScene3D(); }
    catch (err) { app.toast(`3D view unavailable (WebGL failed to start): ${err.message}`, true); return; }
    if (scene3dPolyVersion !== state.polyVersion) {
      s.setPolygon(state.pts);
      s.fitCamera();
      scene3dPolyVersion = state.polyVersion;
    }
  }
  state.view3d = on;
  $('three').classList.toggle('hidden', !on);
  $('plane').classList.toggle('hidden', on);
  $('btn2d').classList.toggle('active', !on);
  $('btn3d').classList.toggle('active', on);
  for (const el of document.querySelectorAll('.only2d')) el.classList.toggle('hidden', on);
  for (const el of document.querySelectorAll('.only3d')) el.classList.toggle('hidden', !on);
  if (!on) plane.resize();
  refreshDisplays();
}
$('btn2d').onclick = () => setView3d(false);
$('btn3d').onclick = () => setView3d(true);

// --------------------------------------------------------------- keyboard
window.addEventListener('keydown', (e) => {
  const tag = (e.target.tagName || '').toLowerCase();
  if (tag === 'input' || tag === 'select' || tag === 'textarea') return;
  const mod = e.ctrlKey || e.metaKey;
  if (mod && e.key.toLowerCase() === 'z' && !e.shiftKey) { e.preventDefault(); undo(); }
  else if (mod && (e.key.toLowerCase() === 'y' || (e.key.toLowerCase() === 'z' && e.shiftKey))) { e.preventDefault(); redo(); }
  else if (state.modeData && (e.key === 'ArrowDown' || e.key === 'ArrowRight')) { e.preventDefault(); selectMode(state.modeData.j + 1); }
  else if (state.modeData && (e.key === 'ArrowUp' || e.key === 'ArrowLeft')) { e.preventDefault(); selectMode(state.modeData.j - 1); }
  else if (state.modeData && e.key === ' ') { e.preventDefault(); setPlaying(!state.playing); }
  else if ((e.key === 'Delete' || e.key === 'Backspace') && !state.locked && plane.hover && plane.hover.type === 'vertex') {
    e.preventDefault(); app.deleteVertex(plane.hover.index); plane.hover = null;
  }
});

window.addEventListener('resize', () => {
  plane.resize();
  if (scene3d) scene3d.resize(window.innerWidth, window.innerHeight);
});

// ------------------------------------------------------------- main loop
let last = performance.now();
let infoTick = 0;
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (state.playing && state.modeData) {
    const dts = dt * baseRate() * state.speed;
    if (state.phi4 && state.dyn) {
      state.dyn.advance(dts);
      state.t = state.dyn.t;
      if (++infoTick % 6 === 0) updatePhi4Info();
    } else {
      state.t += dts;
    }
    updateTime();
    refreshDisplays();
  }
  if (state.view3d) { if (scene3d) scene3d.render(); }
  else if (plane.dirty) plane.draw();
  requestAnimationFrame(frame);
}

onPolygonChanged();
updateTime();
requestAnimationFrame(frame);

// for debugging and automated tests
window.kac = { app, state, plane, selectMode, setView3d, get scene3d() { return scene3d; }, get engine() { return engine; } };
