// Application state and UI wiring.

import { Plane2D } from './view2d.js';
import { isSimple, signedArea, perimeter, bbox } from './geometry.js';
import { buildSolution, modeValues, triRange, contour, rasterize } from './field.js';
import { createEngine } from './engine.js';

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
};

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
    const res = await eng.solve({ vertices: state.pts, n_modes: nModes, target_nodes: parseInt($('meshRes').value, 10) });
    res.engineLabel = eng.label;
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
  state.sol = null; state.modeData = null;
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
  ctx.strokeStyle = '#111'; ctx.lineWidth = 0.8; ctx.stroke();
  ctx.beginPath();
  sol.polygon.forEach((p, i) => { const q = toCss(p[0], p[1]); if (i) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); });
  ctx.closePath();
  ctx.strokeStyle = '#333'; ctx.lineWidth = 1; ctx.stroke();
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
  const w = sol.evals[j], s = sub(j + 1);
  $('modeLabel').innerHTML =
    `<b>Mode ${j + 1}</b> &nbsp;ω${s} = ${fmt(w)} &nbsp;·&nbsp; u(x, t) = u${s}(x) cos(√ω${s} t)` +
    ` &nbsp;·&nbsp; period 2π/√ω${s} = ${fmt(2 * Math.PI / Math.sqrt(w), 4)}`;
  pushField();
  if (scene3d) { scene3d.showMode(u, umax, nodal); scene3d.setAmplitude(amplitude()); }
}

function amplitude() {
  const md = state.modeData;
  if (!md) return 1;
  return Math.cos(Math.sqrt(state.sol.evals[md.j]) * state.t);
}

function pushField() {
  const md = state.modeData;
  if (!md) { plane.setField(null); return; }
  plane.setField({ sol: state.sol, j: md.j, u: md.u, umax: md.umax, range: md.range, nodal: md.nodal,
                   amp: amplitude(), levels: state.levels, showFill: state.showFill });
}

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
$('btnReset').onclick = () => { state.t = 0; updateTime(); pushField(); };
$('speed').oninput = (e) => {
  state.speed = Math.exp(parseFloat(e.target.value));
  $('speedVal').textContent = `${state.speed < 1 ? state.speed.toFixed(2) : state.speed.toFixed(1)}×`;
};
$('levels').oninput = (e) => { state.levels = +e.target.value; $('levelsVal').textContent = state.levels; pushField(); };
$('fill').onchange = (e) => { state.showFill = e.target.checked; pushField(); };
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
    if (state.modeData) s.setAmplitude(amplitude());
  }
  state.view3d = on;
  $('three').classList.toggle('hidden', !on);
  $('plane').classList.toggle('hidden', on);
  $('btn2d').classList.toggle('active', !on);
  $('btn3d').classList.toggle('active', on);
  for (const el of document.querySelectorAll('.only2d')) el.classList.toggle('hidden', on);
  for (const el of document.querySelectorAll('.only3d')) el.classList.toggle('hidden', !on);
  if (!on) { plane.resize(); pushField(); }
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
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (state.playing && state.modeData) {
    state.t += dt * baseRate() * state.speed;
    updateTime();
    if (state.view3d) { if (scene3d) scene3d.setAmplitude(amplitude()); }
    else pushField();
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
