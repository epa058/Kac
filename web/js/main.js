// Application state and UI wiring.

import { Plane2D } from './view2d.js';
import { isSimple, signedArea, perimeter, bbox, niceStep, formatTick, polygonWithHolesOk, loopsMeasure } from './geometry.js';
import { FreeformEditor, FREEFORM_PRESETS, cloneLoops, validateLoops, measureLoops, domainSpec } from './freeform.js';
import { compileFormula, sampleFormula, FormulaGraph, drawDrumPreview, FORMULA_PRESETS, fmtNum } from './formula.js';
import { buildSolution, modeValues, triRange, contour, rasterize } from './field.js';
import { createEngine } from './engine.js';
import { PhiPDynamics } from './dynamics.js';
import { DrumSound, describePitch } from './audio.js';
import { C, NAMES, rgba } from './theme.js';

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
  // the drum is set in one of three modes, each keeping its own drum and undo history:
  // 'polygon' (state.pts), 'freeform' (state.ff, see freeform.js) and 'formula' (state.fx)
  mode: 'polygon',
  hist: { polygon: { undo: [], redo: [] }, freeform: { undo: [], redo: [] }, formula: { undo: [], redo: [] } },
  views: {},                       // the 2D view of each mode
  ff: { loops: FREEFORM_PRESETS.disk() }, ffVersion: 0,
  fx: { text: '1' }, fxCompiled: null, fxSample: null, fxError: null, fxHover: null,
  pts: [], polyHoles: [], undo: null, redo: null, snap: false,     // polygon mode: the polygon and its holes
  locked: false, busy: false, view3d: false,
  sol: null, modeData: null,
  playing: false, t: 0, speed: 1, tMax: 10, tDrag: false,
  levels: 6, showFill: true, height: 1, wire: false,
  polyVersion: 0,
  // phi^p interaction (p = 3 or 4; the same p and lambda give the vertex for the
  // reconstruction). phi4 is the on/off switch of the dynamics, whatever p is.
  phi4: false, power: 4, lambdaExp: 0, lambdaRef: 1, ampExp: 0, dyn: null, fieldVersion: 0,
  // reconstruction from (omega, Lambda)
  solveParams: null, recon: null, reconShow: true, reconPoints: true, reconDisks: false,
  insetShow: true, reconAnim: null,
  // best-fit polygon to the same data (assumes a polygon)
  fit: null, fitShow: true,
};
// set before a change that replaces the drum, so that the 3D camera is refitted to it
let refit3d = false;
const lambdaValue = () => state.lambdaRef * Math.pow(10, state.lambdaExp);
const ampValue = () => Math.pow(10, state.ampExp);
const nice1 = (x) => { const p = Math.pow(10, Math.floor(Math.log10(x))); return Math.round(x / p) * p; };
const pct = (x) => `${(100 * x).toFixed(Math.abs(x) < 0.01 ? 2 : 1)} %`;

let toastTimer = null;
const app = {
  state,
  // the current mode's drum, for undo/redo
  snapshot() {
    if (state.mode === 'freeform') return cloneLoops(state.ff.loops);
    if (state.mode === 'formula') return state.fx.text;
    return polyLoops().map((L) => L.map((p) => [...p]));
  },
  restore(snap) {
    if (state.mode === 'freeform') app.setFreeform(snap);
    else if (state.mode === 'formula') app.setFormula(snap);
    else app.setPolygonLoops(snap);
  },
  pushUndo() {
    state.undo.push(app.snapshot());
    if (state.undo.length > 300) state.undo.shift();
    state.redo.length = 0;
    refreshButtons();
  },
  dropUndo() { state.undo.pop(); refreshButtons(); },
  setPolygon(pts) {                 // the outer polygon; the holes stay
    state.pts = pts;
    state.polyVersion++;
    onPolygonChanged();
  },
  setPolygonLoops(loops) {          // [polygon, hole, hole, ...]
    state.pts = loops[0];
    state.polyHoles = loops.slice(1);
    state.polyVersion++;
    onPolygonChanged();
  },
  polyLoops: () => polyLoops(),
  setFreeform(loops) {
    state.ff = { loops };
    state.ffVersion++;
    state.polyVersion++;
    onPolygonChanged();
  },
  // opts.fromInput: typed in the formula box (which then keeps its text and cursor)
  setFormula(text, opts = {}) {
    state.fx = { text };
    compileFx();
    if (!opts.fromInput && $('fxInput').value !== text) $('fxInput').value = text;
    autoGrow($('fxInput'));
    state.polyVersion++;
    onPolygonChanged();
    if (!opts.fromDrag) fxGraph.fitRange();
    fxGraph.dirty = true;
  },
  // the drum as closed polylines, for drawing (formula mode)
  displayLoops() {
    if (state.mode === 'formula') return state.locked && state.sol && state.sol.loops ? state.sol.loops
      : state.fxSample && state.fxSample.pts ? [state.fxSample.pts] : [];
    return [];
  },
  onGraphHover(x) { state.fxHover = x; drawFxPreview(); },
  onBrushWidth(w) { updateBrushLabel(w); },
  // delete vertex i of loop `loop` (0: the polygon; k: hole k), or the whole hole if it
  // would have fewer than 3 vertices (or whole = true)
  deleteVertex(i, loop = 0, whole = false) {
    const loops = polyLoops().map((L) => L.map((p) => [...p]));
    if (loop > 0 && (whole || loops[loop].length <= 3)) loops.splice(loop, 1);
    else loops[loop] = loops[loop].filter((_, k) => k !== i);
    if (loops[0].length < 3 && loops.length > 1) { app.toast('A polygon with holes needs at least 3 vertices: delete the holes first.'); return; }
    if (loops[0].length >= 3 && !polygonWithHolesOk(loops)) {
      app.toast('Deleting that vertex would make the boundary cross itself (or a hole leave the polygon).');
      return;
    }
    app.pushUndo();
    app.setPolygonLoops(loops);
  },
  hideToast() { $('toast').classList.add('hidden'); clearTimeout(toastTimer); },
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
const ffEditor = new FreeformEditor(plane, app);
const fxGraph = new FormulaGraph($('graph'), app);

// ------------------------------------------------------------------ formula
function compileFx() {
  const text = state.fx.text;
  state.fxError = null;
  try {
    state.fxCompiled = compileFormula(text);
    state.fxSample = sampleFormula(state.fxCompiled);
    if (state.fxSample.error) state.fxError = state.fxSample.error;
  } catch (err) {
    state.fxCompiled = null;
    state.fxSample = null;
    state.fxError = err.pos !== undefined ? `${err.message} (at character ${err.pos + 1})` : err.message;
  }
  $('fxError').textContent = state.fxError || '';
  $('fxError').classList.toggle('hidden', !state.fxError);
  $('fxInput').classList.toggle('invalid', !!state.fxError);
  // f was repaired (shifted up, or closed by a straight edge): say how
  const warn = !state.fxError && state.fxSample ? state.fxSample.warnings : [];
  $('fxWarn').innerHTML = warn.map((w) => `⚠ ${w}`).join('<br>');
  $('fxWarn').classList.toggle('hidden', !warn.length);
  drawFxPreview();
}
function drawFxPreview() {
  if (state.mode !== 'formula') return;
  drawDrumPreview($('fxPreview'), state.fxSample, state.fxHover, state.fxCompiled && state.fxCompiled.f);
}
function updateBrushLabel(w) {
  $('fxBrush').innerHTML = `<b>Drag the curve</b> to add a handle: a bump of width w = ${fmtNum(w)} (scroll to change w; hold Shift for a spike). ` +
    '<b>Drag a handle</b> to move it; right-click to remove it.';
}
function autoGrow(el) {
  el.style.height = 'auto';
  el.style.height = `${Math.min(160, el.scrollHeight + 2)}px`;
}
let fxTyping = null;
$('fxInput').addEventListener('input', (e) => {
  if (!fxTyping) app.pushUndo();          // one undo step per burst of typing
  clearTimeout(fxTyping);
  fxTyping = setTimeout(() => { fxTyping = null; }, 900);
  app.setFormula(e.target.value, { fromInput: true });
});
$('fxInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); if (!$('btnContinue').disabled) $('btnContinue').click(); }
});
$('fxPreset').onchange = (e) => {
  const t = FORMULA_PRESETS[e.target.value];
  e.target.value = '';
  if (t === undefined || state.locked) return;
  app.pushUndo();
  refit3d = true;
  app.setFormula(t);
};

// ------------------------------------------------------------------ freeform
$('ffPreset').onchange = (e) => {
  const v = e.target.value;
  e.target.value = '';
  if (!v || state.locked) return;
  let loops;
  if (v === 'polygon') {
    if (state.pts.length < 3 || !isSimple(state.pts)) { app.toast('Draw a polygon in the Polygon mode first.'); return; }
    loops = polyLoops().map((L) => ({ pts: L.map((p) => [...p]), corner: L.map(() => true) }));
  } else loops = FREEFORM_PRESETS[v]();
  app.pushUndo();
  refit3d = true;
  app.setFreeform(loops);
  plane.fitTo(ffEditor.fine()[0].pts, 0.45);
};

// ------------------------------------------------------------------ modes
const MODE_EDIT = { polygon: 'Edit polygon', freeform: 'Edit drum', formula: 'Edit formula' };
function setMode(m) {
  if (m === state.mode || state.locked || state.busy) return;
  state.views[state.mode] = { ...plane.view };
  state.mode = m;
  state.undo = state.hist[m].undo;
  state.redo = state.hist[m].redo;
  plane.editor = m === 'freeform' ? ffEditor : null;
  plane.hover = null;
  plane.drag = null;
  if (state.views[m]) Object.assign(plane.view, state.views[m]);
  else if (m === 'freeform') plane.fitTo(ffEditor.fine()[0].pts, 0.45);
  plane.fieldCache = null;
  for (const b of document.querySelectorAll('#modeSeg .seg-btn')) b.classList.toggle('active', b.dataset.mode === m);
  for (const el of document.querySelectorAll('[data-for-mode]')) el.classList.toggle('hidden', !el.dataset.forMode.split(' ').includes(m));
  $('btnEdit').textContent = MODE_EDIT[m];
  $('btnClear').textContent = m === 'polygon' ? 'Clear' : 'Reset';
  $('btnClear').title = m === 'polygon' ? 'Remove all vertices' : m === 'freeform' ? 'Back to the unit disk' : 'Back to f(x) = 1, the unit disk';
  state.polyVersion++;
  updateStage();
  refit3d = true;
  onPolygonChanged();
  if (m === 'formula') { autoGrow($('fxInput')); drawFxPreview(); }
}
for (const b of document.querySelectorAll('#modeSeg .seg-btn')) b.onclick = () => setMode(b.dataset.mode);

// Which canvas fills the stage: the 3D scene, the formula graph (formula mode while
// editing, in 2D) or the plane.
function updateStage() {
  const graph = state.mode === 'formula' && !state.locked && !state.view3d;
  $('graph').classList.toggle('hidden', !graph);
  $('fxPreviewCard').classList.toggle('hidden', !graph);
  $('plane').classList.toggle('hidden', state.view3d || graph);
  if (graph) { layoutGraph(); fxGraph.dirty = true; drawFxPreview(); }
  else if (!state.view3d) plane.resize();
}
function layoutGraph() {
  fxGraph.resize();
  const pr = $('panel').getBoundingClientRect(), cr = $('fxPreviewCard').getBoundingClientRect();
  fxGraph.avoid = { left: pr.right, right: cr.width ? window.innerWidth - cr.left : 0 };
}

// the drum as the solver takes it
function domainRequest() {
  if (state.mode === 'polygon') {
    if (!state.polyHoles.length) return { vertices: state.pts.map((p) => [...p]) };     // exactly as before
    const loops = polyLoops();
    return { domain: { loops: loops.map((L) => L.map((p) => [...p])), corners: loops.map((L) => L.map(() => 1)) } };
  }
  if (state.mode === 'freeform') return { domain: domainSpec(state.ff.loops) };
  const s = state.fxSample;
  return { domain: { loops: [s.pts], corners: [s.corner.map((c) => (c ? 1 : 0))] } };
}
// the drum as the 3D view shows it while it is edited
function displayDomain() {
  if (state.mode === 'polygon') return { loops: state.pts.length >= 3 ? polyLoops() : [], open: state.pts.length === 2 ? state.pts : null, dots: polyLoops().flat() };
  if (state.mode === 'freeform') return { loops: ffEditor.fine().map((F) => F.pts), dots: state.ff.loops.flatMap((L) => L.pts) };
  return { loops: state.fxSample && state.fxSample.pts ? [state.fxSample.pts] : [], dots: [] };
}
let ffValid = { version: -1, error: null };
function domainError() {
  if (state.mode === 'polygon') return state.pts.length >= 3 && polygonWithHolesOk(polyLoops()) ? null : 'not a polygon';
  if (state.mode === 'freeform') {
    if (ffValid.version !== state.ffVersion) ffValid = { version: state.ffVersion, error: validateLoops(state.ff.loops) };
    return ffValid.error;
  }
  return state.fxError || (state.fxSample && state.fxSample.pts ? null : 'no drum');
}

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
function polyLoops() { return [state.pts, ...state.polyHoles]; }

function onPolygonChanged() {
  const pts = state.pts, n = pts.length;
  let info;
  if (state.mode === 'freeform') {
    const loops = state.ff.loops;
    const np = loops.reduce((a, L) => a + L.pts.length, 0), nc = loops.reduce((a, L) => a + L.corner.filter(Boolean).length, 0);
    const err = domainError();
    const m = err ? null : measureLoops(loops);
    info = `points: ${np}${nc ? ` (${nc} corner${nc > 1 ? 's' : ''})` : ''} · holes: ${loops.length - 1}` +
      (m ? ` · area: ${fmt(m.area, 4)} · perimeter: ${fmt(m.perim, 4)}` : '');
  } else if (state.mode === 'formula') {
    const s = state.fxSample;
    info = s && s.pts ? `area: ${fmt(s.area, 4)} · perimeter: ${fmt(s.perim, 4)}` +
      (s.corner.some(Boolean) ? ` · corners: ${s.corner.filter(Boolean).length}` : '') : '';
  } else if (n === 0) info = 'No vertices yet. Click on the plane to add some.';
  else if (n < 3) info = `vertices: ${n} · add ${3 - n} more`;
  else if (state.polyHoles.length) {
    const ms = loopsMeasure(polyLoops());
    info = `vertices: ${polyLoops().reduce((a, L) => a + L.length, 0)} · holes: ${state.polyHoles.length} · ` +
      `area: ${fmt(ms.area, 4)} · perimeter: ${fmt(ms.perim, 4)}`;
  } else info = `vertices: ${n} · area: ${fmt(Math.abs(signedArea(pts)), 4)} · perimeter: ${fmt(perimeter(pts), 4)}`;
  $('polyInfo').textContent = info;
  refreshButtons();
  plane.hover = null;          // it may point at a vertex that is gone; the next mouse move sets it again
  plane.dirty = true;
  if (state.view3d && scene3d) {
    scene3d.setDomain(displayDomain());
    // refit the camera when the drum was replaced (mode, preset, clear) or its size
    // changed a lot; ordinary edits keep the view
    const f = scene3d.fittedD;
    if (refit3d || !f || scene3d.D > 1.8 * f || scene3d.D < f / 1.8) scene3d.fitCamera();
    scene3dPolyVersion = state.polyVersion;
  }
  refit3d = false;
}

function refreshButtons() {
  const n = state.pts.length;
  const ed = !state.locked && !state.busy;
  $('btnUndo').disabled = !ed || !state.undo.length;
  $('btnRedo').disabled = !ed || !state.redo.length;
  $('btnClear').disabled = !ed || (state.mode === 'polygon' && !n);
  for (const id of ['preset', 'ffPreset', 'fxPreset']) $(id).disabled = !ed;
  $('fxInput').disabled = !ed;
  for (const b of document.querySelectorAll('#modeSeg .seg-btn')) b.disabled = !ed;
  $('modeSeg').title = ed ? '' : 'Click "Edit" first to change the drum';
  $('snap').disabled = !ed;                       // snapping only matters while editing
  $('snap').closest('label').classList.toggle('disabled', !ed);
  $('btnContinue').disabled = !ed || !!domainError();
  $('btnContinue').classList.toggle('hidden', state.locked);
  $('btnEdit').classList.toggle('hidden', !state.locked);
  $('btnEdit').disabled = state.busy;
  $('nModes').disabled = !ed;
  $('meshRes').disabled = !ed;
}

function undo() {
  if (state.locked || state.busy || !state.undo.length) return;
  state.redo.push(app.snapshot());
  app.restore(state.undo.pop());
}
function redo() {
  if (state.locked || state.busy || !state.redo.length) return;
  state.undo.push(app.snapshot());
  app.restore(state.redo.pop());
}

$('btnUndo').onclick = undo;
$('btnRedo').onclick = redo;
$('btnClear').onclick = () => {
  app.pushUndo();
  refit3d = true;
  if (state.mode === 'freeform') { app.setFreeform(FREEFORM_PRESETS.disk()); plane.fitTo(ffEditor.fine()[0].pts, 0.45); }
  else if (state.mode === 'formula') app.setFormula('1');
  else app.setPolygonLoops([[]]);
};
$('snap').onchange = (e) => { state.snap = e.target.checked; plane.dirty = true; };
$('preset').onchange = (e) => {
  const p = PRESETS[e.target.value];
  e.target.value = '';
  if (!p || state.locked) return;
  app.pushUndo();
  refit3d = true;
  app.setPolygonLoops([p.map((q) => [...q])]);
  plane.fitTo(state.pts);
};

// -------------------------------------------------------------------- solve
// The engine (local Python server, or Python running in the browser) is chosen
// at start-up; the in-browser runtime starts downloading straight away.
let engine = null;
// The status line is shown only while the solver loads or if it failed; once it is
// ready it disappears (the versions go to the console).
function onEngineStatus(text, st) {
  const el = $('engineInfo');
  el.textContent = `Solver: ${text}`;
  el.classList.toggle('error-text', st === 'error');
  el.classList.toggle('hidden', st === 'ready');
  if (st === 'ready' && engine) console.info(`${engine.label}: ${text}`);
  if (state.busy && st !== 'ready') $('busyText').textContent = text;
}
const enginePromise = createEngine(onEngineStatus).then((e) => {
  engine = e;
  onEngineStatus(e.kind === 'server' ? 'ready' : e.statusText, e.kind === 'server' ? 'ready' : 'loading');
  updateNWarning();
  return e;
});
// Number of modes N for the reconstruction: any whole number in [N_MIN, N_MAX] (the
// server clamps to the same range).
const N_MIN = 10, N_MAX = 200;
function readN() {
  const v = $('nLambda').value.trim();
  const N = Number(v);
  return v !== '' && Number.isInteger(N) && N >= N_MIN && N <= N_MAX ? N : null;
}
// Warning under the reconstruction's N field: large N is slow only when Python runs in
// the browser (with the local server, N = 100 takes a few seconds). Lambda_ijkl alone
// holds (N(N+1)/2)^2 numbers, so above N = 120 the browser may also run out of memory.
function updateNWarning() {
  const N = parseInt($('nLambda').value, 10);
  const browser = !!engine && engine.kind === 'pyodide';
  const cubic = state.power === 3;
  const show = browser && N >= (cubic ? 120 : 80);
  $('nLambdaWarn').classList.toggle('hidden', !show);
  if (show && cubic) {
    // phi^3: Lambda_ijk is only N^2(N+1)/2 numbers; the search for the points dominates
    $('nLambdaWarn').textContent = '⚠ N ≥ 120 is slow in the browser: reconstructing from Λ_ijk can take a minute or more.';
  } else if (show) {
    const P = N * (N + 1) / 2, mb = P * P * 8 / 1e6;
    const size = mb >= 1000 ? `${(mb / 1000).toFixed(1)} GB` : `${Math.round(mb)} MB`;
    $('nLambdaWarn').textContent = '⚠ N ≥ 80 is slow in the browser: forming Λ_ijkl and reconstructing can take 1–2 minutes.' +
      (N > 120 ? ` Above N = 120 it can take much longer, and the browser may run out of memory (Λ_ijkl alone takes ${size}); ` +
        'large N runs better on the local server (python serve.py).' : '');
  }
  $('fitWarn').classList.toggle('hidden', !browser);      // the polygon fit solves the drum many times
}
$('nLambda').addEventListener('input', updateNWarning);
$('nLambda').addEventListener('change', updateNWarning);

$('btnContinue').onclick = async () => {
  if (domainError()) return;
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
    const req = domainRequest();
    const res = await eng.solve({ ...req, n_modes: nModes, target_nodes: target });
    res.engineLabel = eng.label;
    state.solveParams = { req, target };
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
  state.recon = null; state.reconAnim = null; clearFit(); applyRecon();
  setPlaying(false);
  showPitch(sound.setDrum(null));
  plane.setField(null);
  if (scene3d) scene3d.setSolution(null);
  $('modes').classList.add('hidden');
  $('player').classList.add('hidden');
  updateStage();
  refreshButtons();
  plane.dirty = true;
};

function showSolution(sol) {
  state.sol = sol;
  state.locked = true;
  if (state.mode === 'formula') {          // the plane takes over from the graph
    updateStage();
    if (!state.views.formulaFitted) { plane.fitTo(sol.polygon, 0.5); state.views.formulaFitted = true; }
  }
  state.t = 0;
  setTMax(10 * 2 * Math.PI / Math.sqrt(sol.evals[0]));   // ten periods of mode 1
  const i = sol.info;
  $('solveInfo').innerHTML =
    `${sol.k} modes · ${sol.n.toLocaleString()} nodes · ${sol.m.toLocaleString()} triangles<br>` +
    `solved in ${i.timeTotal.toFixed(2)} s`;
  $('solveInfo').title = `eigensolver: ${i.eigensolver} · meshing ${i.timeMesh.toFixed(2)} s of ${i.timeTotal.toFixed(2)} s`;
  buildModeList(sol);
  $('modes').classList.remove('hidden');
  $('player').classList.remove('hidden');
  if (scene3d) scene3d.setSolution(sol);
  makeDynamics();
  showPitch(sound.setDrum(sol.evals));
  state.recon = null; state.reconAnim = null; clearFit(); applyRecon();
  showReconIntro();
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
  ctx.strokeStyle = 'rgba(245,247,250,0.45)'; ctx.lineWidth = 0.7; ctx.stroke();
  ctx.beginPath();
  for (const L of sol.loops) {
    L.forEach((p, i) => { const q = toCss(p[0], p[1]); if (i) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); });
    ctx.closePath();
  }
  ctx.strokeStyle = C.white; ctx.lineWidth = 1.2; ctx.stroke();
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
  const j = md.j, s = sub(j + 1);
  $('modeLabel').innerHTML = state.phi4
    ? `<b>Mode ${j + 1}</b> &nbsp;·&nbsp; φ(x, 0) = A u${s}(x)/max|u${s}|, φₜ(x, 0) = 0` +
      ` &nbsp;·&nbsp; φₜₜ − Δφ + ${state.power === 3 ? '(λ/2) φ²' : '(λ/6) φ³'} = 0 on ${state.sol.k} modes`
    : `<b>Mode ${j + 1}</b> &nbsp;·&nbsp; u(x, t) = u${s}(x) cos(√ω${s} t)`;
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

// ------------------------------------------------------------ phi^p interaction
const SUP = { 3: '³', 4: '⁴' };
// The dynamics for the current p. The default coupling gives mode 1 a 5 % frequency
// shift at amplitude 1 (dynamics.js, couplingForShift).
function makeDynamics() {
  if (!state.sol) return;
  state.dyn = new PhiPDynamics(state.sol, state.power);
  state.lambdaRef = nice1(state.dyn.couplingForShift(0, 0.05));
  updateLambdaLabel();
}
function setPower(p) {
  if (p === state.power) return;
  state.power = p;
  for (const b of document.querySelectorAll('#powerSeg .seg-btn')) b.classList.toggle('active', +b.dataset.p === p);
  $('phiName').textContent = `φ${SUP[p]} interaction`;
  $('lambdaLabelText').textContent = 'Coupling constant strength (λ)';
  $('lambdaLabel').title = `Coupling λ in the action term (λ/${p}!)∫φ${SUP[p]}; also the λ in the vertex ` +
    (p === 3 ? 'Λ_ijk = λ∫u_i u_j u_k' : 'Λ_ijkl = λ∫u_i u_j u_k u_l');
  $('nLambda').title = `Number N of modes whose eigenvalues and vertex ` +
    (p === 3 ? 'Λ_ijk (i, j, k ≤ N)' : 'Λ_ijkl (i, j, k, l ≤ N)') + ' are used';
  makeDynamics();
  if (state.modeData) selectMode(state.modeData.j);
  if (!state.recon) showReconIntro();
  updateNWarning();
}
for (const b of document.querySelectorAll('#powerSeg .seg-btn')) b.onclick = () => setPower(+b.dataset.p);

// what the reconstruction will use, before it is run
function showReconIntro() {
  $('reconInfo').innerHTML = state.power === 3
    ? 'Uses only the eigenvalues ω_n and the 3-vertex Λ_ijk = λ∫u_i u_j u_k (i, j, k ≤ N) at the current λ. ' +
      'The points of the drum are the approximate joint eigenvalues of the matrices V_k = (Λ_ijk)_ij, ' +
      'read directly from the cubic data (q = 1). The mesh and eigenfunctions are not passed to the reconstruction.'
    : 'Uses only the eigenvalues ω_n and the 4-vertex matrix elements Λ_ijkl at the current λ. ' +
      'The mesh and eigenfunctions are not passed to the reconstruction.';
}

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
  const other = E.quadratic > 0 ? 1 - E.modes[j] / E.quadratic : 0;
  // The total energy is conserved by the equations, so its change is a numerical error;
  // it is shown only if it becomes large enough to matter.
  const drift = (E.total - d.E0) / d.E0;
  const p = d.power;
  $('phi4Info').innerHTML =
    `energy in other modes: ${pct(other)} · interaction energy (λ/${p}!)∫φ${SUP[p]}dx: ${pct(E.interaction / E.total)}` +
    (d.escaped ? ` · <span class="warn">⚠ at t = ${d.escaped.t.toFixed(3)} the field escaped over the barrier of the ` +
      `cubic potential: (λ/6)φ³ is unbounded below, so at this amplitude and λ the motion is not bound. ` +
      `Lower A or λ.</span>`
      : Math.abs(drift) > 0.005 ? ` · <span class="warn">⚠ energy drift ${pct(drift)}: the time step is too coarse ` +
      `for this amplitude; results are approximate</span>` : '');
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
    ctx.fillStyle = l === j ? C.aqua : C.gold;
    ctx.fillRect(l * bw + 0.5, H - h, Math.max(1, bw - 1), h);
  }
}

$('phi4').onchange = (e) => {
  state.phi4 = e.target.checked && !!state.dyn;
  e.target.checked = state.phi4;   // keep the switch showing what is actually running
  $('amp').disabled = !state.phi4;
  $('ampLabel').classList.toggle('disabled', !state.phi4);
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
// The overlay on the original (option 1). While the rigid-motion animation runs
// it is drawn at the intermediate pose instead of the final, aligned one.
function applyRecon() {
  const r = state.recon;
  const fit = state.fit;
  let o = null;
  const a = state.reconAnim;
  // the chart moves as one body; with a fitted polygon its (more precise) alignment is used
  const map = r && a ? reconPose(fit || r, a.s, a.start) : null;
  if (r && (state.reconShow || a)) {
    o = {
      boundaries: map ? r.boundaries.map((B) => B.map(map)) : r.aligned_boundaries,
      points: map ? r.points.map(map) : r.aligned_points,
      radii: r.radii, showPoints: state.reconPoints, showDisks: state.reconDisks,
      uncertain: r.uncertain || null,
    };
  }
  if (r && fit && (state.fitShow || a)) {
    o = o || { boundaries: [], points: [], radii: [], showPoints: false, showDisks: false };
    o.fit = map ? fit.polygon.map(map) : fit.aligned_polygon;
  }
  plane.setRecon(o);
  if (scene3d) scene3d.setRecon(o);
  $('inset').classList.toggle('hidden', !(r && state.insetShow));
  if (r && state.insetShow) drawInset();
}

// ------------------------------------------------- the rigid motion, animated
// The alignment found by the server is  x -> R (x - c) + tr  with R = Rot(theta) F,
// F = diag(1, +-1). The animation starts from the reconstruction as the data give it,
// placed beside the original, then mirrors it (if F = diag(1, -1)), rotates it by theta
// and translates it onto the original.
function alignment(r) {
  const R = r.rotation;
  const f = r.reflected ? -1 : 1;
  // the first column of R = Rot(theta) F is (cos theta, sin theta)
  const theta = Math.atan2(R[1][0], R[0][0]);
  return { theta, f, c: r.center, tr: r.translation };
}

const smooth = (u) => u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u);

function reconPose(r, s, start) {
  const { theta, f, c, tr } = alignment(r);
  const aFlip = f < 0 ? 0.3 : 0;
  const fy = f < 0 ? (s < aFlip ? Math.cos(Math.PI * s / aFlip) : -1) : 1;
  const u = aFlip > 0 ? smooth((s - aFlip) / (1 - aFlip)) : smooth(s);
  const th = u * theta, ct = Math.cos(th), st = Math.sin(th);
  const ox = start[0] + u * (tr[0] - start[0]), oy = start[1] + u * (tr[1] - start[1]);
  return (p) => {
    const x = p[0] - c[0], y = fy * (p[1] - c[1]);
    return [ct * x - st * y + ox, st * x + ct * y + oy];
  };
}

function startAlignAnimation() {
  const r = state.recon;
  if (!r || !state.sol) return;
  // start beside the original: to its right, at the height of its centre
  const bb = bbox(state.sol.polygon);
  const D = Math.max(bb.xmax - bb.xmin, bb.ymax - bb.ymin);
  const start = [bb.xmax + 0.15 * D + 0.5 * D, 0.5 * (bb.ymin + bb.ymax)];
  if (!state.view3d) {
    const corners = [[bb.xmin, bb.ymin], [bb.xmax, bb.ymax], [start[0] + 0.6 * D, start[1] - 0.6 * D], [start[0] + 0.6 * D, start[1] + 0.6 * D]];
    const [x0, y0] = plane.toWorld(300, 60), [x1, y1] = plane.toWorld(plane.W - 280, plane.H - 220);
    const visible = corners.every(([x, y]) => x >= x0 && x <= x1 && y >= y1 && y <= y0);
    if (!visible) plane.fitTo(corners, 0.5);
  }
  const { theta, f } = alignment(state.fit || r);
  const dur = (f < 0 ? 3.2 : 2.4) * 1000;
  state.reconAnim = { t0: performance.now(), dur, s: 0, start, theta, f };
  $('btnAlign').disabled = true;
  applyRecon();
}

function stepAlignAnimation(now) {
  const a = state.reconAnim;
  if (!a) return;
  const hold = 450;                         // show the starting pose briefly
  a.s = Math.min(1, Math.max(0, (now - a.t0 - hold) / a.dur));
  const deg = Math.round(a.theta * 180 / Math.PI);
  const phase = a.s <= 0 ? 'the reconstructed shape, placed beside the original'
    : a.f < 0 && a.s < 0.3 ? 'reflection'
    : a.s < 1 ? `rotation by ${deg}° and translation`
    : a.f < 0 ? `rigid motion: a reflection, a rotation by ${deg}°, and a translation`
    : `rigid motion: a rotation by ${deg}° and a translation`;
  $('insetCaption').textContent = phase;
  if (a.s >= 1) {
    state.reconAnim = null;
    $('btnAlign').disabled = false;
  }
  applyRecon();
}

// --------------------------------------------- the inset (option 2)
function drawInset() {
  const r = state.recon;
  const cv = $('insetCanvas');
  const Wc = 276, Hc = 200, dpr = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(Wc * dpr)) { cv.width = Math.round(Wc * dpr); cv.height = Math.round(Hc * dpr); }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, Wc, Hc);
  // fit the reconstruction (disks included) into the canvas
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  const grow = (x, y) => { xmin = Math.min(xmin, x); xmax = Math.max(xmax, x); ymin = Math.min(ymin, y); ymax = Math.max(ymax, y); };
  r.boundaries.forEach((B) => B.forEach((p) => grow(p[0], p[1])));
  if (state.fit && state.fitShow) state.fit.polygon.forEach((p) => grow(p[0], p[1]));
  r.points.forEach((p, i) => { grow(p[0] - r.radii[i], p[1] - r.radii[i]); grow(p[0] + r.radii[i], p[1] + r.radii[i]); });
  const pad = 16;
  const sc = Math.min((Wc - 2 * pad) / (xmax - xmin), (Hc - 2 * pad - 14) / (ymax - ymin));
  const cx = (xmin + xmax) / 2, cy = (ymin + ymax) / 2;
  const S = (p) => [Wc / 2 + (p[0] - cx) * sc, (Hc - 14) / 2 - (p[1] - cy) * sc];
  // the chart's own axes through its origin (the centroid of the points)
  const o = S([0, 0]);
  ctx.strokeStyle = C.gridMajor; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, o[1] + 0.5); ctx.lineTo(Wc, o[1] + 0.5); ctx.moveTo(o[0] + 0.5, 0); ctx.lineTo(o[0] + 0.5, Hc); ctx.stroke();
  ctx.fillStyle = C.muted; ctx.font = 'italic 11px -apple-system, "Segoe UI", system-ui, sans-serif';
  ctx.textAlign = 'right'; ctx.textBaseline = 'bottom'; ctx.fillText('s₁', Wc - 4, o[1] - 2);
  ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillText('s₂', o[0] + 4, 3);
  if (state.reconDisks) {
    ctx.beginPath();
    r.points.forEach((p, i) => { const q = S(p); ctx.moveTo(q[0] + r.radii[i] * sc, q[1]); ctx.arc(q[0], q[1], r.radii[i] * sc, 0, 2 * Math.PI); });
    ctx.strokeStyle = rgba(C.gold, 0.28); ctx.stroke();
  }
  for (const B of r.boundaries) {
    ctx.beginPath();
    B.forEach((p, i) => { const q = S(p); if (i) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); });
    ctx.closePath();
    ctx.fillStyle = rgba(C.gold, 0.10); ctx.fill();
    ctx.strokeStyle = C.gold; ctx.lineWidth = 1.8; ctx.stroke();
  }
  if (state.reconPoints) {
    ctx.fillStyle = C.gold;
    for (const p of r.points) { const q = S(p); ctx.beginPath(); ctx.arc(q[0], q[1], 2, 0, 2 * Math.PI); ctx.fill(); }
  }
  if (state.fit && state.fitShow) {
    const F = state.fit.polygon;
    ctx.beginPath();
    F.forEach((p, i) => { const q = S(p); if (i) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); });
    ctx.closePath();
    ctx.strokeStyle = C.violet; ctx.lineWidth = 1.8; ctx.stroke();
    ctx.fillStyle = C.bg;
    for (const p of F) { const q = S(p); ctx.beginPath(); ctx.arc(q[0], q[1], 2.6, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); }
  }
  // scale bar: the chart is metric, so lengths are those of the original
  const { step } = niceStep(70 / sc);
  const len = step * sc;
  ctx.strokeStyle = C.text; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(Wc - 10 - len, Hc - 10); ctx.lineTo(Wc - 10, Hc - 10);
  ctx.moveTo(Wc - 10 - len, Hc - 14); ctx.lineTo(Wc - 10 - len, Hc - 6); ctx.moveTo(Wc - 10, Hc - 14); ctx.lineTo(Wc - 10, Hc - 6); ctx.stroke();
  ctx.fillStyle = C.text; ctx.font = '11px -apple-system, "Segoe UI", system-ui, sans-serif';
  ctx.textAlign = 'center'; ctx.textBaseline = 'bottom'; ctx.fillText(formatTick(step, step), Wc - 10 - len / 2, Hc - 13);
}

function showReconInfo(r) {
  const diam = r.diameter;
  const row = resultRow;
  const notes = [];
  if (r.n_components > 1) notes.push(`${r.n_components} pieces not connected at this resolution`);
  if (r.ambiguous) {
    notes.push(`<span class="warn">⚠ The local distances do not determine this shape well: ${r.n_uncertain} of ` +
      `${r.n_points} points move by more than half a wavelength when the distances are perturbed by their ` +
      `typical error (${NAMES.warn} rings). Thin parts can come out bent or folded; more modes may help.</span>`);
  } else if (r.n_uncertain) {
    notes.push(`${r.n_uncertain} point${r.n_uncertain > 1 ? 's' : ''} poorly determined ` +
      `(${NAMES.warn} ring${r.n_uncertain > 1 ? 's' : ''})`);
  }
  $('reconInfo').innerHTML =
    `<div class="section-title results-title">Results</div>` +
    `<div class="legend"><span class="swatch"></span>reconstructed boundary, superposed on the original ` +
    `by the best rigid motion for comparison</div>` +
    `<div class="results">` +
    row('reconstructed λ', `<b>${fmt(r.coupling_estimate, 5)}</b>`, false, r.power === 3
      ? 'λ̂ = sup over the reconstructed points ξ of (4πt k_t(ξ, ξ))^½, with k_t(ξ, η) = Σ_k e^(−tω_k) ξ_k η_k; ' +
        'its sign is fixed by the convention λ > 0 (φ³ data determine λ only up to sign)' : '') +
    row('original λ', fmt(r.coupling, 5)) +
    row('data', r.power === 3 ? `ω_n, Λ_ijk: ${r.n_entries.toLocaleString()} numbers`
      : `ω_n, Λ_ijkl: ${r.n_entries.toLocaleString()} numbers`, true) +
    row('modes', `N = ${r.n_lambda}`) +
    row('points', `${r.n_points}`) +
    row('resolution', `2π/√ω_N = ${fmt(r.resolution, 3)}`) +
    row('Hausdorff error', `${ofDiam(r.hausdorff / diam)}<br>` +
      `= ${fmt(r.hausdorff / r.resolution, 2)} × resolution`, true) +
    row('mean error', ofDiam(r.mean_distance / diam)) +
    row('data calculation time', `${r.time_data.toFixed(1)} s`, true, r.compute ? `Λ computed with ${r.compute.lambda}` : '') +
    row('reconstruction time', `${r.time_reconstruct.toFixed(1)} s`, false, r.compute
      ? `point search with ${r.compute.states}; embedding with ${r.compute.embedding}` : '') +
    `</div>` +
    notes.map((n) => `<div class="results-note">${n}</div>`).join('');
  $('reconToggles').classList.remove('hidden');
  $('fitBox').classList.remove('hidden');
  updateFitVertices();
}

// ------------------------------------------------------- best-fit polygon
function clearFit() {
  state.fit = null;
  $('fitInfo').innerHTML = '';
  $('fitToggles').classList.add('hidden');
  $('fitBox').classList.add('hidden');
}

// A fraction of the diameter as a percentage: 13%, 3.5%, 0.009%, or 5.0·10⁻⁴% for tiny values.
function pctOfDiam(x) {
  const v = 100 * x;
  return `${v >= 0.001 ? fmt(v, 2) : fmtE(v)}%`;
}
const DIAM_TIP = 'drum diameter: the largest distance between two points of the original drum';
const ofDiam = (x) => `${pctOfDiam(x)} of <span class="tip" title="${DIAM_TIP}">drum diameter</span>`;
// one line of a results list, "label: value" (continuation lines are indented);
// sep starts a new group with a little space above it
function resultRow(label, value, sep = false, tip = '') {
  const l = tip ? `<span class="tip" title="${tip}">${label}</span>` : label;
  return `<div class="r${sep ? ' sep' : ''}"><span class="k">${l}:</span> ${value}</div>`;
}
function fmtE(x) {
  if (x === null || x === undefined || !isFinite(x)) return '–';
  const e = x.toExponential(1).replace('e-', '·10⁻').replace('e+', '·10');
  return e.replace(/10⁻(\d+)/, (m, d) => '10⁻' + d.split('').map((c) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[+c]).join(''));
}

function showFitInfo(f) {
  const tried = Object.entries(f.trials).map(([v, t]) => `${v}${t.consistent ? ' ✓' : ' ✗'}`).join(', ');
  // the numbers behind the verdict, on hover
  const details = `${f.vertices_fixed ? 'number of vertices assumed' : `vertex counts tried: ${tried}`}\n` +
    `mismatch: eigenvalues ${fmtE(f.rms_mismatch)}, ${f.power === 3 ? 'Λ_nnm' : 'Λ_nnmm'} ${fmtE(f.vertex_mismatch)}\n` +
    `model accuracy: eigenvalues ${fmtE(f.accuracy_eigenvalues)}, ${f.power === 3 ? 'Λ_nnm' : 'Λ_nnmm'} ${fmtE(f.accuracy_vertex)}\n` +
    `data used: ${f.n_eigenvalues} eigenvalues, ${f.n_vertex_entries} entries ${f.power === 3 ? 'Λ_nnm' : 'Λ_nnmm'}`;
  const verdict = f.consistent
    ? '<span class="verdict-ok">✓ consistent with a polygon</span>'
    : `<span class="verdict-bad">✗ ${f.vertices_fixed ? `no ${f.n_vertices}-gon fits the data`
        : `no polygon fitting the data was found (tried ${Object.keys(f.trials).join(', ')} vertices)`}</span>` +
      (state.recon && state.recon.ambiguous
        ? `<br>the reconstruction it starts from is not determined by the data here (see the warning above), so the fit has no reliable start`
        : `<br>either the drum is not ${f.vertices_fixed ? `a ${f.n_vertices}-gon` : 'a polygon'}, or the reconstruction at this N is too coarse to start the fit (try more modes)`);
  const vertexError = f.n_vertices_original === null || f.n_vertices_original === undefined
    ? '– (the original is not a polygon)'
    : f.n_vertices === f.n_vertices_original
      ? ofDiam(f.vertex_error / f.diameter)
      : `– (the original has ${f.n_vertices_original} vertices)`;
  $('fitInfo').innerHTML =
    `<div class="section-title results-title">Results</div>` +
    `<div class="legend"><span class="swatch fit"></span>best-fit polygon, superposed on the original ` +
    `by its best rigid motion</div>` +
    `<div class="results">` +
    resultRow('vertices', `${f.n_vertices}, ${f.vertices_fixed ? 'assumed' : 'chosen from the data'}`) +
    `<div class="r"><span title="${details}">${verdict}</span></div>` +
    resultRow('fitted λ', `<b>${f.coupling_fit.toFixed(4)}</b>`, true) +
    resultRow('Hausdorff error', ofDiam(f.hausdorff / f.diameter), true) +
    resultRow('vertex error', vertexError, false,
      'largest distance from a fitted vertex to the nearest vertex of the original') +
    resultRow('computed in', `${f.time.toFixed(1)} s`, true) +
    `</div>`;
  $('fitToggles').classList.remove('hidden');
}

$('btnFitPoly').onclick = async () => {
  const r = state.recon;
  if (!r || state.busy) return;
  let nv = 'auto';
  if ($('fitMode').value === 'fixed') {
    const vmax = maxFitVertices();
    nv = parseInt($('fitV').value, 10);
    if (!Number.isInteger(nv) || nv < 3 || nv > vmax) {
      app.toast(`Enter a number of vertices from 3 to ${vmax}.`, true);
      $('fitV').focus();
      return;
    }
  }
  state.busy = true; refreshButtons();
  $('btnFitPoly').disabled = true;
  $('busy').classList.remove('hidden');
  $('busyText').textContent = 'Fitting a polygon to the data…';
  try {
    const eng = await enginePromise;
    await new Promise((res) => setTimeout(res, 30));
    const res = await eng.fitPolygon({ recon_id: r.recon_id, n_vertices: nv });
    if (state.recon !== r) return;            // the drum changed meanwhile
    state.fit = res;
    if ($('fitMode').value === 'auto') $('fitV').value = res.n_vertices;   // the next assumption starts from it
    state.fitShow = res.consistent;            // a polygon that does not fit is not drawn unless asked for
    $('showFit').checked = res.consistent;
    state.reconAnim = null;
    applyRecon();
    showFitInfo(res);
    $('fitInfo').scrollIntoView({ block: 'nearest', behavior: 'smooth' });
  } catch (err) {
    app.toast(`Polygon fit failed: ${err.message}`, true);
  } finally {
    state.busy = false;
    $('btnFitPoly').disabled = false;
    $('busy').classList.add('hidden');
    $('busyText').textContent = 'Meshing and solving…';
    $('busyNote').textContent = '';
    refreshButtons();
  }
};
$('showFit').onchange = (e) => { state.fitShow = e.target.checked; applyRecon(); };
// Assumed number of vertices: any V from 3 up to what the data can determine. The fit
// matches the lowest min(N, 60) eigenvalues, and a V-gon has 2V - 3 shape parameters
// (the eigenvalues do not see position or orientation), so V <= (min(N, 60) + 3) / 2,
// and at most 30 (the limit of the solver).
function maxFitVertices() {
  const N = state.recon ? state.recon.n_lambda : 60;
  return Math.min(30, Math.floor((Math.min(N, 60) + 3) / 2));
}
function updateFitVertices() {
  const fixed = $('fitMode').value === 'fixed';
  const vmax = maxFitVertices();
  $('fitV').max = vmax;
  $('fitV').classList.toggle('hidden', !fixed);
  $('fitVHint').classList.toggle('hidden', !fixed);
  const N = state.recon ? state.recon.n_lambda : null;
  $('fitVHint').textContent = `any number from 3 to ${vmax}` + (N ? ` for N = ${N}` : '') +
    (vmax < 30 ? '; more modes allow more vertices' : '');
}
$('fitMode').addEventListener('change', updateFitVertices);

$('btnRecon').onclick = async () => {
  if (!state.sol || state.busy || !state.solveParams) return;
  const N = readN();
  if (N === null) {
    app.toast(`Enter a number of modes from ${N_MIN} to ${N_MAX}.`, true);
    $('nLambda').focus();
    return;
  }
  state.busy = true; refreshButtons();
  $('btnRecon').disabled = true;
  $('busy').classList.remove('hidden');
  $('busyText').textContent = state.power === 3
    ? `Computing Λ_ijk for N = ${N} modes and reconstructing shape…`
    : `Computing Λ_ijkl for N = ${N} modes and reconstructing shape…`;
  try {
    const eng = await enginePromise;
    await new Promise((r) => setTimeout(r, 30));
    const res = await eng.reconstruct({
      solution_id: state.sol.solutionId, ...state.solveParams.req,
      target_nodes: state.solveParams.target, n_lambda: N, coupling: lambdaValue(),
      power: state.power,
    });
    clearFit();
    state.recon = res;
    state.reconAnim = null;
    $('btnAlign').disabled = false;
    $('insetCaption').textContent = res.n_components > 1
      ? `${res.n_components} pieces, not connected at this resolution` : '';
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
$('showInset').onchange = (e) => { state.insetShow = e.target.checked; applyRecon(); };
$('insetClose').onclick = () => { state.insetShow = false; $('showInset').checked = false; applyRecon(); };
$('btnAlign').onclick = startAlignAnimation;

// ------------------------------------------------------------------ sound
// The drum through the speakers while the animation plays (audio.js).
const sound = new DrumSound();
function showPitch(p) {
  $('soundInfo').textContent = p ? describePitch(p) : '';
}
if (!DrumSound.supported) {
  $('sound').disabled = true;
  $('soundInfo').textContent = 'this browser has no Web Audio';
}
$('sound').onchange = async (e) => {
  try { await sound.setEnabled(e.target.checked); }
  catch (err) { e.target.checked = false; app.toast(`Sound unavailable: ${err.message}`, true); }
};
$('volume').oninput = (e) => sound.setVolume(parseFloat(e.target.value));

// ------------------------------------------------------- time and display
// One simulated time unit per real second would make high modes a blur on
// small domains, so the clock runs at a rate that gives mode 1 a 2 s period at
// speed 1x. Relative frequencies between modes are exact.
function baseRate() {
  const w1 = state.sol ? state.sol.evals[0] : 1;
  return (2 * Math.PI / Math.sqrt(w1)) / 2;
}

function setPlaying(on) {
  const was = state.playing;
  state.playing = on && !!state.modeData;
  $('btnPlay').textContent = state.playing ? '❚❚' : '▶';
  if (was && !state.playing) { updateTime(); updatePhi4Info(); }   // show the state where it stopped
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

function updateTime() {
  $('timeVal').textContent = `t = ${state.t.toFixed(3)}`;
  if (state.t > state.tMax) setTMax(state.tMax);       // grows the range (doubling)
  if (!state.tDrag) $('tSlider').value = state.t;
}
// Range of the time slider: at least tMax and beyond the current time, doubling as needed.
function setTMax(T) {
  state.tMax = T;
  while (state.t >= state.tMax) state.tMax *= 2;
  $('tSlider').max = state.tMax;
}
// The state at the chosen time; with the phi^4 interaction it is integrated from
// t = 0 on a fixed grid of steps (dynamics.js), so it does not depend on how t was reached.
function goToTime(T) {
  state.t = Math.max(0, T);
  if (state.phi4 && state.dyn) { state.dyn.seek(state.t); clampToEscape(); updatePhi4Info(); }
  updateTime();
  refreshDisplays();
}
// phi^3: the run ends where the field escaped; time cannot go past it
function clampToEscape() {
  const d = state.dyn;
  if (d && d.escaped && state.t > d.t) {
    state.t = d.t;
    if (state.playing) setPlaying(false);
  }
}
$('tSlider').addEventListener('pointerdown', () => { state.tDrag = true; setPlaying(false); });
$('tSlider').addEventListener('input', (e) => { setPlaying(false); goToTime(parseFloat(e.target.value)); });
$('tSlider').addEventListener('change', (e) => {
  state.tDrag = false;
  // released at the right end: extend the range so that later times can be reached
  if (parseFloat(e.target.value) >= 0.999 * state.tMax) setTMax(2 * state.tMax);
  updateTime();
});
window.addEventListener('pointerup', () => { if (state.tDrag) { state.tDrag = false; updateTime(); } });

// --------------------------------------------------------------- 2D / 3D
async function setView3d(on) {
  if (on) {
    let s;
    try { s = await getScene3D(); }
    catch (err) { app.toast(`3D view unavailable (WebGL failed to start): ${err.message}`, true); return; }
    if (scene3dPolyVersion !== state.polyVersion) {
      s.setDomain(displayDomain());
      s.fitCamera();
      scene3dPolyVersion = state.polyVersion;
    }
  }
  state.view3d = on;
  $('three').classList.toggle('hidden', !on);
  updateStage();
  $('btn2d').classList.toggle('active', !on);
  $('btn3d').classList.toggle('active', on);
  for (const el of document.querySelectorAll('.only2d')) el.classList.toggle('hidden', on);
  for (const el of document.querySelectorAll('.only3d')) el.classList.toggle('hidden', !on);
  refreshDisplays();
}
$('btn2d').onclick = () => setView3d(false);
$('btn3d').onclick = () => setView3d(true);

// ------------------------------------------------------- help window
// "How to use" opens in a window of its own, which stays open while the drum is
// edited and can be moved by its title bar.
const helpWin = $('helpWin');
function setHelp(open) {
  helpWin.classList.toggle('hidden', !open);
  $('btnHelp').setAttribute('aria-expanded', String(open));
  $('btnHelp').classList.toggle('active', open);
  if (open) clampHelp();
}
function clampHelp() {
  const r = helpWin.getBoundingClientRect();
  const x = Math.min(Math.max(8, r.left), Math.max(8, window.innerWidth - r.width - 8));
  const y = Math.min(Math.max(8, r.top), Math.max(8, window.innerHeight - 48));
  helpWin.style.left = `${x}px`; helpWin.style.top = `${y}px`;
}
$('btnHelp').onclick = () => setHelp(helpWin.classList.contains('hidden'));
$('helpClose').onclick = () => setHelp(false);
{
  let grab = null;
  const head = $('helpHead');
  head.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 || e.target.closest('button')) return;
    const r = helpWin.getBoundingClientRect();
    grab = { dx: e.clientX - r.left, dy: e.clientY - r.top };
    head.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  head.addEventListener('pointermove', (e) => {
    if (!grab) return;
    helpWin.style.left = `${e.clientX - grab.dx}px`;
    helpWin.style.top = `${e.clientY - grab.dy}px`;
    clampHelp();
  });
  const drop = () => { grab = null; };
  head.addEventListener('pointerup', drop);
  head.addEventListener('pointercancel', drop);
}
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !helpWin.classList.contains('hidden')) setHelp(false);
});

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
    e.preventDefault(); app.deleteVertex(plane.hover.index, plane.hover.loop || 0); plane.hover = null;
  } else if ((e.key === 'Delete' || e.key === 'Backspace') && !state.locked && plane.editor && plane.hover && plane.hover.type === 'handle') {
    e.preventDefault(); plane.editor.deleteHandle(plane.hover); plane.hover = null;
  }
});

window.addEventListener('resize', () => {
  if (!helpWin.classList.contains('hidden')) clampHelp();
  plane.resize();
  if (!$('graph').classList.contains('hidden')) layoutGraph();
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
    state.t += dts;
    if (state.phi4 && state.dyn) {
      state.dyn.seek(state.t);
      if (state.dyn.escaped && state.t > state.dyn.t) { clampToEscape(); updatePhi4Info(); }
      else if (++infoTick % 6 === 0) updatePhi4Info();
    }
    updateTime();
    refreshDisplays();
  }
  sound.update({ playing: state.playing, j: state.modeData ? state.modeData.j : null,
                 dyn: state.phi4 ? state.dyn : null });
  if (state.reconAnim) stepAlignAnimation(now);
  // an error while drawing must not stop the loop (the page would freeze); it is logged once
  try {
    if (state.view3d) { if (scene3d) scene3d.render(); }
    else if (!$('graph').classList.contains('hidden')) { if (fxGraph.dirty) fxGraph.draw(); }
    else if (plane.dirty) plane.draw();
  } catch (err) {
    if (!frame.failed) { console.error('drawing failed:', err); frame.failed = true; }
    plane.hover = null;
  }
  requestAnimationFrame(frame);
}

state.undo = state.hist.polygon.undo;
state.redo = state.hist.polygon.redo;
compileFx();
updateBrushLabel(fxGraph.width);
onPolygonChanged();
updateTime();
requestAnimationFrame(frame);

// for debugging and automated tests
window.kac = { app, state, plane, ffEditor, fxGraph, sound, setMode, selectMode, setView3d, get scene3d() { return scene3d; }, get engine() { return engine; } };
