// Formula drums: the boundary r = f(x) in polar coordinates, x the angle in [0, 2pi].
//
// The formula is parsed here (no eval): numbers, x (also θ or t), pi, e, + - * / ^,
// implicit products (2x, 3cos(x), 2pi), |...|, the usual functions, and Desmos-style
// piecewise definitions {x < pi: 1, x < 3pi/2: 0.5, 0.8}. Two extra functions make local
// changes that keep f periodic:
//   bump(x, c, w)  = exp((cos(x - c) - 1)/w^2), a smooth bump of height 1 and width ~w at c
//   spike(x, c, w) = max(0, 1 - |x - c|/w) (distance measured round the circle), a sharp one
// Dragging the graph adds such terms (FormulaGraph below).

import { C, rgba } from './theme.js';
import { niceStep, formatTick, signedArea } from './geometry.js';

const TAU = 2 * Math.PI;
const wrapPi = (a) => a - TAU * Math.round(a / TAU);

export class FormulaError extends Error {
  constructor(msg, pos) { super(msg); this.pos = pos; }
}

const FUNCS = {
  sin: [1, Math.sin], cos: [1, Math.cos], tan: [1, Math.tan],
  sec: [1, (a) => 1 / Math.cos(a)], csc: [1, (a) => 1 / Math.sin(a)], cot: [1, (a) => 1 / Math.tan(a)],
  asin: [1, Math.asin], acos: [1, Math.acos], atan: [1, Math.atan],
  arcsin: [1, Math.asin], arccos: [1, Math.acos], arctan: [1, Math.atan],
  sinh: [1, Math.sinh], cosh: [1, Math.cosh], tanh: [1, Math.tanh],
  exp: [1, Math.exp], ln: [1, Math.log], log: [1, Math.log10], sqrt: [1, Math.sqrt],
  abs: [1, Math.abs], floor: [1, Math.floor], ceil: [1, Math.ceil], round: [1, Math.round],
  sign: [1, Math.sign], sgn: [1, Math.sign],
  min: [-1, Math.min], max: [-1, Math.max],
  mod: [2, (a, b) => a - b * Math.floor(a / b)],
  atan2: [2, Math.atan2],
  bump: [3, (x, c, w) => Math.exp((Math.cos(x - c) - 1) / (w * w))],
  spike: [3, (x, c, w) => Math.max(0, 1 - Math.abs(wrapPi(x - c)) / w)],
};
const CONSTS = { pi: Math.PI, 'π': Math.PI, tau: TAU, 'τ': TAU, e: Math.E };
const VARS = new Set(['x', 'θ', 'theta', 't']);
const NAMES = [...Object.keys(FUNCS), ...Object.keys(CONSTS), ...VARS].sort((a, b) => b.length - a.length);

// ------------------------------------------------------------------ tokens
function tokenize(src) {
  const out = [];
  let i = 0;
  const push = (type, value, start, end) => out.push({ type, value, start, end });
  while (i < src.length) {
    const ch = src[i];
    if (/\s/.test(ch) || ch === '\\') { i++; continue; }
    const num = /^(\d+\.?\d*|\.\d+)(e[+-]?\d+)?/i.exec(src.slice(i));
    if (num && !(num[2] && /[a-z]/i.test(src[i + num[0].length] || ''))) {
      push('num', parseFloat(num[0]), i, i + num[0].length); i += num[0].length; continue;
    }
    const id = /^[A-Za-zͰ-Ͽ_][A-Za-z0-9Ͱ-Ͽ_]*/.exec(src.slice(i));
    if (id) {
      // split runs of letters into known names (2pix -> pi x, xcos -> x cos), as Desmos does
      let word = id[0], at = i;
      while (word.length) {
        const name = NAMES.find((n) => word.toLowerCase().startsWith(n.toLowerCase()));
        if (!name) throw new FormulaError(`unknown name "${word}"`, at);
        push('id', name, at, at + name.length);
        word = word.slice(name.length); at += name.length;
        const digits = /^\d+/.exec(word);   // x2 -> x * 2
        if (digits) { push('num', parseFloat(digits[0]), at, at + digits[0].length); word = word.slice(digits[0].length); at += digits[0].length; }
      }
      i += id[0].length; continue;
    }
    const two = src.slice(i, i + 2);
    if (two === '<=' || two === '>=' || two === '**') { push('op', two === '**' ? '^' : two === '<=' ? '≤' : '≥', i, i + 2); i += 2; continue; }
    const map = { '−': '-', '–': '-', '·': '*', '×': '*', '÷': '/', '²': '²', '³': '³' };
    const c = map[ch] || ch;
    if ('+-*/^(),{}:<>≤≥|²³[]'.includes(c)) {
      push('op', c === '[' ? '(' : c === ']' ? ')' : c, i, i + 1); i++; continue;
    }
    throw new FormulaError(`unexpected "${ch}"`, i);
  }
  push('end', null, src.length, src.length);
  return out;
}

// ------------------------------------------------------------------ parser
// AST nodes: {k: 'num', v} | {k: 'var'} | {k: 'neg', a} | {k: 'bin', op, a, b} |
// {k: 'call', f, args} | {k: 'pw', clauses: [{cond, val}], dflt} | {k: 'cmp', ops, terms}
class Parser {
  constructor(src) { this.src = src; this.t = tokenize(src); this.i = 0; this.absDepth = 0; }
  peek() { return this.t[this.i]; }
  next() { return this.t[this.i++]; }
  isOp(v) { const t = this.peek(); return t.type === 'op' && t.value === v; }
  expect(v) {
    const t = this.next();
    if (t.type !== 'op' || t.value !== v) throw new FormulaError(t.type === 'end' ? `missing "${v}"` : `expected "${v}"`, t.start);
    return t;
  }

  // the top level: a sum whose terms (with their signs) are recorded with source positions
  top() {
    const terms = [];
    let start = this.peek().start;
    let node = this.product();
    terms.push({ node, sign: 1, start, end: this.t[this.i - 1].end, first: true });
    while (this.isOp('+') || this.isOp('-')) {
      const opTok = this.next();
      const b = this.product();
      terms.push({ node: b, sign: opTok.value === '-' ? -1 : 1, start: opTok.start, end: this.t[this.i - 1].end });
      node = { k: 'bin', op: opTok.value, a: node, b };
    }
    const t = this.peek();
    if (t.type !== 'end') throw new FormulaError(t.value === ')' ? 'unmatched ")"' : `unexpected "${this.src.slice(t.start, t.end)}"`, t.start);
    return { node, terms };
  }

  sum() {
    let node = this.product();
    while (this.isOp('+') || this.isOp('-')) {
      const op = this.next().value;
      node = { k: 'bin', op, a: node, b: this.product() };
    }
    return node;
  }

  startsOperand() {
    const t = this.peek();
    if (t.type === 'num' || t.type === 'id') return true;
    return t.type === 'op' && (t.value === '(' || t.value === '{' || (t.value === '|' && this.absDepth === 0));
  }

  product() {
    let node = this.unary();
    for (;;) {
      if (this.isOp('*') || this.isOp('/')) {
        const op = this.next().value;
        node = { k: 'bin', op, a: node, b: this.unary() };
      } else if (this.startsOperand()) {
        node = { k: 'bin', op: '*', a: node, b: this.power() };      // implicit product
      } else return node;
    }
  }

  unary() {
    if (this.isOp('-')) { this.next(); return { k: 'neg', a: this.unary() }; }
    if (this.isOp('+')) { this.next(); return this.unary(); }
    return this.power();
  }

  power() {
    let base = this.postfix();
    if (this.isOp('^')) { this.next(); return { k: 'bin', op: '^', a: base, b: this.unary() }; }
    return base;
  }

  postfix() {
    let node = this.primary();
    while (this.isOp('²') || this.isOp('³')) node = { k: 'bin', op: '^', a: node, b: { k: 'num', v: this.next().value === '²' ? 2 : 3 } };
    return node;
  }

  primary() {
    const t = this.next();
    if (t.type === 'num') return { k: 'num', v: t.value };
    if (t.type === 'id') {
      if (t.value in CONSTS) return { k: 'num', v: CONSTS[t.value] };
      if (VARS.has(t.value)) return { k: 'var' };
      const [arity] = FUNCS[t.value];
      let args, spans = null;
      if (this.isOp('(')) {
        this.next();
        const arg = () => { const a = this.peek().start; const e = this.sum(); spans.push([a, this.t[this.i - 1].end]); return e; };
        spans = [];
        args = [arg()];
        while (this.isOp(',')) { this.next(); args.push(arg()); }
        this.expect(')');
      } else {
        // sin x, sin 2x: the argument is the following product of numbers and variables
        if (arity !== 1) throw new FormulaError(`${t.value} needs parentheses: ${t.value}(…)`, t.end);
        let a = this.power();
        while (this.peek().type === 'num' || (this.peek().type === 'id' && !(this.peek().value in FUNCS))) a = { k: 'bin', op: '*', a, b: this.power() };
        args = [a];
      }
      if (arity > 0 && args.length !== arity) throw new FormulaError(`${t.value} takes ${arity} argument${arity > 1 ? 's' : ''}`, t.start);
      return { k: 'call', f: t.value, args, spans };
    }
    if (t.type === 'op' && t.value === '(') { const e = this.sum(); this.expect(')'); return e; }
    if (t.type === 'op' && t.value === '|') {
      this.absDepth++;
      const e = this.sum();
      this.absDepth--;
      this.expect('|');
      return { k: 'call', f: 'abs', args: [e] };
    }
    if (t.type === 'op' && t.value === '{') return this.piecewise();
    if (t.type === 'end') throw new FormulaError('the formula ends too early', t.start);
    throw new FormulaError(`unexpected "${this.src.slice(t.start, t.end)}"`, t.start);
  }

  // {cond: value, cond: value, ..., default}
  piecewise() {
    const clauses = [];
    let dflt = null;
    const saved = this.absDepth;
    this.absDepth = 0;
    for (;;) {
      const a = this.sum();
      if (['<', '>', '≤', '≥', '='].some((o) => this.isOp(o))) {
        const ops = [], terms = [a];
        while (['<', '>', '≤', '≥', '='].some((o) => this.isOp(o))) { ops.push(this.next().value); terms.push(this.sum()); }
        const cond = { k: 'cmp', ops, terms };
        let val = { k: 'num', v: 1 };
        if (this.isOp(':')) { this.next(); val = this.sum(); }
        clauses.push({ cond, val });
      } else {
        dflt = a;
        if (!this.isOp('}')) throw new FormulaError('the default value must come last in { … }', this.peek().start);
      }
      if (this.isOp(',')) { this.next(); continue; }
      this.expect('}');
      break;
    }
    this.absDepth = saved;
    if (!clauses.length) throw new FormulaError('{ … } needs a condition, e.g. {x < pi: 1, 0.5}', this.peek().start);
    return { k: 'pw', clauses, dflt };
  }
}

// ---------------------------------------------------------------- compile
function compileNode(n) {
  switch (n.k) {
    case 'num': { const v = n.v; return () => v; }
    case 'var': return (x) => x;
    case 'neg': { const a = compileNode(n.a); return (x) => -a(x); }
    case 'bin': {
      const a = compileNode(n.a), b = compileNode(n.b);
      switch (n.op) {
        case '+': return (x) => a(x) + b(x);
        case '-': return (x) => a(x) - b(x);
        case '*': return (x) => a(x) * b(x);
        case '/': return (x) => a(x) / b(x);
        default: return (x) => Math.pow(a(x), b(x));
      }
    }
    case 'call': {
      const fn = FUNCS[n.f][1], args = n.args.map(compileNode);
      if (args.length === 1) { const a = args[0]; return (x) => fn(a(x)); }
      if (args.length === 2) { const [a, b] = args; return (x) => fn(a(x), b(x)); }
      if (args.length === 3) { const [a, b, c] = args; return (x) => fn(a(x), b(x), c(x)); }
      return (x) => fn(...args.map((g) => g(x)));
    }
    case 'cmp': {
      const terms = n.terms.map(compileNode), ops = n.ops;
      const test = { '<': (p, q) => p < q, '>': (p, q) => p > q, '≤': (p, q) => p <= q, '≥': (p, q) => p >= q, '=': (p, q) => p === q };
      return (x) => {
        let p = terms[0](x);
        for (let i = 0; i < ops.length; i++) { const q = terms[i + 1](x); if (!test[ops[i]](p, q)) return false; p = q; }
        return true;
      };
    }
    case 'pw': {
      const cl = n.clauses.map((c) => [compileNode(c.cond), compileNode(c.val)]);
      const d = n.dflt ? compileNode(n.dflt) : () => NaN;
      return (x) => { for (const [c, v] of cl) if (c(x)) return v(x); return d(x); };
    }
  }
  throw new Error('bad node');
}

const hasVar = (n) => n.k === 'var' || (n.a && hasVar(n.a)) || (n.b && hasVar(n.b)) ||
  (n.args && n.args.some(hasVar)) || (n.terms && n.terms.some(hasVar)) ||
  (n.clauses && n.clauses.some((c) => hasVar(c.cond) || hasVar(c.val))) || (n.dflt && hasVar(n.dflt));
const constValue = (n) => (hasVar(n) ? null : compileNode(n)(0));

// Angles where f may have a kink or a jump, from the formula: the centre and ends of each
// spike, the multiples of p in mod(x, p), and the thresholds x = a in piecewise conditions.
function breakpoints(n, out = []) {
  if (!n || typeof n !== 'object') return out;
  if (n.k === 'call' && n.f === 'spike' && n.args[0].k === 'var') {
    const c = constValue(n.args[1]), w = constValue(n.args[2]);
    if (c !== null && w !== null) out.push(c, c - w, c + w);
  }
  if (n.k === 'call' && n.f === 'mod' && n.args[0].k === 'var') {
    const p = constValue(n.args[1]);
    if (p !== null && Math.abs(p) > TAU / 512) for (let k = 0; k * Math.abs(p) <= TAU + 1e-12; k++) out.push(k * Math.abs(p));
  }
  if (n.k === 'cmp') {
    n.terms.forEach((t, i) => {
      if (t.k !== 'var') return;
      for (const j of [i - 1, i + 1]) { if (j >= 0 && j < n.terms.length) { const v = constValue(n.terms[j]); if (v !== null) out.push(v); } }
    });
  }
  for (const key of ['a', 'b', 'dflt']) breakpoints(n[key], out);
  for (const key of ['args', 'terms']) if (n[key]) n[key].forEach((m) => breakpoints(m, out));
  if (n.clauses) n.clauses.forEach((c) => { breakpoints(c.cond, out); breakpoints(c.val, out); });
  return out;
}

// A top-level term "a * bump(x, c, w)" or "a * spike(x, c, w)" with constant a, c, w.
function brushTerm(term) {
  let n = term.node, a = term.sign;
  if (n.k === 'neg') { a = -a; n = n.a; }
  let call = null;
  if (n.k === 'call') call = n;
  else if (n.k === 'bin' && n.op === '*') {
    if (n.b.k === 'call' && constValue(n.a) !== null) { a *= constValue(n.a); call = n.b; }
    else if (n.a.k === 'call' && constValue(n.b) !== null) { a *= constValue(n.b); call = n.a; }
  }
  if (!call || (call.f !== 'bump' && call.f !== 'spike') || call.args[0].k !== 'var') return null;
  const c = constValue(call.args[1]), w = constValue(call.args[2]);
  if (c === null || w === null || !(w > 0)) return null;
  const src = (k) => (call.spans ? term.text.slice(call.spans[k][0] - term.start, call.spans[k][1] - term.start) : null);
  return { kind: call.f, a, c, w, start: term.start, end: term.end, first: !!term.first, cSrc: src(1), wSrc: src(2) };
}

// Parse a formula. Returns {f, terms, brushes, breaks} or throws FormulaError.
export function compileFormula(src) {
  if (!src.trim()) throw new FormulaError('type a formula for f(x)', 0);
  const p = new Parser(src);
  const { node, terms } = p.top();
  const f = compileNode(node);
  for (const t of terms) t.text = src.slice(t.start, t.end);
  return {
    src, f, terms,
    brushes: terms.map(brushTerm),
    breaks: breakpoints(node).map((v) => ((v % TAU) + TAU) % TAU),
  };
}

// --------------------------------------------------------------- Fourier form
// r(x) = a0 + sum_n A_n cos(n (x - phi_n)), n = 1..N, with A_n >= 0 and phi_n in
// [0, 2pi/n): A_n is how strong the n-lobed wobble is and phi_n turns it. The formula
// text is generated from the coefficients, so everything downstream (sampling, the
// graph, the solver) is the same as for a typed formula.

const trimNum = (v, d) => {
  const s = v.toFixed(d).replace(/(\.\d*?)0+$/, '$1').replace(/\.$/, '');
  return s === '-0' ? '0' : s;
};

// The formula text for the coefficients {a0, A: [A_1..A_N], phi: [phi_1..phi_N]}.
export function fourierFormula(fc) {
  let s = trimNum(fc.a0, 3);
  fc.A.forEach((A, i) => {
    const n = i + 1;
    if (!(Math.abs(A) >= 5e-4)) return;
    const ph = fc.phi[i] || 0;
    const nx = n === 1 ? 'x' : `${n}x`;
    const arg = Math.abs(ph) < 5e-5 ? nx : n === 1 ? `x - ${trimNum(ph, 4)}` : `${n}(x - ${trimNum(ph, 4)})`;
    const a = trimNum(A, 3);
    s += ` + ${a === '1' ? '' : a}cos(${arg})`;
  });
  return s;
}

// The narrowest bump that N terms reproduce without visible ripples (its Fourier
// coefficients fall like e^{-n^2 w^2 / 2}, so N w of about 2.2 keeps the cut-off part small).
export function fourierMinWidth(N) { return 2.2 / Math.max(1, N); }

// A bump (or spike) of width w as an N-term cosine series centred at 0, scaled to 1 at
// its centre: K(t) = k[0] + sum_n k[n] cos(n t), K(0) = 1. Adding a K(x - c) to f moves
// f(c) by exactly a, so a drag can make the curve pass through the pointer.
export function fourierKernel(kind, w, N, M = 1024) {
  const g = FUNCS[kind][1];
  const h = new Float64Array(M);
  for (let k = 0; k < M; k++) h[k] = g((TAU * k) / M, 0, w);
  const kk = new Float64Array(N + 1);
  for (let k = 0; k < M; k++) kk[0] += h[k];
  kk[0] /= M;
  for (let n = 1; n <= N; n++) {
    let c = 0;
    for (let k = 0; k < M; k++) c += h[k] * Math.cos((TAU * n * k) / M);
    kk[n] = (2 * c) / M;
  }
  let K0 = 0;
  for (let n = 0; n <= N; n++) K0 += kk[n];
  for (let n = 0; n <= N; n++) kk[n] /= K0;
  return kk;
}

// f(x) for the coefficients {a0, A, phi}
export function fourierValue(fc, x) {
  let v = fc.a0;
  for (let i = 0; i < fc.A.length; i++) if (fc.A[i]) v += fc.A[i] * Math.cos((i + 1) * (x - fc.phi[i]));
  return v;
}

// fc plus a K(x - c): in the form a0 + sum (al_n cos nx + be_n sin nx), then back to A_n, phi_n
export function fourierAddKernel(fc, kern, a, c) {
  const out = { N: fc.N, a0: fc.a0 + a * kern[0], A: [], phi: [] };
  for (let i = 0; i < fc.N; i++) {
    const n = i + 1, A = fc.A[i] || 0, ph = fc.phi[i] || 0;
    const al = A * Math.cos(n * ph) + a * kern[n] * Math.cos(n * c);
    const be = A * Math.sin(n * ph) + a * kern[n] * Math.sin(n * c);
    const amp = Math.hypot(al, be);
    const per = TAU / n;
    let p = amp > 1e-12 ? Math.atan2(be, al) / n : 0;
    p = ((p % per) + per) % per;
    out.A.push(amp < 5e-4 ? 0 : amp);
    out.phi.push(amp < 5e-4 || per - p < 1e-9 ? 0 : p);
  }
  return out;
}

// The first N Fourier coefficients of f in that form, from M samples, and the rms of
// what the N terms leave out, relative to |a0| (null if f is not finite everywhere).
export function fourierProject(f, N, M = 2048) {
  const y = new Float64Array(M);
  for (let k = 0; k < M; k++) {
    const v = f((TAU * k) / M);
    if (!Number.isFinite(v)) return null;
    y[k] = v;
  }
  let a0 = 0;
  for (let k = 0; k < M; k++) a0 += y[k];
  a0 /= M;
  const A = [], phi = [];
  let kept = 0;
  for (let n = 1; n <= N; n++) {
    let c = 0, s = 0;
    for (let k = 0; k < M; k++) { const t = (TAU * n * k) / M; c += y[k] * Math.cos(t); s += y[k] * Math.sin(t); }
    c *= 2 / M; s *= 2 / M;                      // y ~ c cos(nx) + s sin(nx) = A cos(n(x - phi))
    const amp = Math.hypot(c, s);
    let ph = amp > 1e-12 ? Math.atan2(s, c) / n : 0;
    const per = TAU / n;
    ph = ((ph % per) + per) % per;
    if (per - ph < 1e-9) ph = 0;
    A.push(amp); phi.push(ph);
    kept += amp * amp / 2;
  }
  let tot = 0;
  for (let k = 0; k < M; k++) tot += (y[k] - a0) * (y[k] - a0);
  tot /= M;
  const residual = Math.sqrt(Math.max(tot - kept, 0)) / Math.max(Math.abs(a0), 1e-12);
  return { a0, A, phi, residual };
}

// --------------------------------------------------------------- sampling
const M = 1536;          // uniform samples of [0, 2pi) (divisible by 2^9 and 3)

// The drum r = f(x): the closed polyline, its corner flags (kinks and jumps of f), and the
// problems with f if it does not define a drum (error is then a message).
export function sampleFormula(cf) {
  const f = cf.f;
  const eps = 1e-9;
  const brk = [...new Set(cf.breaks.filter((b) => b > 1e-7 && b < TAU - 1e-7).map((b) => +b.toPrecision(12)))].sort((a, b) => a - b)
    .filter((b, i, arr) => i === 0 || b - arr[i - 1] > 1e-7);
  const xs = [];
  for (let k = 0; k < M; k++) {
    const x = TAU * k / M;
    if (!brk.some((b) => Math.abs(x - b) < 1e-7)) xs.push(x);
  }
  // a break point where f is continuous (a kink) is one point; at a jump of f the boundary
  // runs along the ray, between points just before and just after it
  for (const b of brk) {
    const fl = f(b - eps), fr = f(b + eps);
    if (Number.isFinite(fl) && Number.isFinite(fr) && Math.abs(fl - fr) > 1e-6 * (1 + Math.abs(fl))) xs.push(b - eps, b + eps);
    else xs.push(b);
  }
  xs.sort((a, b) => a - b);
  const xu = xs;
  const fv = xu.map((x) => f(x));
  const out = { xs: xu, fv, r: fv, error: null, warnings: [], shift: 0, open: false };
  const bad = fv.findIndex((v) => !Number.isFinite(v));
  if (bad >= 0) { out.error = `f is not defined at x = ${xu[bad].toFixed(3)}`; out.badX = xu[bad]; return out; }
  // f(0) and f(2pi) differ: the boundary is closed by a straight edge along the ray x = 0,
  // from the end of the curve (a point just before 2pi) to its start (x = 0)
  const f0 = f(0), f1 = f(TAU), fEnd = f(TAU - eps);
  if (!Number.isFinite(f1) || !Number.isFinite(fEnd)) { out.error = 'f is not defined at x = 2π'; out.badX = TAU; return out; }
  const open = !(Math.abs(f0 - f1) <= 1e-9 * (1 + Math.abs(f0)));
  if (open) { xu.push(TAU - eps); fv.push(fEnd); }
  out.open = open;
  // f reaches 0 or below: the radius is f shifted up so that its smallest value is 1
  let lo = Infinity, at = 0;
  fv.forEach((v, i) => { if (v < lo) { lo = v; at = xu[i]; } });
  const shift = lo <= 0 ? 1 - lo : 0;
  const r = shift ? fv.map((v) => v + shift) : fv.slice();
  out.r = r;
  out.shift = shift;
  if (shift) {
    out.warnings.push(`f is ${lo < 0 ? 'negative' : 'zero'} at some angles (smallest value f(${at.toFixed(3)}) = ${fmtNum(lo)}), ` +
      `so the drum uses the radius r = f(x) + ${fmtNum(shift)}, whose smallest value is 1 (dashed on the graph).`);
  }
  if (open) {
    out.warnings.push(`f(0) = ${fmtNum(f0)} but f(2π) = ${fmtNum(f1)}, so the boundary is closed by a straight edge along ` +
      `the ray x = 0, with a corner at each end.`);
  }
  const rad = (x) => f(x) + shift;
  // corners: at the formula's break points, and where the polyline turns sharply compared
  // with its neighbours (a kink that the formula does not announce). A kink between two
  // samples shows as two sharp turns side by side; it is then located where the chords on
  // either side meet, and a point is added there.
  const turns = (P) => P.map((p, i) => {
    const n = P.length, a = P[(i - 1 + n) % n], b = P[(i + 1) % n];
    const t1 = Math.atan2(p[1] - a[1], p[0] - a[0]), t2 = Math.atan2(b[1] - p[1], b[0] - p[0]);
    return Math.abs(wrapPi(t2 - t1));
  });
  const polar = () => xu.map((x, i) => [r[i] * Math.cos(x), r[i] * Math.sin(x)]);
  const SHARP = 0.35;
  let pts = polar(), turn = turns(pts), n = pts.length;
  const T = (i) => turn[((i % n) + n) % n];
  // where the chords P0P1 and P2P3 meet, as an angle between xa and xb (or null)
  const meet = (P0, P1, P2, P3, xa, xb) => {
    const d1 = [P1[0] - P0[0], P1[1] - P0[1]], d2 = [P3[0] - P2[0], P3[1] - P2[1]];
    const den = d1[0] * d2[1] - d1[1] * d2[0];
    if (Math.abs(den) < 1e-300) return null;
    const t = ((P2[0] - P1[0]) * d2[1] - (P2[1] - P1[1]) * d2[0]) / den;
    let xq = Math.atan2(P1[1] + t * d1[1], P1[0] + t * d1[0]);
    xq += TAU * Math.round((0.5 * (xa + xb) - xq) / TAU);
    return xq > xa + 1e-7 && xq < xb - 1e-7 ? xq : null;
  };
  // the formula's break points; with an open curve also its two ends, which stay where they are
  const onBreak = (x) => brk.some((b) => Math.abs(x - b) <= 1.5 * eps) || (open && (x <= 1e-7 || x >= TAU - 2 * eps));
  const X = (i) => (i < 0 ? xu[i + n] - TAU : i >= n ? xu[i - n] + TAU : xu[i]);
  const Pt = (i) => pts[((i % n) + n) % n];
  const extra = [], moved = new Map();
  for (let i = 0; i < n; i++) {
    const a = T(i), b = T(i + 1);
    if (a > SHARP && a > 4 * Math.max(T(i - 1), b)) {
      if (i === 0 || onBreak(xu[i])) continue;      // x = 0 stays where it is (a corner)
      // a kink at (or next to) sample i: move the sample onto it
      const xq = meet(Pt(i - 2), Pt(i - 1), Pt(i + 1), Pt(i + 2), X(i - 1), X(i + 1));
      if (xq !== null) moved.set(i, ((xq % TAU) + TAU) % TAU);
    } else if (a + b > SHARP && Math.min(a, b) > 4 * Math.max(T(i - 1), T(i + 2)) && Math.min(a, b) > 0.25 * (a + b) &&
               !onBreak(xu[i]) && !onBreak(X(i + 1))) {
      // a kink between samples i and i + 1: add a point there
      const xq = meet(Pt(i - 1), Pt(i), Pt(i + 1), Pt(i + 2), X(i), X(i + 1));
      if (xq !== null) extra.push(((xq % TAU) + TAU) % TAU);
    }
  }
  if (extra.length || moved.size) {
    for (const [i, x] of moved) { const v = rad(x); if (Number.isFinite(v) && v > 0) { xu[i] = x; r[i] = v; extra.push(x); } }
    for (const x of extra.filter((x) => ![...moved.values()].includes(x))) { const v = rad(x); if (Number.isFinite(v) && v > 0) { xu.push(x); r.push(v); } }
    const ord = xu.map((_, i) => i).sort((p, q) => xu[p] - xu[q]);
    const xs2 = ord.map((i) => xu[i]), r2 = ord.map((i) => r[i]);
    xu.length = 0; r.length = 0; xu.push(...xs2); r.push(...r2);
    pts = polar(); turn = turns(pts); n = pts.length;
  }
  const isExtra = new Set(extra);
  const corner = pts.map((_, i) => {
    const x = xu[i];
    if (isExtra.has(x) || brk.some((b) => Math.abs(x - b) <= 1.5 * eps)) return true;
    return T(i) > SHARP && T(i) > 4 * Math.max(T(i - 1), T(i + 1));
  });
  if (open || cf.breaks.some((b) => b <= 1e-7 || b >= TAU - 1e-7)) corner[0] = true;
  if (open) corner[n - 1] = true;
  out.fv = r.map((v) => v - shift);     // f itself at the samples (for the graph)
  out.pts = pts;
  out.corner = corner;
  out.area = Math.abs(signedArea(pts));
  let per = 0;
  for (let i = 0; i < n; i++) { const a = pts[i], b = pts[(i + 1) % n]; per += Math.hypot(b[0] - a[0], b[1] - a[1]); }
  out.perim = per;
  return out;
}

export function fmtNum(v) {
  if (!Number.isFinite(v)) return String(v);
  if (v !== 0 && Math.abs(v) < 1e-3) return v.toPrecision(2);
  return String(Number(v.toFixed(3)));
}

export const FORMULA_PRESETS = {
  disk: '1',
  ellipse: '2/sqrt(cos(x)^2 + 4sin(x)^2)',
  flower: '1 + 0.3cos(5x)',
  limacon: '1 + 0.6cos(x)',
  hexagon: 'cos(pi/6)/cos(mod(x, pi/3) - pi/6)',
  square: '1/max(|cos(x)|, |sin(x)|)',
  halves: '{pi/2 < x < 3pi/2: 0.6, 1}',
  petals: '0.5 + 0.5|cos(2.5x)|',
  bumped: '1 + 0.4bump(x, pi/2, 0.3) - 0.3spike(x, 3pi/2, 0.5)',
};

// ------------------------------------------------------------ graph view
// A Desmos-like plot of y = f(x) on [0, 2pi], edited like the freeform drums:
//   every top-level term a*bump(x, c, w) or a*spike(x, c, w) of f is a handle on the graph
//   at (c, f(c)); dragging it moves c sideways and sets a so that the curve passes through
//   the pointer; right-click removes the term; the scroll wheel over it sets its width w
//   dragging the curve elsewhere adds a new term there (a bump; with Shift, a spike) and
//   drags its handle; the scroll wheel elsewhere sets the width of new terms
// The formula text is rewritten with every change (only the term concerned).
export class FormulaGraph {
  constructor(canvas, app) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.app = app;
    this.W = 1; this.H = 1; this.dpr = 1;
    this.width = 0.35;               // brush width w
    this.yr = [0, 1.5];
    this.mouse = null;               // [sx, sy]
    this.drag = null;
    this.shift = false;
    this.dirty = true;
    this.avoid = { left: 0, right: 0 };
    canvas.addEventListener('pointerdown', (e) => this._down(e));
    canvas.addEventListener('pointermove', (e) => this._move(e));
    canvas.addEventListener('pointerup', (e) => this._up(e));
    canvas.addEventListener('pointercancel', () => { this.drag = null; this.dirty = true; });
    canvas.addEventListener('pointerleave', () => { if (!this.drag) { this.mouse = null; this.hoverHandle = null; this.dirty = true; this.app.onGraphHover(null); } });
    canvas.addEventListener('wheel', (e) => this._wheel(e), { passive: false });
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    window.addEventListener('keydown', (e) => { if (e.key === 'Shift') { this.shift = true; this.dirty = true; } });
    window.addEventListener('keyup', (e) => { if (e.key === 'Shift') { this.shift = false; this.dirty = true; } });
  }

  resize() {
    const r = this.canvas.getBoundingClientRect();
    this.dpr = window.devicePixelRatio || 1;
    this.W = Math.max(1, r.width); this.H = Math.max(1, r.height);
    this.canvas.width = Math.round(this.W * this.dpr);
    this.canvas.height = Math.round(this.H * this.dpr);
    this.dirty = true;
  }

  // the plot area, clear of the panels on either side
  rect() {
    const x0 = Math.min(this.W - 200, this.avoid.left + 64), x1 = Math.max(x0 + 150, this.W - this.avoid.right - 36);
    return { x0, x1, y0: 56, y1: this.H - 64 };
  }
  sx(x) { const r = this.rect(); return r.x0 + (x / TAU) * (r.x1 - r.x0); }
  sy(y) { const r = this.rect(); return r.y1 - ((y - this.yr[0]) / (this.yr[1] - this.yr[0])) * (r.y1 - r.y0); }
  wx(px) { const r = this.rect(); return ((px - r.x0) / (r.x1 - r.x0)) * TAU; }
  wy(py) { const r = this.rect(); return this.yr[0] + ((r.y1 - py) / (r.y1 - r.y0)) * (this.yr[1] - this.yr[0]); }

  // vertical range: from 0 (or below, if f dips below it) to above the largest value
  fitRange(expandOnly = false) {
    const s = this.app.state.fxSample;
    let lo = 0, hi = 1.5;
    if (s && s.r && s.r.length) {
      const fin = [...(s.fv || []), ...s.r].filter(Number.isFinite);     // f and the radius used
      if (fin.length) {
        const mx = Math.max(...fin), mn = Math.min(...fin);
        hi = Math.max(0.5, 1.25 * mx);
        lo = Math.min(0, mn - 0.15 * Math.max(1e-9, mx - mn));
      }
    }
    if (expandOnly) { lo = Math.min(lo, this.yr[0]); hi = Math.max(hi, this.yr[1]); }
    const { step } = niceStep((hi - lo) / 6);
    this.yr = [Math.floor(lo / step + 1e-9) * step, Math.ceil(hi / step - 1e-9) * step];
    this.dirty = true;
  }

  _local(e) { const r = this.canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
  _editable() { const st = this.app.state; return !st.locked && !st.busy && !!st.fxCompiled; }
  // the Fourier form: a drag adds an N-term bump to the coefficients (no handles)
  _fourier() { return this.app.state.fxKind === 'fourier'; }

  // the curve near the cursor?
  _nearCurve(s) {
    const cf = this.app.state.fxCompiled;
    if (!cf) return null;
    const x = this.wx(s[0]);
    if (x < -0.02 || x > TAU + 0.02) return null;
    const xc = Math.min(TAU, Math.max(0, x));
    const y = cf.f(xc);
    if (!Number.isFinite(y)) return null;
    return Math.abs(this.sy(y) - s[1]) <= 10 ? { x: xc, y } : null;
  }

  // the handle (a bump or spike term of f, drawn at (c, f(c))) under the cursor
  _handleAt(s) {
    const cf = this.app.state.fxCompiled;
    if (!cf || this._fourier()) return null;
    let best = null, bestD = 10;
    cf.brushes.forEach((b, k) => {
      if (!b) return;
      const y = cf.f(b.c);
      if (!Number.isFinite(y)) return;
      const d = Math.hypot(this.sx(b.c) - s[0], this.sy(y) - s[1]);
      if (d < bestD) { bestD = d; best = { k, b, y }; }
    });
    return best;
  }

  // Start dragging the handle of `term`, or of a new term (term null) at the pointer. base
  // is f without that term, so that the term's height can make the curve pass through the
  // pointer: f(c) = base(c) + a, since bump and spike are 1 at their centre.
  _startDrag(s, kind, term, w) {
    if (this._fourier()) { this._startFourierDrag(s, kind, w); return; }
    const cf = this.app.state.fxCompiled, f0 = cf.f, g = FUNCS[kind][1];
    const base = term ? (x) => f0(x) - term.a * g(x, term.c, term.w) : f0;
    const c0 = term ? term.c : Math.min(TAU, Math.max(0, this.wx(s[0])));
    this.drag = { kind, w, base, src: cf.src, term, c0, c: c0, a: term ? term.a : 0, startS: s, moved: false };
    this.app.pushUndo();
    this.dirty = true;
  }

  // The Fourier form: the coefficients at the start, and the N-term bump (of width at least
  // what N terms allow) that the drag adds, a K(x - c), with a chosen so that f(c) = y.
  _startFourierDrag(s, kind, w) {
    const fc = this.app.state.fourier;
    const fc0 = { N: fc.N, a0: fc.a0, A: [...fc.A], phi: [...fc.phi] };
    const wf = Math.max(w, fourierMinWidth(fc.N));
    const kern = fourierKernel(kind, wf, fc.N);
    const c0 = Math.min(TAU, Math.max(0, this.wx(s[0])));
    this.drag = { fourier: true, kind, w: wf, kern, fc0, base: (x) => fourierValue(fc0, x), c0, c: c0, a: 0, startS: s, moved: false };
    this.app.pushUndo();
    this.dirty = true;
  }

  _down(e) {
    const s = this._local(e);
    this.canvas.setPointerCapture(e.pointerId);
    this.mouse = s;
    if (!this._editable()) return;
    const h = this._handleAt(s);
    if (e.button === 2) { if (h) this._removeTerm(h.b); return; }
    if (e.button !== 0) return;
    if (h) { this._startDrag(s, h.b.kind, h.b, h.b.w); return; }
    if (this._nearCurve(s)) this._startDrag(s, e.shiftKey ? 'spike' : 'bump', null, this.width);
  }

  _move(e) {
    const s = this._local(e);
    this.mouse = s;
    const d = this.drag;
    if (d) {
      if (!d.moved && Math.hypot(s[0] - d.startS[0], s[1] - d.startS[1]) < 3) return;
      d.moved = true;
      const r = this.rect();
      // sideways the handle moves the term (within 4 px it stays where it was, and keeps
      // its position as written); up and down it sets the height
      let c = Math.min(TAU, Math.max(0, this.wx(s[0])));
      d.cKept = Math.abs(this.sx(c) - this.sx(d.c0)) < 4;
      if (d.cKept) c = d.c0;
      d.c = c;
      // the vertical range stays fixed while dragging (it is refitted on release): if it grew
      // under a still pointer, the pointer would map to ever larger values and run away
      const y = this.wy(Math.min(r.y1 + 40, Math.max(r.y0 - 40, s[1])));
      d.a = y - d.base(c);
      if (d.fourier) this.app.setFourier(fourierAddKernel(d.fc0, d.kern, d.a, c), { fromDrag: true });
      else this.app.setFormula(this._withTerm(d), { fromDrag: true });
      this.app.onGraphHover(d.c);
      this.canvas.style.cursor = 'grabbing';
    } else {
      const ed = this._editable();
      this.hoverHandle = ed ? this._handleAt(s) : null;
      const curve = ed && !this.hoverHandle ? this._nearCurve(s) : null;
      this.canvas.style.cursor = !ed ? 'default' : this.hoverHandle ? 'grab' : curve ? 'pointer' : 'crosshair';
      const x = this.wx(s[0]);
      this.app.onGraphHover(x >= 0 && x <= TAU ? x : null);
    }
    this.dirty = true;
  }

  _up() {
    const d = this.drag;
    this.drag = null;
    if (d) {
      if (!d.moved) this.app.dropUndo();      // a click without a drag changes nothing
      this.fitRange();
      if (this.mouse) this.hoverHandle = this._handleAt(this.mouse);
    }
    this.dirty = true;
  }

  // right-click on a handle: the formula without that term
  _removeTerm(b) {
    const src = this.app.state.fxCompiled.src;
    let left = src.slice(0, b.start).replace(/\s+$/, ''), right = src.slice(b.end);
    if (b.first) right = right.replace(/^\s*\+\s*/, '').replace(/^\s+/, '');   // the next term comes first now
    const text = (left + right).trim() || '1';
    this.app.pushUndo();
    this.app.setFormula(text);
    this.hoverHandle = null;
    this.dirty = true;
  }

  _wheel(e) {
    e.preventDefault();
    if (this.drag) return;
    const dy = e.deltaMode === 1 ? e.deltaY * 33 : e.deltaMode === 2 ? e.deltaY * 400 : e.deltaY;
    const k = Math.exp(-dy * 0.0015);
    const h = this._editable() ? this._handleAt(this._local(e)) : null;
    if (h) {
      // over a handle: that term's width (its height and centre stay, and so does f(c))
      const b = h.b;
      if (!this.wheelBurst) this.app.pushUndo();          // one undo step per burst of scrolling
      clearTimeout(this.wheelBurst);
      this.wheelBurst = setTimeout(() => { this.wheelBurst = null; }, 700);
      const w = Math.min(2.5, Math.max(0.03, b.w * k));
      this.app.setFormula(this._withTerm({ kind: b.kind, w, c: b.c, a: b.a, term: b, src: this.app.state.fxCompiled.src, cKept: true }), { fromDrag: true });
      this.hoverHandle = this._handleAt(this._local(e));
      this.dirty = true;
      return;
    }
    this.width = Math.min(2.5, Math.max(0.03, this.width * k));
    this.app.onBrushWidth(this.width);
    this.dirty = true;
  }

  // the formula with the term (d.term, or a new one) set to d.a * kind(x, d.c, d.w); an
  // unchanged centre or width keeps its text as written (pi/2 stays pi/2)
  _withTerm(d) {
    const t = d.term;
    const cTxt = t && d.cKept && t.cSrc ? t.cSrc.trim() : fmtNum(d.c);
    const wTxt = t && t.wSrc && d.w === t.w ? t.wSrc.trim() : fmtNum(d.w);
    const body = `${fmtNum(Math.abs(d.a))}${d.kind}(x, ${cTxt}, ${wTxt})`;
    if (t) {
      const text = t.first ? `${d.a < 0 ? '-' : ''}${body}` : `${d.a < 0 ? '-' : '+'} ${body}`;
      return d.src.slice(0, t.start) + text + d.src.slice(t.end);
    }
    return `${d.src.replace(/\s+$/, '')} ${d.a < 0 ? '-' : '+'} ${body}`;
  }

  draw() {
    this.dirty = false;
    const ctx = this.ctx, st = this.app.state;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.fillStyle = C.bg;
    ctx.fillRect(0, 0, this.W, this.H);
    const r = this.rect();
    const font = '12px -apple-system, "Segoe UI", system-ui, sans-serif';
    // grid: x at multiples of pi/8 (labelled every pi/2), y at nice steps
    const { step: ys } = niceStep((this.yr[1] - this.yr[0]) / 6);
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let k = 0; k <= 16; k++) { if (k % 4) { const px = Math.round(this.sx(k * Math.PI / 8)) + 0.5; ctx.moveTo(px, r.y0); ctx.lineTo(px, r.y1); } }
    for (let y = this.yr[0]; y <= this.yr[1] + 1e-9; y += ys / 5) { const py = Math.round(this.sy(y)) + 0.5; ctx.moveTo(r.x0, py); ctx.lineTo(r.x1, py); }
    ctx.strokeStyle = C.gridMinor; ctx.stroke();
    ctx.beginPath();
    for (let k = 0; k <= 4; k++) { const px = Math.round(this.sx(k * Math.PI / 2)) + 0.5; ctx.moveTo(px, r.y0); ctx.lineTo(px, r.y1); }
    for (let y = Math.ceil(this.yr[0] / ys - 1e-9) * ys; y <= this.yr[1] + 1e-9; y += ys) { const py = Math.round(this.sy(y)) + 0.5; ctx.moveTo(r.x0, py); ctx.lineTo(r.x1, py); }
    ctx.strokeStyle = C.gridMajor; ctx.stroke();
    // axes: y = 0 and x = 0
    ctx.beginPath();
    const oy = Math.round(this.sy(0)) + 0.5, ox = Math.round(this.sx(0)) + 0.5;
    ctx.moveTo(r.x0, oy); ctx.lineTo(r.x1, oy); ctx.moveTo(ox, r.y0); ctx.lineTo(ox, r.y1);
    ctx.strokeStyle = C.axis; ctx.lineWidth = 1.5; ctx.stroke();
    // labels
    ctx.font = font; ctx.fillStyle = C.muted;
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ['0', 'π/2', 'π', '3π/2', '2π'].forEach((t, k) => ctx.fillText(t, this.sx(k * Math.PI / 2), Math.min(r.y1, Math.max(r.y0, oy)) + 6));
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (let y = Math.ceil(this.yr[0] / ys - 1e-9) * ys; y <= this.yr[1] + 1e-9; y += ys) {
      if (Math.abs(y) < ys * 1e-6) continue;
      ctx.fillText(formatTick(y, ys), r.x0 - 8, this.sy(y));
    }
    ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
    ctx.fillStyle = C.text; ctx.font = 'italic 13px -apple-system, "Segoe UI", system-ui, sans-serif';
    ctx.fillText('y = f(x)', r.x0 + 6, r.y0 - 8);
    ctx.textAlign = 'right'; ctx.fillText('x', r.x1, Math.min(r.y1, Math.max(r.y0, oy)) - 6);

    const cf = st.fxCompiled, smp = st.fxSample;
    // brush preview: the band of width w of the term being dragged or hovered, or of the
    // new term a drag on the curve would make
    const d = this.drag;
    const hh = !d && this._editable() && this.mouse ? this._handleAt(this.mouse) : null;
    const near = this.mouse && !d && !hh && this._editable() ? this._nearCurve(this.mouse) : null;
    const bc = d ? d.c : hh ? hh.b.c : near ? near.x : null;
    if (bc !== null && cf) {
      const kind = d ? d.kind : hh ? hh.b.kind : this.shift ? 'spike' : 'bump';
      const four = this._fourier(), N = four ? st.fourier.N : 0;
      const w = d ? d.w : hh ? hh.b.w : four ? Math.max(this.width, fourierMinWidth(N)) : this.width;
      let g = FUNCS[kind][1];
      if (four) {
        const kern = d && d.kern ? d.kern : this._kernCache(kind, w, N);
        g = (x, c) => { let v = kern[0]; for (let n = 1; n <= N; n++) v += kern[n] * Math.cos(n * (x - c)); return v; };
      }
      ctx.beginPath();
      for (let i = 0; i <= 400; i++) {
        const x = TAU * i / 400, h = g(x, bc, w);
        const px = this.sx(x), py = this.sy(0) - h * 28;
        if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py);
      }
      ctx.lineTo(this.sx(TAU), this.sy(0)); ctx.lineTo(this.sx(0), this.sy(0)); ctx.closePath();
      ctx.fillStyle = rgba(C.gold, 0.16); ctx.fill();
      ctx.font = '11.5px -apple-system, "Segoe UI", system-ui, sans-serif';
      ctx.fillStyle = rgba(C.gold, 0.9); ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
      ctx.fillText(four ? `${kind}, w = ${fmtNum(w)}, ${N} terms` : `${kind}, w = ${fmtNum(w)}`, this.sx(bc), this.sy(0) - 32);
    }
    // the curve f; where f <= 0 it is drawn in gold, and the radius actually used,
    // r = f + shift, is drawn dashed (sampleFormula)
    if (cf && smp && smp.r) {
      ctx.save();
      ctx.beginPath(); ctx.rect(r.x0 - 2, r.y0 - 50, r.x1 - r.x0 + 4, r.y1 - r.y0 + 100); ctx.clip();
      // a dense grid plus the samples of the drum (which include the jumps of f)
      const xs = [...smp.xs];
      for (let i = 0; i <= 1200; i++) xs.push(TAU * i / 1200);
      xs.sort((a, b) => a - b);
      ctx.lineWidth = 2.4; ctx.lineJoin = 'round';
      let cur = null, prev = null;
      const flush = () => { if (cur) { ctx.strokeStyle = cur.good ? C.aqua : C.gold; ctx.stroke(); cur = null; } };
      for (const x of xs) {
        const y = cf.f(x);
        if (!Number.isFinite(y)) { flush(); prev = null; continue; }
        const q = { px: this.sx(x), py: this.sy(y), good: y > 0 };
        if (prev) {
          if (!cur || cur.good !== q.good) { flush(); ctx.beginPath(); ctx.moveTo(prev.px, prev.py); cur = { good: q.good }; }
          ctx.lineTo(q.px, q.py);
        }
        prev = q;
      }
      flush();
      if (!smp.error && smp.shift > 0) {
        ctx.beginPath();
        let first = true;
        for (const x of xs) {
          const y = cf.f(x);
          if (!Number.isFinite(y)) { first = true; continue; }
          const px = this.sx(x), py = this.sy(y + smp.shift);
          if (first) { ctx.moveTo(px, py); first = false; } else ctx.lineTo(px, py);
        }
        ctx.setLineDash([7, 5]); ctx.strokeStyle = C.gold; ctx.lineWidth = 1.8; ctx.stroke(); ctx.setLineDash([]);
        const yEnd = cf.f(TAU) + smp.shift;
        ctx.font = 'italic 12px -apple-system, "Segoe UI", system-ui, sans-serif';
        ctx.fillStyle = C.gold; ctx.textAlign = 'right'; ctx.textBaseline = 'bottom';
        ctx.fillText(`r = f(x) + ${fmtNum(smp.shift)}`, r.x1 - 4, this.sy(yEnd) - 6);
      }
      ctx.restore();
      // corners of the drum (kinks and jumps of f), on the radius used
      if (!smp.error && smp.corner) {
        smp.corner.forEach((c, i) => { if (c) this._dot(ctx, [this.sx(smp.xs[i]), this.sy(smp.r[i])], 2.6, C.aqua, null); });
      }
      // the handles: a ring for each bump term, a diamond for each spike term
      if (!st.locked && st.fxKind !== 'fourier') {
        cf.brushes.forEach((b, k) => {
          if (!b) return;
          const y = cf.f(b.c);
          if (!Number.isFinite(y)) return;
          const q = [this.sx(b.c), this.sy(y)];
          const hot = (hh && hh.k === k) || (d && Math.abs(b.c - d.c) < 1e-9 && b.kind === d.kind);
          const rad = hot ? 7 : 5.5;
          if (b.kind === 'spike') {
            ctx.beginPath();
            ctx.moveTo(q[0], q[1] - rad - 0.5); ctx.lineTo(q[0] + rad + 0.5, q[1]); ctx.lineTo(q[0], q[1] + rad + 0.5); ctx.lineTo(q[0] - rad - 0.5, q[1]); ctx.closePath();
            ctx.fillStyle = hot ? C.gold : C.aqua; ctx.fill(); ctx.strokeStyle = C.bg; ctx.lineWidth = 1; ctx.stroke();
          } else {
            this._dot(ctx, q, rad, C.bg, hot ? C.gold : C.aqua, 2.2);
          }
        });
      }
      // f(0) and f(2pi) differ: the boundary is closed along the ray x = 0
      if (!smp.error && smp.open) {
        this._dot(ctx, [this.sx(0), this.sy(cf.f(0) + smp.shift)], 5.5, null, C.gold, 2);
        this._dot(ctx, [this.sx(TAU), this.sy(cf.f(TAU) + smp.shift)], 5.5, null, C.gold, 2);
      }
    }
    // readout at the cursor
    const hx = d ? d.c : hh ? hh.b.c : (this.mouse ? this.wx(this.mouse[0]) : null);
    if (cf && hx !== null && hx >= 0 && hx <= TAU) {
      const y = cf.f(hx);
      if (Number.isFinite(y)) {
        const q = [this.sx(hx), this.sy(y)];
        ctx.setLineDash([3, 4]);
        ctx.beginPath(); ctx.moveTo(q[0] + 0.5, r.y0); ctx.lineTo(q[0] + 0.5, r.y1);
        ctx.strokeStyle = rgba(C.white, 0.18); ctx.lineWidth = 1; ctx.stroke(); ctx.setLineDash([]);
        if (!hh && !d) this._dot(ctx, q, 4, C.bg, near ? C.gold : C.aqua, 2);
        const tb = hh ? hh.b : d ? { kind: d.kind, a: d.a, c: d.c, w: d.w } : null;
        const t = tb ? `${tb.kind}: a = ${fmtNum(tb.a)}, c = ${fmtNum(tb.c)}, w = ${fmtNum(tb.w)}` : `f(${hx.toFixed(3)}) = ${fmtNum(y)}`;
        ctx.font = '12px ui-monospace, "Cascadia Mono", Consolas, monospace';
        ctx.textAlign = q[0] > r.x1 - 160 ? 'right' : 'left'; ctx.textBaseline = 'bottom';
        ctx.lineWidth = 3; ctx.strokeStyle = C.halo; ctx.fillStyle = C.text;
        const tx = q[0] + (ctx.textAlign === 'left' ? 10 : -10);
        ctx.strokeText(t, tx, q[1] - 8); ctx.fillText(t, tx, q[1] - 8);
      }
    }
  }

  _kernCache(kind, w, N) {
    const key = `${kind}|${w}|${N}`;
    if (!this.kernKey || this.kernKey !== key) { this.kernKey = key; this.kern = fourierKernel(kind, w, N); }
    return this.kern;
  }

  _dot(ctx, q, r, fill, stroke, width = 1.5) {
    ctx.beginPath();
    ctx.arc(q[0], q[1], r, 0, 2 * Math.PI);
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
  }
}

// The drum r = f(theta) in a small square canvas, with a ray at the hovered angle.
export function drawDrumPreview(cv, smp, hoverX, f) {
  const S = 236, dpr = window.devicePixelRatio || 1;
  if (cv.width !== Math.round(S * dpr)) { cv.width = Math.round(S * dpr); cv.height = Math.round(S * dpr); }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = C.bg; ctx.fillRect(0, 0, S, S);
  let R = 1.2;
  if (smp && smp.r) { const fin = smp.r.filter(Number.isFinite).map(Math.abs); if (fin.length) R = Math.max(1e-9, ...fin) * 1.15; }
  const sc = (S / 2 - 8) / R, c = S / 2;
  const P = (x, y) => [c + x * sc, c - y * sc];
  const { step } = niceStep(R / 3);
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let k = 1; k * step <= R * 1.5; k++) { ctx.moveTo(c + k * step * sc, c); ctx.arc(c, c, k * step * sc, 0, 2 * Math.PI); }
  ctx.strokeStyle = C.gridMajor; ctx.stroke();
  ctx.beginPath(); ctx.moveTo(0, c + 0.5); ctx.lineTo(S, c + 0.5); ctx.moveTo(c + 0.5, 0); ctx.lineTo(c + 0.5, S);
  ctx.strokeStyle = C.axis; ctx.stroke();
  ctx.fillStyle = C.muted; ctx.font = '10.5px -apple-system, "Segoe UI", system-ui, sans-serif';
  ctx.textAlign = 'left'; ctx.textBaseline = 'top';
  ctx.fillText(formatTick(step, step), c + step * sc + 2, c + 2);
  if (smp && smp.pts) {
    ctx.beginPath();
    smp.pts.forEach((p, i) => { const q = P(p[0], p[1]); if (i) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); });
    ctx.closePath();
    ctx.fillStyle = rgba(C.aqua, 0.10); ctx.fill();
    ctx.strokeStyle = C.aqua; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.stroke();
  } else if (smp && smp.r) {
    // not a valid drum: draw what there is, in pink
    ctx.beginPath();
    smp.xs.forEach((x, i) => { const v = smp.r[i]; if (!Number.isFinite(v)) return; const q = P(v * Math.cos(x), v * Math.sin(x)); if (i) ctx.lineTo(q[0], q[1]); else ctx.moveTo(q[0], q[1]); });
    ctx.strokeStyle = rgba(C.pink, 0.8); ctx.lineWidth = 1.5; ctx.stroke();
  }
  if (hoverX !== null && hoverX !== undefined && f) {
    const v = f(hoverX);
    if (Number.isFinite(v)) {
      const q = P(v * Math.cos(hoverX), v * Math.sin(hoverX));
      ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(c, c); ctx.lineTo(q[0], q[1]);
      ctx.strokeStyle = C.gold; ctx.lineWidth = 1.2; ctx.stroke(); ctx.setLineDash([]);
      ctx.beginPath(); ctx.arc(q[0], q[1], 3.5, 0, 2 * Math.PI); ctx.fillStyle = C.gold; ctx.fill();
    }
  }
}
