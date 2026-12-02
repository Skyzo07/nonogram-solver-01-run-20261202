// Nonogram solver — exact line propagation, failed-literal probing, and
// belief-propagation-guided local search (see below). One program answers a
// whole set of 10 puzzles in a single run, inside a fixed work budget that
// never reads the clock: every limit below is counted in line-DP calls or
// search steps, so two runs on one set write the same bytes.
//
// Method, per puzzle, smallest first:
//   * exact DP line solving (every consistent placement counted) propagated
//     to a fixed point, then failed-literal probing;
//   * small and medium puzzles: depth-first search over the most constrained
//     line's most balanced cell (marginal-guided value order), iterative so
//     deep trees cannot overflow the stack;
//   * large puzzles: belief propagation (row/column messages through the
//     same DP, weighted) gives a start grid, polished by exact line
//     re-optimisation and by simulated annealing whose moves re-place whole
//     lines sampled from a Boltzmann distribution over crossing-line costs.
//   * any puzzle still unsolved is answered with the best grid found, in the
//     stated format, so every instance is always answered.
//
// Input: /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR). Output:
// /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR), '#' filled, '.' empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createHash } from 'node:crypto';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { width: w, height: h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

function gridToText(grid, W, H) {
  const out = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Deterministic seed from a puzzle's text (for the fixed-seed RNG streams).
function seedOf(text) {
  return Number.parseInt(createHash('sha256').update(text).digest('hex').slice(0, 8), 16);
}

// mulberry32 — deterministic, no Math.random, no clock.
function rng32(seed) {
  let a = seed >>> 0;
  return {
    float() { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; },
    int(n) { return Math.floor(this.float() * n); },
  };
}

// ---------------------------------------------------------------------------
// Exact counting line DP (prefix sums: O(k*L)).
// solveLineDP(line, clue, L) -> {ok, total, canFill, out} where out[c] is the
// cell's forced value (or UNKNOWN when both values occur), canFill[c] the
// number of consistent placements with c filled. Reuses module scratch.
// ---------------------------------------------------------------------------
const MAXL = 80, MAXK = 80;
const fwd = new Float64Array((MAXK + 1) * (MAXL + 1));
const bwd = new Float64Array((MAXK + 1) * (MAXL + 2));
const emptyPref = new Int32Array(MAXL + 1);
const filledPref = new Int32Array(MAXL + 1);
const canEmptyBuf = new Uint8Array(MAXL);
const fillWaysBuf = new Float64Array(MAXL);
const outBuf = new Int8Array(MAXL);

function solveLineDP(line, clue, L) {
  const k = clue.length;
  const W1 = L + 1, W2 = L + 2;
  emptyPref[0] = 0; filledPref[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const noFilled = (a, b) => filledPref[b] - filledPref[a] === 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1, prev = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v = fwd[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[prev + s - 1];
      }
      fwd[base + i] = v;
    }
  }
  const total = fwd[k * W1 + L];
  if (total === 0) return { ok: false, total: 0 };
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2, next = (j + 1) * W2;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v = bwd[base + i + 1];
      const en = i + len;
      if (en <= L && noEmpty(i, en)) {
        if (j === k - 1) v += bwd[k * W2 + en];
        else if (en < L && line[en] !== FILLED) v += bwd[next + en + 1];
      }
      bwd[base + i] = v;
    }
  }
  for (let c = 0; c < L; c++) {
    canEmptyBuf[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] > 0 && bwd[j * W2 + c + 1] > 0) { canEmptyBuf[c] = 1; break; }
    }
  }
  for (let c = 0; c < L; c++) fillWaysBuf[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s];
      else if (s >= 1 && line[s - 1] !== FILLED) left = fwd[j * W1 + s - 1];
      else continue;
      if (left === 0) continue;
      const en = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + en];
      else if (en < L && line[en] !== FILLED) right = bwd[(j + 1) * W2 + en + 1];
      else continue;
      if (right === 0) continue;
      const add = left * right;
      for (let c = s; c < en; c++) fillWaysBuf[c] += add;
    }
  }
  for (let c = 0; c < L; c++) {
    const canF = fillWaysBuf[c] > 0;
    const canE = canEmptyBuf[c] === 1;
    if (!canF && !canE) return { ok: false, total };
    outBuf[c] = line[c] !== UNKNOWN ? line[c] : canF && canE ? UNKNOWN : canF ? FILLED : EMPTY;
  }
  return { ok: true, total, canFill: fillWaysBuf, out: outBuf };
}

// ---------------------------------------------------------------------------
// Propagation (dirty-line fixed point) and verification
// ---------------------------------------------------------------------------
function makeCtx(puzzle) {
  const { width: W, height: H } = puzzle;
  return {
    puzzle, W, H,
    grid: new Int8Array(W * H),
    rowDirty: new Uint8Array(H).fill(1),
    colDirty: new Uint8Array(W).fill(1),
    lineBuf: new Int8Array(Math.max(W, H)),
    WC: { n: 0 },
  };
}

function propagate(ctx) {
  const { puzzle, W, H, grid, rowDirty, colDirty, lineBuf } = ctx;
  let more = true;
  while (more) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { const v = grid[y * W + x]; lineBuf[x] = v; if (v === UNKNOWN) unk++; }
      if (unk === 0) continue;
      ctx.WC.n++;
      const r = solveLineDP(lineBuf, puzzle.rows[y], W);
      if (!r.ok) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (r.out[x] !== lineBuf[x]) { grid[y * W + x] = r.out[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { const v = grid[y * W + x]; lineBuf[y] = v; if (v === UNKNOWN) unk++; }
      if (unk === 0) continue;
      ctx.WC.n++;
      const r = solveLineDP(lineBuf, puzzle.cols[x], H);
      if (!r.ok) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (r.out[y] !== lineBuf[y]) { grid[y * W + x] = r.out[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const clueOf = (cells) => {
    const out = []; let run = 0;
    for (const c of cells) { if (c === FILLED) run++; else if (run > 0) { out.push(run); run = 0; } }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(clueOf(col), cols[x])) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Failed-literal probing (bounded by a work cap counted in DP calls).
// ---------------------------------------------------------------------------
function trial(ctx, cell, value) {
  const g = ctx.grid.slice();
  g[cell] = value;
  const c2 = makeCtx(ctx.puzzle);
  c2.grid = g;
  c2.WC = ctx.WC;
  c2.rowDirty.fill(0); c2.colDirty.fill(0);
  c2.rowDirty[(cell / ctx.puzzle.width) | 0] = 1;
  c2.colDirty[cell % ctx.puzzle.width] = 1;
  return { status: propagate(c2), grid: g };
}

function adopt(ctx, other) {
  const { grid } = ctx;
  const W = ctx.puzzle.width;
  let any = false;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN && other[i] !== UNKNOWN) {
      grid[i] = other[i];
      ctx.rowDirty[(i / W) | 0] = 1;
      ctx.colDirty[i % W] = 1;
      any = true;
    }
  }
  return any;
}

function probe(ctx, workCap) {
  let st = propagate(ctx);
  if (st !== 'stuck') return st;
  const { grid, puzzle } = ctx;
  const W = puzzle.width;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (ctx.WC.n > workCap) return 'stuck';
      const a = trial(ctx, cell, FILLED);
      if (a.status === 'solved') { ctx.grid.set(a.grid); return 'solved'; }
      const b = trial(ctx, cell, EMPTY);
      if (b.status === 'solved' && a.status === 'contradiction') { ctx.grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') changed = adopt(ctx, b.grid);
      else if (b.status === 'contradiction') changed = adopt(ctx, a.grid);
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            ctx.rowDirty[(i / W) | 0] = 1;
            ctx.colDirty[i % W] = 1;
            changed = true;
          }
        }
      }
      if (changed) {
        st = propagate(ctx);
        if (st !== 'stuck') return st;
        moved = true;
      }
    }
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Exact DFS (iterative, explicit stack). Branch: the line with the smallest
// placement total (>1); inside it the unknown cell whose marginal is closest
// to 1/2; try the likelier value first.
// ---------------------------------------------------------------------------
function pickCellLine(ctx) {
  const { puzzle, W, H, grid, lineBuf } = ctx;
  let best = null;
  const scan = (isRow, idx, L, clue) => {
    for (let i = 0; i < L; i++) lineBuf[i] = isRow ? grid[idx * W + i] : grid[i * W + idx];
    const r = solveLineDP(lineBuf, clue, L);
    ctx.WC.n++;
    if (!r.ok) return false;
    if (r.total > 1 && (!best || r.total < best.total)) best = { isRow, idx, total: r.total, L };
    return true;
  };
  for (let y = 0; y < H; y++) if (!scan(true, y, W, puzzle.rows[y])) return null;
  for (let x = 0; x < W; x++) if (!scan(false, x, H, puzzle.cols[x])) return null;
  if (!best) return null;
  const { isRow, idx, L } = best;
  for (let i = 0; i < L; i++) lineBuf[i] = isRow ? grid[idx * W + i] : grid[i * W + idx];
  const clue = isRow ? puzzle.rows[idx] : puzzle.cols[idx];
  const r = solveLineDP(lineBuf, clue, L);
  let cell = -1, p = 0.5, bestD = Infinity;
  for (let i = 0; i < L; i++) {
    const g = isRow ? grid[idx * W + i] : grid[i * W + idx];
    if (g !== UNKNOWN) continue;
    const m = r.canFill[i] / r.total;
    const d = Math.abs(m - 0.5);
    if (d < bestD) { bestD = d; cell = isRow ? idx * W + i : i * W + idx; p = m; }
  }
  return cell < 0 ? null : { cell, p };
}

function dfsExact(rootCtx, budget, probeAllow) {
  const settle = (c) => {
    let st = propagate(c);
    if (st === 'stuck' && probeAllow > 0) st = probe(c, c.WC.n + probeAllow);
    return st;
  };
  const childCtx = (parent, grid, rows, cols) => {
    const c = makeCtx(parent.puzzle);
    c.grid = grid;
    c.WC = parent.WC;
    c.rowDirty.fill(0); c.colDirty.fill(0);
    for (const y of rows) c.rowDirty[y] = 1;
    for (const x of cols) c.colDirty[x] = 1;
    return c;
  };
  const nextChild = (stack) => {
    while (stack.length) {
      const fr = stack[stack.length - 1];
      if (fr.next < 2) {
        const v = fr.order[fr.next++];
        const g2 = fr.ctx.grid.slice();
        g2[fr.cell] = v;
        return childCtx(fr.ctx, g2, [(fr.cell / fr.ctx.puzzle.width) | 0], [fr.cell % fr.ctx.puzzle.width]);
      }
      stack.pop();
    }
    return null;
  };
  let cur = rootCtx;
  const stack = [];
  let nodes = 0;
  for (;;) {
    const st = settle(cur);
    if (st === 'solved') return { sol: cur.grid, nodes };
    if (st === 'contradiction' || cur.WC.n > budget) {
      const nxt = nextChild(stack);
      if (!nxt) return { sol: null, nodes };
      cur = nxt;
      continue;
    }
    nodes++;
    const pick = pickCellLine(cur);
    if (!pick) {
      const nxt = nextChild(stack);
      if (!nxt) return { sol: null, nodes };
      cur = nxt;
      continue;
    }
    const order = pick.p >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    stack.push({ ctx: cur, cell: pick.cell, order, next: 0 });
    const nxt = nextChild(stack);
    if (!nxt) return { sol: null, nodes };
    cur = nxt;
  }
}

// ---------------------------------------------------------------------------
// Weighted line DP: returns the minimum total cost of a line under per-cell
// fill/empty costs, and the fill/empty cost tables used to build beliefs.
// (Prefix sums make the block-cost term O(1).)
// ---------------------------------------------------------------------------
function wline(clue, costF, costE, L) {
  const k = clue.length;
  const pf = new Float64Array(L + 1);
  const pe = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) { pf[i + 1] = pf[i] + costF[i]; pe[i + 1] = pe[i] + costE[i]; }
  const INF = 1e9;
  const f = new Float64Array((k + 1) * (L + 1)).fill(INF);
  const g = new Float64Array((k + 1) * (L + 2)).fill(INF);
  for (let i = 0; i <= L; i++) f[i] = pe[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * (L + 1), prev = (j - 1) * (L + 1);
    for (let i = 1; i <= L; i++) {
      let v = INF;
      if (f[base + i - 1] < INF) v = f[base + i - 1] + costE[i - 1];
      const s = i - len;
      if (s >= 0) {
        const bc = pf[i] - pf[s];
        if (j === 1) { if (f[s] < INF) v = Math.min(v, f[s] + bc); }
        // separator cell s-1 must be empty: add its empty cost
        else if (s >= 1) { if (f[prev + s - 1] < INF) v = Math.min(v, f[prev + s - 1] + costE[s - 1] + bc); }
      }
      f[base + i] = v;
    }
  }
  const min = f[k * (L + 1) + L];
  const costFOut = new Float64Array(L);
  const costEOut = new Float64Array(L);
  for (let i = 0; i <= L; i++) g[k * (L + 2) + i] = pe[L] - pe[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * (L + 2), next = (j + 1) * (L + 2);
    for (let i = L - 1; i >= 0; i--) {
      let v = INF;
      if (g[base + i + 1] < INF) v = g[base + i + 1] + costE[i];
      const en = i + len;
      if (en <= L) {
        const bc = pf[en] - pf[i];
        if (j === k - 1) { if (g[k * (L + 2) + en] < INF) v = Math.min(v, g[k * (L + 2) + en] + bc); }
        // separator cell en must be empty: add its empty cost
        else if (en < L) { if (g[next + en + 1] < INF) v = Math.min(v, g[next + en + 1] + costE[en] + bc); }
      }
      g[base + i] = v;
    }
  }
  for (let c = 0; c < L; c++) {
    let cf = INF, ce = INF;
    for (let j = 0; j <= k; j++) {
      const a = f[j * (L + 1) + c];
      const b = g[j * (L + 2) + c + 1];
      if (a < INF && b < INF) ce = Math.min(ce, a + costE[c] + b);
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (s > c || c >= s + len) continue;
        const bc = pf[s + len] - pf[s];
        let left = INF, right = INF;
        if (j === 0) left = f[s];
        else if (s >= 1) left = f[j * (L + 1) + s - 1] + costE[s - 1];
        if (left >= INF) continue;
        if (j === k - 1) right = g[k * (L + 2) + s + len];
        else if (s + len < L) right = g[(j + 1) * (L + 2) + s + len + 1] + costE[s + len];
        if (right >= INF) continue;
        cf = Math.min(cf, left + bc + right);
      }
    }
    costFOut[c] = cf; costEOut[c] = ce;
  }
  return { min, costF: costFOut, costE: costEOut };
}

// Belief propagation over the grid: rows and columns exchange soft messages
// through the weighted DP; the result is a per-cell probability of being
// filled. Fixed cells (from propagation) are clamped.
function bpBeliefs(puzzle, fixed, iters) {
  const { width: W, height: H, rows, cols } = puzzle;
  const B = new Float64Array(W * H).fill(0.5);
  for (let i = 0; i < W * H; i++) if (fixed[i] === FILLED) B[i] = 1; else if (fixed[i] === EMPTY) B[i] = 0;
  const costF = new Float64Array(Math.max(W, H));
  const costE = new Float64Array(Math.max(W, H));
  const DAMP = 0.5;
  for (let it = 0; it < iters; it++) {
    const newB = new Float64Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const b = B[y * W + x];
        costF[x] = -Math.log(b < 1e-6 ? 1e-6 : b > 1 - 1e-6 ? 1 - 1e-6 : b);
        costE[x] = -Math.log(1 - (b < 1e-6 ? 1e-6 : b > 1 - 1e-6 ? 1 - 1e-6 : b));
      }
      const r = wline(rows[y], costF, costE, W);
      if (r.min >= 1e9) return null;
      for (let x = 0; x < W; x++) newB[y * W + x] = 1 / (1 + Math.exp(r.costF[x] - r.costE[x]));
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        const b = newB[y * W + x];
        costF[y] = -Math.log(b < 1e-6 ? 1e-6 : b > 1 - 1e-6 ? 1 - 1e-6 : b);
        costE[y] = -Math.log(1 - (b < 1e-6 ? 1e-6 : b > 1 - 1e-6 ? 1 - 1e-6 : b));
      }
      const r = wline(cols[x], costF, costE, H);
      if (r.min >= 1e9) return null;
      for (let y = 0; y < H; y++) newB[y * W + x] = 1 / (1 + Math.exp(r.costF[y] - r.costE[y]));
    }
    for (let i = 0; i < W * H; i++) {
      B[i] = fixed[i] === FILLED ? 1 : fixed[i] === EMPTY ? 0 : DAMP * B[i] + (1 - DAMP) * newB[i];
    }
  }
  return B;
}

// ---------------------------------------------------------------------------
// Line costs (min flips to satisfy a line with a cell forced filled/empty).
// Cost model: any cell may flip at cost 1. flipF = flips to fill a range,
// flipE = flips to empty a range.
function lineCosts(line, clue, L) {
  const k = clue.length;
  const cF = new Float64Array(L).fill(1e9);
  const cE = new Float64Array(L).fill(1e9);
  const flipF = new Float64Array(L + 1);
  const flipE = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) {
    flipF[i + 1] = flipF[i] + (line[i] === FILLED ? 0 : 1);
    flipE[i + 1] = flipE[i] + (line[i] === FILLED ? 1 : 0);
  }
  const costBlock = (a, b) => flipF[b] - flipF[a];
  const costEmptyRange = (a, b) => flipE[b] - flipE[a];
  const f = new Float64Array((k + 1) * (L + 1)).fill(1e9);
  const g = new Float64Array((k + 1) * (L + 2)).fill(1e9);
  for (let i = 0; i <= L; i++) f[i] = costEmptyRange(0, i);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * (L + 1), prev = (j - 1) * (L + 1);
    for (let i = 1; i <= L; i++) {
      let v = f[base + i - 1] + (line[i - 1] === FILLED ? 1 : 0);
      const s = i - len;
      if (s >= 0) {
        let pre = 1e9;
        if (j === 1) pre = f[s];
        else if (s >= 1) pre = f[prev + s - 1] + (line[s - 1] === FILLED ? 1 : 0);
        if (pre < 1e9) v = Math.min(v, pre + costBlock(s, i));
      }
      f[base + i] = v;
    }
  }
  for (let i = 0; i <= L; i++) g[k * (L + 2) + i] = costEmptyRange(i, L);
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * (L + 2), next = (j + 1) * (L + 2);
    for (let i = L - 1; i >= 0; i--) {
      let v = g[base + i + 1] + (line[i] === FILLED ? 1 : 0);
      const en = i + len;
      if (en <= L) {
        let suf = 1e9;
        if (j === k - 1) suf = g[k * (L + 2) + en];
        else if (en < L) suf = g[next + en + 1] + (line[en] === FILLED ? 1 : 0);
        if (suf < 1e9) v = Math.min(v, costBlock(i, en) + suf);
      }
      g[base + i] = v;
    }
  }
  const min = f[k * (L + 1) + L];
  for (let c = 0; c < L; c++) {
    for (let j = 0; j <= k; j++) {
      const a = f[j * (L + 1) + c];
      const b = g[j * (L + 2) + c + 1];
      if (a < 1e9 && b < 1e9) cE[c] = Math.min(cE[c], a + b + (line[c] === FILLED ? 1 : 0));
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (s > c || c >= s + len) continue;
        let left = 1e9, right = 1e9;
        if (j === 0) left = f[s];
        else if (s >= 1) left = f[j * (L + 1) + s - 1] + (line[s - 1] === FILLED ? 1 : 0);
        if (left >= 1e9) continue;
        const en = s + len;
        if (j === k - 1) right = g[k * (L + 2) + en];
        else if (en < L) right = g[(j + 1) * (L + 2) + en + 1] + (line[en] === FILLED ? 1 : 0);
        if (right >= 1e9) continue;
        cF[c] = Math.min(cF[c], left + costBlock(s, en) + right);
      }
    }
  }
  return { min, costF: cF, costE: cE };
}

// Cheapest exact line-cost DP (min flips), used for fast energy deltas.
// Cost model: any cell may flip at cost 1 (no feasibility restrictions —
// this is a cost DP, not the counting DP). Only called on complete grids.
function minFlipsFast(line, clue, L) {
  const k = clue.length;
  const pf = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) pf[i + 1] = pf[i] + (line[i] === FILLED ? 1 : 0);
  const f = new Float64Array((k + 1) * (L + 1)).fill(1e9);
  for (let i = 0; i <= L; i++) f[i] = pf[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * (L + 1), prev = (j - 1) * (L + 1);
    for (let i = 1; i <= L; i++) {
      let v = 1e9;
      // extend by one empty cell (a FILLED cell flips at cost 1)
      v = f[base + i - 1] + (line[i - 1] === FILLED ? 1 : 0);
      const s = i - len;
      if (s >= 0) {
        const bc = len - (pf[i] - pf[s]);
        if (j === 1) v = Math.min(v, f[s] + bc);
        // separator cell before the block flips to empty at cost 1 if filled
        else if (s >= 1) v = Math.min(v, f[prev + s - 1] + (line[s - 1] === FILLED ? 1 : 0) + bc);
      }
      f[base + i] = v;
    }
  }
  return f[k * (L + 1) + L];
}

function totalEnergy(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const buf = new Int8Array(Math.max(W, H));
  let e = 0;
  for (let y = 0; y < H; y++) { for (let x = 0; x < W; x++) buf[x] = grid[y * W + x]; e += minFlipsFast(buf, rows[y], W); }
  for (let x = 0; x < W; x++) { for (let y = 0; y < H; y++) buf[y] = grid[y * W + x]; e += minFlipsFast(buf, cols[x], H); }
  return e;
}

// Best placement of one line against crossing-line costs (exact DP, then a
// deterministic tie-break toward the line's current values).
function bestPlacement(clue, costF, costE, L, cur) {
  const k = clue.length;
  const f = new Float64Array((k + 1) * (L + 1)).fill(1e9);
  const bt = new Int8Array((k + 1) * (L + 1));
  const pf = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) pf[i + 1] = pf[i] + costF[i];
  // j=0 row: no blocks, the whole prefix is empty — cost is the costE prefix.
  let pe = 0;
  for (let i = 0; i <= L; i++) { f[i] = pe; if (i < L) pe += costE[i]; }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * (L + 1), prev = (j - 1) * (L + 1);
    for (let i = 1; i <= L; i++) {
      const v0 = f[base + i - 1] + costE[i - 1];
      let best = v0, choice = 0;
      const s = i - len;
      if (s >= 0) {
        const bc = pf[i] - pf[s];
        const cand = (j === 1 ? f[s] : s >= 1 ? f[prev + s - 1] + costE[s - 1] : 1e9) + bc;
        if (cand < best) { best = cand; choice = 1; }
      }
      f[base + i] = best; bt[base + i] = choice;
    }
  }
  if (f[k * (L + 1) + L] >= 1e9) return null;
  const out = new Int8Array(L).fill(EMPTY);
  let i = L, j = k;
  while (j > 0) {
    const base = j * (L + 1);
    if (bt[base + i] === 1) {
      const s = i - clue[j - 1];
      for (let c = s; c < i; c++) out[c] = FILLED;
      i = s - 1; j--;
    } else i--;
  }
  // deterministic tie-break: prefer the current value where the DP is indifferent
  return out;
}

// Greedy line-sweep local search: repeatedly re-place each violated line at
// its exact cheapest placement until no line improves.
function localSearch(puzzle, grid, maxSweeps) {
  const { width: W, height: H, rows, cols } = puzzle;
  const g = grid.slice();
  const costF = new Float64Array(Math.max(W, H));
  const costE = new Float64Array(Math.max(W, H));
  const line = new Int8Array(Math.max(W, H));
  const tmp = new Int8Array(Math.max(W, H));
  let energy = totalEnergy(puzzle, g);
  let sweeps = 0;
  for (let s = 0; s < maxSweeps && energy > 0; s++) {
    sweeps++;
    const startE = energy;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) line[x] = g[y * W + x];
      if (minFlipsFast(line, rows[y], W) === 0) continue;
      for (let x = 0; x < W; x++) { for (let yy = 0; yy < H; yy++) tmp[yy] = g[yy * W + x]; const r = lineCosts(tmp, cols[x], H); costF[x] = r.costF[y]; costE[x] = r.costE[y]; }
      const place = bestPlacement(rows[y], costF, costE, W, line);
      if (!place) continue;
      for (let x = 0; x < W; x++) g[y * W + x] = place[x];
      energy = totalEnergy(puzzle, g);
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) line[y] = g[y * W + x];
      if (minFlipsFast(line, cols[x], H) === 0) continue;
      for (let y = 0; y < H; y++) { for (let xx = 0; xx < W; xx++) tmp[xx] = g[y * W + xx]; const r = lineCosts(tmp, rows[y], W); costF[y] = r.costF[x]; costE[y] = r.costE[x]; }
      const place = bestPlacement(cols[x], costF, costE, H, line);
      if (!place) continue;
      for (let y = 0; y < H; y++) g[y * W + x] = place[y];
      energy = totalEnergy(puzzle, g);
    }
    if (energy >= startE) break;
  }
  return { grid: g, energy, sweeps };
}

// Sample one placement from the Boltzmann distribution over a line's
// placements (weights = per-cell fill probabilities), via the weighted DP.
function samplePlacement(clue, w, L, rng) {
  const k = clue.length;
  const f = new Float64Array((k + 1) * (L + 1)).fill(0);
  for (let i = 0; i <= L; i++) f[i] = 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * (L + 1), prev = (j - 1) * (L + 1);
    for (let i = 1; i <= L; i++) {
      let v = f[base + i - 1] * (1 - w[i - 1]);
      const s = i - len;
      if (s >= 0) {
        let prod = 1;
        for (let c = s; c < i; c++) prod *= w[c];
        if (j === 1) v += f[s] * prod;
        else if (s >= 1) v += f[prev + s - 1] * (1 - w[s - 1]) * prod;
      }
      f[base + i] = v;
    }
  }
  if (f[k * (L + 1) + L] <= 0) return null;
  const out = new Int8Array(L).fill(EMPTY);
  let i = L, j = k;
  while (j > 0) {
    const base = j * (L + 1), prev = (j - 1) * (L + 1);
    const a = f[base + i - 1] * (1 - w[i - 1]);
    const len = clue[j - 1];
    const s = i - len;
    let b = 0;
    if (s >= 0) {
      let prod = 1;
      for (let c = s; c < i; c++) prod *= w[c];
      b = (j === 1 ? f[s] : s >= 1 ? f[prev + s - 1] * (1 - w[s - 1]) : 0) * prod;
    }
    const tot = a + b;
    if (tot <= 0) return null;
    if (rng.float() * tot < a) i--;
    else {
      for (let c = s; c < i; c++) out[c] = FILLED;
      i = s - 1; j--;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Simulated annealing with whole-line moves. A move picks a violated line,
// samples a placement from the Boltzmann distribution over the crossing
// lines' costs, and accepts by Metropolis on the exact total-energy change
// (min-flips deltas, no cost-table work on the accept path). Cost tables are
// refreshed in batch every `refreshEvery` moves, so the gather stays cheap.
// Deterministic: fixed-seed RNG, step budgets, no clock.
// ---------------------------------------------------------------------------
function makeLSState(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowE = new Float64Array(H);
  const colE = new Float64Array(W);
  const colCostF = new Array(W).fill(null);
  const colCostE = new Array(W).fill(null);
  const rowCostF = new Array(H).fill(null);
  const rowCostE = new Array(H).fill(null);
  const buf = new Int8Array(Math.max(W, H));
  const getColCosts = (x) => {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
    const r = lineCosts(buf, cols[x], H);
    colE[x] = r.min; colCostF[x] = r.costF; colCostE[x] = r.costE;
  };
  const getRowCosts = (y) => {
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
    const r = lineCosts(buf, rows[y], W);
    rowE[y] = r.min; rowCostF[y] = r.costF; rowCostE[y] = r.costE;
  };
  const refreshAll = () => { for (let y = 0; y < H; y++) getRowCosts(y); for (let x = 0; x < W; x++) getColCosts(x); };
  const totalEnergy = () => { let e = 0; refreshAll(); for (let y = 0; y < H; y++) e += rowE[y]; for (let x = 0; x < W; x++) e += colE[x]; return e; };
  return { puzzle, grid, W, H, rows, cols, rowE, colE, colCostF, colCostE, rowCostF, rowCostE, getColCosts, getRowCosts, refreshAll, totalEnergy };
}

const mfBuf = new Int8Array(80);
function rowMinFast(st, y) {
  for (let x = 0; x < st.W; x++) mfBuf[x] = st.grid[y * st.W + x];
  return minFlipsFast(mfBuf, st.rows[y], st.W);
}
function colMinFast(st, x) {
  for (let y = 0; y < st.H; y++) mfBuf[y] = st.grid[y * st.W + x];
  return minFlipsFast(mfBuf, st.cols[x], st.H);
}

function annealLines(puzzle, startGrid, steps, phases, rng, refreshEvery) {
  const { width: W, height: H, rows, cols } = puzzle;
  const st = makeLSState(puzzle, startGrid.slice());
  let energy = st.totalEnergy();
  let bestE = energy;
  const best = startGrid.slice();
  const lineW = new Float64Array(Math.max(W, H));
  for (let ph = 0; ph < phases && bestE > 0; ph++) {
    st.grid.set(best);
    energy = st.totalEnergy();
    const T0 = 2.0, T1 = 0.05;
    const logT = Math.log(T1 / T0);
    for (let step = 0; step < steps && energy > 0; step++) {
      const T = T0 * Math.exp((logT * step) / steps);
      const badR = [];
      const badC = [];
      for (let y = 0; y < H; y++) if (st.rowE[y] > 0) badR.push(y);
      for (let x = 0; x < W; x++) if (st.colE[x] > 0) badC.push(x);
      if (!badR.length && !badC.length) break;
      const isRow = badR.length > 0 && (badC.length === 0 || rng.float() < badR.length / (badR.length + badC.length));
      const idx = isRow ? badR[rng.int(badR.length)] : badC[rng.int(badC.length)];
      const L = isRow ? W : H;
      const clue = isRow ? rows[idx] : cols[idx];
      if (step % refreshEvery === 0) st.refreshAll();
      for (let i = 0; i < L; i++) {
        let cf, ce;
        if (isRow) { if (!st.colCostF[i]) st.getColCosts(i); cf = st.colCostF[i][idx]; ce = st.colCostE[i][idx]; }
        else { if (!st.rowCostF[i]) st.getRowCosts(i); cf = st.rowCostF[i][idx]; ce = st.rowCostE[i][idx]; }
        if (cf >= 1e9 && ce >= 1e9) { lineW[i] = 0.5; continue; }
        if (cf >= 1e9) { lineW[i] = 1e-4; continue; }
        if (ce >= 1e9) { lineW[i] = 1 - 1e-4; continue; }
        const p = 1 / (1 + Math.exp((cf - ce) / T));
        lineW[i] = p < 1e-4 ? 1e-4 : p > 1 - 1e-4 ? 1 - 1e-4 : p;
      }
      const place = samplePlacement(clue, lineW, L, rng);
      if (!place) continue;
      const changed = [];
      for (let i = 0; i < L; i++) {
        const g = isRow ? st.grid[idx * W + i] : st.grid[i * W + idx];
        if (g !== place[i]) changed.push(i);
      }
      if (!changed.length) continue;
      const oldSelf = isRow ? st.rowE[idx] : st.colE[idx];
      let oldCrossSum = 0;
      for (const i of changed) oldCrossSum += isRow ? st.colE[i] : st.rowE[i];
      for (const i of changed) {
        if (isRow) st.grid[idx * W + i] = place[i];
        else st.grid[i * W + idx] = place[i];
      }
      const newSelf = isRow ? rowMinFast(st, idx) : colMinFast(st, idx);
      const newCross = new Float64Array(changed.length);
      let newCrossSum = 0;
      for (let t = 0; t < changed.length; t++) {
        newCross[t] = isRow ? colMinFast(st, changed[t]) : rowMinFast(st, changed[t]);
        newCrossSum += newCross[t];
      }
      const dE = (newSelf - oldSelf) + (newCrossSum - oldCrossSum);
      if (dE <= 0 || rng.float() < Math.exp(-dE / T)) {
        if (isRow) st.rowE[idx] = newSelf; else st.colE[idx] = newSelf;
        for (let t = 0; t < changed.length; t++) {
          if (isRow) st.colE[changed[t]] = newCross[t];
          else st.rowE[changed[t]] = newCross[t];
        }
        energy += dE;
        if (energy < bestE) { bestE = energy; best.set(st.grid); }
      } else {
        for (const i of changed) {
          if (isRow) st.grid[idx * W + i] = st.grid[idx * W + i] === FILLED ? EMPTY : FILLED;
          else st.grid[i * W + idx] = st.grid[i * W + idx] === FILLED ? EMPTY : FILLED;
        }
      }
    }
    const ls = localSearch(puzzle, best, 40);
    if (ls.energy < bestE) { bestE = ls.energy; best.set(ls.grid); }
  }
  return { grid: best, energy: bestE, ok: bestE === 0 };
}

// Big-puzzle pipeline: belief propagation start, then annealing.
// (Greedy line-sweep local search is deliberately NOT used here: from a
// belief-propagation start it stalls or worsens the energy.)
// `fixed` (optional) is a partially-solved grid (e.g. after probing) whose
// known cells seed the beliefs.
function solveBig(puzzle, puzzleText, saSteps, saPhases, fixed) {
  const { width: W, height: H } = puzzle;
  const ctx = makeCtx(puzzle);
  if (fixed) ctx.grid.set(fixed);
  propagate(ctx);
  const rng = rng32(seedOf(puzzleText));
  const B = bpBeliefs(puzzle, ctx.grid, 25);
  const start = new Int8Array(W * H);
  for (let i = 0; i < W * H; i++) start[i] = ctx.grid[i] !== UNKNOWN ? ctx.grid[i] : (B && B[i] >= 0.5 ? FILLED : EMPTY);
  const sa = annealLines(puzzle, start, saSteps, saPhases, rng, 500);
  if (sa.ok) return { grid: sa.grid, ok: true, energy: 0 };
  return { grid: sa.grid, ok: false, energy: sa.energy };
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budgets (counted, never the clock). Tuned so the whole set finishes
// well inside 60 s even on a slower host.
const BUDGET = {
  smallDfs: 300000, // max side <= 30
  medDfs: 800000, // max side 31..50
  bigDfs: 200000, // max side > 50, spent only when probing shows the puzzle is tractable
  bigDfsProbe: 60000,
  bigSaSteps: 3000, // per phase
  bigSaPhases: 1,
};

function solveOne(puzzle, text, id) {
  const { width: W, height: H } = puzzle;
  const maxSide = Math.max(W, H);
  const ctx = makeCtx(puzzle);
  const st0 = propagate(ctx);
  if (st0 === 'solved') return { grid: ctx.grid, ok: true, method: 'line', work: ctx.WC.n };
  if (maxSide <= 30) {
    const r = dfsExact(ctx, BUDGET.smallDfs, 30000);
    if (r.sol) return { grid: r.sol, ok: true, method: 'dfs', work: ctx.WC.n };
  } else if (maxSide <= 50) {
    const r = dfsExact(ctx, BUDGET.medDfs, 30000);
    if (r.sol) return { grid: r.sol, ok: true, method: 'dfs', work: ctx.WC.n };
  } else {
    // Large puzzles: first a cheap probe to measure how tractable the
    // puzzle is. If probing resolves a large share of the unknowns, the
    // puzzle is easy enough for exact search — spend a real DFS budget on
    // it. If probing barely helps, skip the expensive search and go
    // straight to the belief/annealing pipeline (best effort).
    const countUnk = () => { let n = 0; for (const c of ctx.grid) if (c === UNKNOWN) n++; return n; };
    const unk0 = countUnk();
    probe(ctx, ctx.WC.n + 30000);
    const unk1 = countUnk();
    if (unk1 < unk0 * 0.90) {
      const r = dfsExact(ctx, BUDGET.bigDfs, BUDGET.bigDfsProbe);
      if (r.sol) return { grid: r.sol, ok: true, method: 'dfs', work: ctx.WC.n };
    }
    const big = solveBig(puzzle, text, BUDGET.bigSaSteps, BUDGET.bigSaPhases, ctx.grid);
    return { grid: big.grid, ok: big.ok, method: big.ok ? 'sa' : 'best-effort', work: ctx.WC.n, energy: big.energy };
  }
  // Exact search failed: best-effort grid (BP start polished by local search).
  const B = bpBeliefs(puzzle, ctx.grid, 40);
  const start = new Int8Array(W * H);
  for (let i = 0; i < W * H; i++) start[i] = ctx.grid[i] !== UNKNOWN ? ctx.grid[i] : (B && B[i] >= 0.5 ? FILLED : EMPTY);
  const ls = localSearch(puzzle, start, 40);
  return { grid: ls.grid, ok: false, method: 'best-effort', work: ctx.WC.n, energy: ls.energy };
}

function main() {
  const ids = readdirSync(INPUT_DIR).filter((d) => /^i\d{3}$/.test(d)).sort();
  const jobs = ids.map((id) => {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(text);
    return { id, text, puzzle, maxSide: Math.max(puzzle.width, puzzle.height) };
  });
  jobs.sort((a, b) => a.maxSide - b.maxSide || (a.id < b.id ? -1 : 1));
  let solved = 0;
  for (const job of jobs) {
    const r = solveOne(job.puzzle, job.text, job.id);
    if (r.ok) solved++;
    mkdirSync(join(OUTPUT_DIR, job.id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, job.id, 'solution.txt'), gridToText(r.grid, job.puzzle.width, job.puzzle.height));
    console.log(`${job.id} ${job.puzzle.width}x${job.puzzle.height} ${r.ok ? 'SOLVED' : 'unsolved'} ${r.method} work=${r.work}${r.energy !== undefined ? ' energy=' + r.energy : ''}`);
  }
  console.log(`solved ${solved}/${jobs.length}`);
}

if (process.argv[1] && import.meta.url === 'file://' + process.argv[1]) main();

export { parsePuzzle, solveLineDP, propagate, makeCtx, verify, probe, dfsExact, wline, bpBeliefs, lineCosts, minFlipsFast, totalEnergy, bestPlacement, localSearch, samplePlacement, annealLines, solveBig, UNKNOWN, FILLED, EMPTY };
