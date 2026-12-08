// Camera frame -> stripe data blocks.
// Two back-ends share the same pipeline:
//   CPU: rgba pixels in JS (drift-tracked cell search, marker search with neighbour prediction)
//   GPU: a backend object (see web/gpu.js) that returns min-downsampled image, marker NCC grids
//        and per-cell soft values computed in WebGL2 shaders.
import { MODES, geometry, SIGNS, PITCH, markerDark } from './layout.js';
import { minChannel, findCorners, findCornersDown, homography, pickMode } from './detect.js';
import { decodeStripe } from './codec.js';

const BOX = [-3, -1, 1, 3];
const NSEG = 3; // colour clustering segments across the width
export const CN = 9; // colour stats per cell: Σm Σm² Σr Σg Σb Σmr Σmg Σmb n

// marker template: 9x9 samples every 2px over the 17x17 bullseye (zero-mean)
export const MT = [];
{
  let sum = 0;
  for (let y = 0; y <= 16; y += 2) for (let x = 0; x <= 16; x += 2) { const t = markerDark(x, y) ? 1 : -1; MT.push([x - 8, y - 8, t]); sum += t; }
  const mean = sum / MT.length;
  for (const m of MT) m[2] -= mean;
}
export const MT_NORM = Math.sqrt(MT.reduce((a, m) => a + m[2] * m[2], 0));

// sub-pixel offset of a peak from three samples (a, b=peak, c)
const para = (a, b, c) => { const den = a - 2 * b + c; return den < 0 ? (0.5 * (a - c)) / den : 0; };

// 2D polynomial distortion model on normalised frame coords (-1..1): up to cubic (10 terms),
// reduced automatically when there are few points.
const TERMS = [(x, y) => 1, (x) => x, (x, y) => y, (x) => x * x, (x, y) => x * y, (x, y) => y * y,
  (x) => x * x * x, (x, y) => x * x * y, (x, y) => x * y * y, (x, y) => y * y * y];
function solve(A, b) {
  const n = b.length;
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]]; [b[c], b[p]] = [b[p], b[c]];
    if (Math.abs(A[c][c]) < 1e-9) return null;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = A[r][c] / A[c][c];
      for (let k = c; k < n; k++) A[r][k] -= f * A[c][k];
      b[r] -= f * b[c];
    }
  }
  return b.map((v, i) => v / A[i][i]);
}
export function polyFit(xy, vx, vy, w) {
  const nt = xy.length >= 16 ? 10 : xy.length >= 9 ? 6 : 3;
  for (let t = nt; t >= 1; t = t === 10 ? 6 : t === 6 ? 3 : 0) {
    const A = Array.from({ length: t }, () => new Array(t).fill(0)), bx = new Array(t).fill(0), by = new Array(t).fill(0);
    xy.forEach(([x, y], i) => {
      const f = TERMS.slice(0, t).map((T) => T(x, y));
      for (let a = 0; a < t; a++) { bx[a] += w[i] * f[a] * vx[i]; by[a] += w[i] * f[a] * vy[i]; for (let b = 0; b < t; b++) A[a][b] += w[i] * f[a] * f[b]; }
    });
    const cx = solve(A.map((r) => r.slice()), bx), cy = solve(A, by);
    if (cx && cy) return { t, cx, cy };
  }
  return { t: 0, cx: [], cy: [] };
}
export function polyEval(fit, x, y) {
  let ox = 0, oy = 0;
  for (let a = 0; a < fit.t; a++) { const f = TERMS[a](x, y); ox += fit.cx[a] * f; oy += fit.cy[a] * f; }
  return [ox, oy];
}
// bilinear interpolation of per-node values over the marker lattice
function bilinearNodes(G, ax, ay, x, y) {
  const mx = G.MARKERS, NI = G.NI, NJ = G.NJ;
  let j = 0; while (j < NJ - 2 && x > mx[j + 1].x) j++;
  let i = 0; while (i < NI - 2 && y > mx[(i + 1) * NJ].y) i++;
  const fx = Math.max(0, Math.min(1, (x - mx[j].x) / (mx[j + 1].x - mx[j].x)));
  const fy = Math.max(0, Math.min(1, (y - mx[i * NJ].y) / (mx[(i + 1) * NJ].y - mx[i * NJ].y)));
  const q00 = i * NJ + j, q01 = q00 + 1, q10 = q00 + NJ, q11 = q10 + 1;
  const L = (a) => (1 - fy) * ((1 - fx) * a[q00] + fx * a[q01]) + fy * ((1 - fx) * a[q10] + fx * a[q11]);
  return [L(ax), L(ay)];
}

function peakFromGrid(grid, R) {
  const S = 2 * R + 1;
  let best = -2, bx = 0, by = 0;
  for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
    const c = grid[(dy + R) * S + dx + R];
    if (c > best) { best = c; bx = dx; by = dy; }
  }
  const g = (dx, dy) => (Math.abs(dx) <= R && Math.abs(dy) <= R ? grid[(dy + R) * S + dx + R] : best);
  return { dx: bx - para(g(bx - 1, by), best, g(bx + 1, by)), dy: by - para(g(bx, by - 1), best, g(bx, by + 1)), score: best };
}

/** Camera-space centre and Jacobian of frame point (x, y) under homography h. */
export function mapPoint(h, x, y) {
  const w = h[6] * x + h[7] * y + 1;
  const u = (h[0] * x + h[1] * y + h[2]) / w, v = (h[3] * x + h[4] * y + h[5]) / w;
  return [u, v, (h[0] - u * h[6]) / w, (h[1] - u * h[7]) / w, (h[3] - v * h[6]) / w, (h[4] - v * h[7]) / w];
}

export class FrameDecoder {
  constructor(opts = {}) {
    this.geoms = (opts.modes ?? MODES.map((m) => m.id)).map(geometry);
    this.combine = opts.combine !== false;
    this.eraseTh = opts.eraseTh ?? 0.2;
    this.state = new Map();
    this.frameNo = 0;
    this.mn = null;
  }

  st(G) {
    let s = this.state.get(G.id);
    if (!s) {
      const N = G.COLS * G.ROWS;
      s = { driftX: new Float32Array(N), driftY: new Float32Array(N), stamp: new Int32Array(N), hist: new Map(), lastOk: new Map() };
      this.state.set(G.id, s);
    }
    return s;
  }

  /** CPU path: decode an RGBA frame. */
  decode(rgba, W, H) {
    const t0 = performance.now();
    if (!this.mn || this.mn.length !== W * H) this.mn = new Uint8Array(W * H);
    const mn = minChannel(rgba, W, H, this.mn);
    const found = findCorners(mn, W, H);
    return this.finish(found, t0, (G, h) => {
      this.locateMarkers(G, h, (m, u, v, J) => this.searchCpu(mn, W, H, u, v, J, 20), true);
      return (s) => this.softCpu(G, s, rgba, mn, W, H, h);
    });
  }

  /** GPU path: backend provides the heavy per-pixel work. */
  decodeGpu(gpu) {
    const t0 = performance.now();
    this.tm = {}; this.lap('start');
    const down = gpu.minDown(); this.lap('down');
    // search near the previous frame's corners first (cheap), full search as fallback
    let found = this.lastCorners ? findCornersDown(down.img, down.w, down.h, down.f, this.lastCorners) : null;
    if (!found || !pickMode(found, this.geoms)) found = findCornersDown(down.img, down.w, down.h, down.f);
    this.lastCorners = found && pickMode(found, this.geoms) ? found.pts : null;
    this.lap('corners');
    return this.finish(found, t0, (G, h) => {
      // Marker search: the distortion field barely changes between frames, so search a small
      // window around last frame's marker positions; a wide search (no prediction) only on the
      // first frame, after a mode change, or when the previous frame decoded poorly.
      const prev = this.markerPred && this.markerPred.G === G && !this.wideNext ? this.markerPred.off : null;
      const R = prev ? 6 : 30, S = 2 * R + 1;
      const grids = gpu.markerNcc(G, h, R, prev); this.lap('mark');
      this.locateMarkers(G, h, (m) => {
        const r = peakFromGrid(grids.subarray(m * S * S, (m + 1) * S * S), R);
        if (prev) { r.dx += prev[m * 2]; r.dy += prev[m * 2 + 1]; }
        return r;
      }, false); this.lap('locate');
      this.wideSearch = !prev;
      const soft = gpu.cells(G, h, this.coarse); this.lap('cells');
      return (s) => {
        const g = G.STRIPES[s], n = g.n;
        const corr = new Float32Array(n * 8), q = new Float32Array(n * 3);
        for (let k = 0; k < n; k++) {
          const gi = g.cells[k];
          corr.set(soft.corr.subarray(gi * 8, gi * 8 + 8), k * 8);
          q.set(soft.q.subarray(gi * 3, gi * 3 + 3), k * 3);
        }
        return { corr, q }; // GPU path delivers colour slopes directly
      };
    });
  }

  // per-stage timing (ms) of the current frame, reported in stats.tm
  lap(name) {
    const now = performance.now();
    if (name !== 'start' && this.tm) this.tm[name] = (this.tm[name] || 0) + now - this.tLap;
    this.tLap = now;
  }

  finish(found, t0, prepare) {
    this.frameNo++;
    const stats = { found: false, mode: 0, ok: 0, dup: 0, fail: 0, combined: 0, ms: 0, markers: 0 };
    const out = [];
    const G = found && pickMode(found, this.geoms);
    if (G) {
      const h = homography(G.FINDERS, found.pts);
      if (h) {
        stats.found = true; stats.mode = G.id;
        // camera px per screen px at the frame centre (needs ~1.4+ for reliable reads)
        const c = mapPoint(h, G.W / 2, G.H / 2);
        stats.scale = Math.sqrt(Math.abs(c[2] * c[5] - c[3] * c[4]));
        const softOf = prepare(G, h);
        stats.markers = this.markersFound;
        for (let s = 0; s < G.NSTRIPES; s++) {
          const soft = softOf(s); this.lap('gather');
          const r = this.decodeStripe(G, s, soft); this.lap('stripe');
          if (r.dup) stats.dup++;
          else if (r.data) { stats.ok++; if (r.combined) stats.combined++; out.push({ mode: G.id, s, data: r.data }); }
          else stats.fail++;
        }
      }
    }
    stats.ms = performance.now() - t0;
    // a poor frame (or no code found) forces a wide marker search next time
    this.wideNext = !stats.found || stats.fail > stats.ok + stats.dup || (stats.markers || 0) < (this.G ? this.G.MARKERS.length / 2 : 0);
    stats.wide = !!this.wideSearch;
    if (this.tm) { stats.tm = this.tm; this.tm = null; }
    return { packets: out, stats };
  }

  // NCC of the marker template centred at camera point (cu, cv)
  nccAtCpu(mn, W, H, cu, cv, J) {
    let sv = 0, svv = 0, st = 0;
    for (let k = 0; k < MT.length; k++) {
      const [ox, oy, t] = MT[k];
      const x = cu + J[0] * ox + J[1] * oy - 0.5, y = cv + J[2] * ox + J[3] * oy - 0.5;
      const xi = Math.floor(x), yi = Math.floor(y);
      let val = 255;
      if (xi >= 0 && yi >= 0 && xi < W - 1 && yi < H - 1) {
        const fx = x - xi, fy = y - yi, o = yi * W + xi;
        const a = mn[o], b = mn[o + 1], c = mn[o + W], d = mn[o + W + 1];
        val = a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy;
      }
      val = 255 - val;
      sv += val; svv += val * val; st += val * t;
    }
    const varv = svv - (sv * sv) / MT.length;
    return varv > 1 ? st / (Math.sqrt(varv) * MT_NORM) : 0;
  }

  /** CPU marker search: coarse (step 2) over +-R, then fine (step 1) + parabola. */
  searchCpu(mn, W, H, u, v, J, R) {
    let best = -2, bx = 0, by = 0;
    for (let dy = -R; dy <= R; dy += 2) for (let dx = -R; dx <= R; dx += 2) {
      const c = this.nccAtCpu(mn, W, H, u + dx, v + dy, J);
      if (c > best) { best = c; bx = dx; by = dy; }
    }
    const F = new Map();
    const f = (dx, dy) => { const k = dx * 1000 + dy; if (!F.has(k)) F.set(k, this.nccAtCpu(mn, W, H, u + dx, v + dy, J)); return F.get(k); };
    let cx = bx, cy = by;
    for (let it = 0; it < 3; it++) {
      let nb = f(cx, cy), nx = cx, ny = cy;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const c = f(cx + dx, cy + dy); if (c > nb) { nb = c; nx = cx + dx; ny = cy + dy; } }
      if (nx === cx && ny === cy) break;
      cx = nx; cy = ny;
    }
    const b0 = f(cx, cy);
    return { dx: cx - para(f(cx - 1, cy), b0, f(cx + 1, cy)), dy: cy - para(f(cx, cy - 1), b0, f(cx, cy + 1)), score: b0 };
  }

  // Locate the alignment markers, then build a smooth distortion field:
  // robust cubic polynomial fit (lens distortion, curved monitors) + bilinear marker residuals.
  // search(markerIndex, u, v, J) -> {dx, dy, score} relative to (u, v)
  locateMarkers(G, h, search, predict) {
    const { NI, NJ, MARKERS } = G;
    const offX = new Float32Array(NI * NJ), offY = new Float32Array(NI * NJ), ok = new Uint8Array(NI * NJ);
    const order = MARKERS.map((m, idx) => ({ m, idx, d: Math.min(m.i, NI - 1 - m.i) + Math.min(m.j, NJ - 1 - m.j) })).sort((a, b) => a.d - b.d);
    for (const { m, idx } of order) {
      if (m.corner) continue;
      let px = 0, py = 0, pn = 0;
      if (predict) for (const [di, dj] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
        const i = m.i + di, j = m.j + dj;
        if (i < 0 || j < 0 || i >= NI || j >= NJ) continue;
        const q = i * NJ + j;
        if (ok[q] || MARKERS[q].corner) { px += offX[q]; py += offY[q]; pn++; }
      }
      if (pn) { px /= pn; py /= pn; }
      const [u, v, ux, uy, vx, vy] = mapPoint(h, m.x, m.y);
      const r = search(idx, u + px, v + py, [ux, uy, vx, vy]);
      if (!r || r.score < 0.45) continue;
      offX[idx] = px + r.dx; offY[idx] = py + r.dy; ok[idx] = 1;
    }
    // robust polynomial fit through accepted markers + the four finder centres (zero offset)
    const pts = [];
    MARKERS.forEach((m, q) => { if (ok[q]) pts.push({ q, x: m.x, y: m.y, ox: offX[q], oy: offY[q], w: 1 }); });
    for (const [x, y] of G.FINDERS) pts.push({ q: -1, x, y, ox: 0, oy: 0, w: 4 });
    const nx = (x) => (2 * x) / G.W - 1, ny = (y) => (2 * y) / G.H - 1;
    let fit = null;
    for (let it = 0; it < 3; it++) {
      const use = pts.filter((p) => !p.out);
      fit = polyFit(use.map((p) => [nx(p.x), ny(p.y)]), use.map((p) => p.ox), use.map((p) => p.oy), use.map((p) => p.w));
      let rej = 0;
      for (const p of pts) {
        if (p.q < 0 || p.out) continue;
        const [fx, fy] = polyEval(fit, nx(p.x), ny(p.y));
        if (Math.hypot(p.ox - fx, p.oy - fy) > 4) { p.out = true; rej++; }
      }
      if (!rej) break;
    }
    // residuals at accepted nodes, zero elsewhere
    const resX = new Float32Array(NI * NJ), resY = new Float32Array(NI * NJ);
    let found = 0;
    for (const p of pts) {
      if (p.q < 0 || p.out) continue;
      const [fx, fy] = polyEval(fit, nx(p.x), ny(p.y));
      resX[p.q] = p.ox - fx; resY[p.q] = p.oy - fy; found++;
    }
    // coarse offset grid (one node per 4x4 cells; the field is smooth), then a dense
    // per-cell map by bilinear interpolation for the CPU path
    const gw = Math.ceil((G.COLS - 1) / 4) + 1, gh = Math.ceil((G.ROWS - 1) / 4) + 1;
    const gox = new Float32Array(gw * gh), goy = new Float32Array(gw * gh);
    for (let gy = 0; gy < gh; gy++) for (let gx = 0; gx < gw; gx++) {
      const x = G.OX + gx * 4 * PITCH + 4, y = G.OY + gy * 4 * PITCH + 4;
      const [fx, fy] = polyEval(fit, nx(x), ny(y));
      const [rx, ry] = bilinearNodes(G, resX, resY, x, y);
      gox[gy * gw + gx] = fx + rx; goy[gy * gw + gx] = fy + ry;
    }
    this.coarse = { gw, gh, ox: gox, oy: goy };
    // per-marker fitted offsets (field value at each marker): prediction for the next frame
    const mpred = new Float32Array(MARKERS.length * 2);
    MARKERS.forEach((m, q) => {
      const [fx, fy] = polyEval(fit, nx(m.x), ny(m.y));
      mpred[q * 2] = fx + resX[q]; mpred[q * 2 + 1] = fy + resY[q];
    });
    this.markerPred = { G, off: mpred };
    const N = G.COLS * G.ROWS;
    const cox = new Float32Array(N), coy = new Float32Array(N);
    for (let r = 0; r < G.ROWS; r++) {
      const gyf = r / 4, gy0 = Math.floor(gyf), gy1 = Math.min(gh - 1, gy0 + 1), fy = gyf - gy0;
      for (let c = 0; c < G.COLS; c++) {
        const gxf = c / 4, gx0 = Math.floor(gxf), gx1 = Math.min(gw - 1, gx0 + 1), fx = gxf - gx0;
        const L = (a) => (1 - fy) * ((1 - fx) * a[gy0 * gw + gx0] + fx * a[gy0 * gw + gx1]) + fy * ((1 - fx) * a[gy1 * gw + gx0] + fx * a[gy1 * gw + gx1]);
        cox[r * G.COLS + c] = L(gox); coy[r * G.COLS + c] = L(goy);
      }
    }
    this.cellOffX = cox; this.cellOffY = coy;
    this.markersFound = found; this.G = G;
  }

  softCpu(G, s, rgba, mn, W, H, h) {
    const g = G.STRIPES[s], n = g.n, COLS = G.COLS;
    const corr = new Float32Array(n * 8);
    const rgb = new Float32Array(n * CN); // colour regression sums (see below)
    const vals = new Float32Array(16), c8 = new Float32Array(8);
    const px = new Float32Array(16), py = new Float32Array(16);
    const { driftX, driftY, stamp } = this.st(G);
    const frameNo = this.frameNo;
    const [h0, h1, h2, h3, h4, h5, h6, h7] = h;

    const evalAt = (dx, dy) => {
      for (let i = 0; i < 16; i++) {
        const x = px[i] + dx - 0.5, y = py[i] + dy - 0.5;
        const xi = Math.floor(x), yi = Math.floor(y);
        if (xi < 0 || yi < 0 || xi >= W - 1 || yi >= H - 1) { vals[i] = 0; continue; }
        const fx = x - xi, fy = y - yi, o = yi * W + xi;
        const a = mn[o], b = mn[o + 1], c = mn[o + W], d = mn[o + W + 1];
        vals[i] = 255 - (a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy);
      }
      let b1 = 0, b2 = 0;
      for (let m = 0; m < 8; m++) {
        let acc = 0;
        const base = m * 16;
        for (let i = 0; i < 16; i++) acc += SIGNS[base + i] * vals[i];
        c8[m] = acc;
        const a = acc < 0 ? -acc : acc;
        if (a > b1) { b2 = b1; b1 = a; } else if (a > b2) b2 = a;
      }
      return b1 - b2;
    };

    for (let k = 0; k < n; k++) {
      const gi = g.cells[k];
      const col = gi % COLS, row = (gi / COLS) | 0;
      const cx = G.OX + col * PITCH + 4, cy = G.OY + row * PITCH + 4;
      const w = h6 * cx + h7 * cy + 1;
      const u = (h0 * cx + h1 * cy + h2) / w, v = (h3 * cx + h4 * cy + h5) / w;
      const ux = (h0 - u * h6) / w, uy = (h1 - u * h7) / w, vx = (h3 - v * h6) / w, vy = (h4 - v * h7) / w;
      const fx0 = this.cellOffX[gi], fy0 = this.cellOffY[gi];
      for (let i = 0; i < 16; i++) {
        const ox = BOX[i & 3], oy = BOX[i >> 2];
        px[i] = u + fx0 + ux * ox + uy * oy; py[i] = v + fy0 + vx * ox + vy * oy;
      }
      // residual drift prediction from already-decoded neighbours (left, up)
      let pdx = 0, pdy = 0, nn = 0;
      if (col > 0 && stamp[gi - 1] === frameNo) { pdx += driftX[gi - 1]; pdy += driftY[gi - 1]; nn++; }
      if (row > 0 && stamp[gi - COLS] === frameNo) { pdx += driftX[gi - COLS]; pdy += driftY[gi - COLS]; nn++; }
      if (nn) { pdx /= nn; pdy /= nn; }
      let bdx = pdx, bdy = pdy;
      let bm = evalAt(pdx, pdy);
      let top = 0; for (let m = 0; m < 8; m++) top = Math.max(top, Math.abs(c8[m]));
      corr.set(c8, k * 8);
      if (bm < 0.5 * top) {
        const stp = 0.7 * Math.sqrt(Math.abs(ux * vy - uy * vx));
        for (let sy = -1; sy <= 1; sy++) for (let sx = -1; sx <= 1; sx++) {
          if (!sx && !sy) continue;
          const dx = pdx + sx * stp, dy = pdy + sy * stp;
          const m = evalAt(dx, dy);
          if (m > bm) { bm = m; bdx = dx; bdy = dy; corr.set(c8, k * 8); }
        }
      }
      const lim = 2.5;
      driftX[gi] = Math.max(-lim, Math.min(lim, bdx));
      driftY[gi] = Math.max(-lim, Math.min(lim, bdy));
      stamp[gi] = frameNo;
      // colour statistics: regress each channel on min(R,G,B) over the 16 block centres.
      // Black pulls all channels down together; a red symbol leaves R flat, etc. The slopes
      // are independent of how much blur/flare reduced the contrast.
      const o9 = k * CN;
      for (let i = 0; i < 16; i++) {
        const x = px[i] + bdx - 0.5, y = py[i] + bdy - 0.5;
        const xi = Math.floor(x), yi = Math.floor(y);
        if (xi < 0 || yi < 0 || xi >= W - 1 || yi >= H - 1) continue;
        const fx = x - xi, fy = y - yi, o = (yi * W + xi) * 4, oW = o + W * 4;
        const w00 = (1 - fx) * (1 - fy), w01 = fx * (1 - fy), w10 = (1 - fx) * fy, w11 = fx * fy;
        const r = rgba[o] * w00 + rgba[o + 4] * w01 + rgba[oW] * w10 + rgba[oW + 4] * w11;
        const g = rgba[o + 1] * w00 + rgba[o + 5] * w01 + rgba[oW + 1] * w10 + rgba[oW + 5] * w11;
        const b = rgba[o + 2] * w00 + rgba[o + 6] * w01 + rgba[oW + 2] * w10 + rgba[oW + 6] * w11;
        const m = Math.min(r, g, b);
        rgb[o9] += m; rgb[o9 + 1] += m * m; rgb[o9 + 2] += r; rgb[o9 + 3] += g; rgb[o9 + 4] += b;
        rgb[o9 + 5] += m * r; rgb[o9 + 6] += m * g; rgb[o9 + 7] += m * b; rgb[o9 + 8] += 1;
      }
    }
    return { corr, rgb };
  }

  // seg: optional per-cell segment index (colour clustering runs per segment, since the
  // camera's colour response varies across the screen)
  hard(n, corr, rgb, seg = null, nseg = 1, qIn = null) {
    const sym = new Uint8Array(n), col = new Uint8Array(n);
    const sConf = new Float32Array(n), cConf = new Float32Array(n);
    const q = new Float32Array(n * 3);
    for (let k = 0; k < n; k++) {
      let b1 = -1, b2 = -1, mb = 0;
      for (let m = 0; m < 8; m++) {
        const a = Math.abs(corr[k * 8 + m]);
        if (a > b1) { b2 = b1; b1 = a; mb = m; } else if (a > b2) b2 = a;
      }
      sym[k] = mb * 2 + (corr[k * 8 + mb] < 0 ? 1 : 0);
      sConf[k] = (b1 - b2) / (b1 + 1e-3);
      // slope of each channel vs min channel: K ~ (1,1,1), R ~ (0,1,1), M ~ (0,1,0), B ~ (1,1,0)
      if (qIn) { q[k * 3] = qIn[k * 3]; q[k * 3 + 1] = qIn[k * 3 + 1]; q[k * 3 + 2] = qIn[k * 3 + 2]; continue; }
      const o = k * CN, N = rgb[o + 8] || 1;
      const vm = N * rgb[o + 1] - rgb[o] * rgb[o];
      for (let c = 0; c < 3; c++) q[k * 3 + c] = vm > 1 ? (N * rgb[o + 5 + c] - rgb[o] * rgb[o + 2 + c]) / vm : 1;
    }
    // k-means on the slope vectors per segment (absorbs camera colour cast, crosstalk, white
    // clipping, vignetting). Start points from field data: a colour's own channel(s) stay
    // ~0.35 (flat), black follows the darkness in all channels (~(1,1,0.85)).
    for (let sg = 0; sg < nseg; sg++) {
      const inSeg = (k) => !seg || seg[k] === sg;
      const proto = [[1, 1, 0.9], [0.35, 1, 0.9], [0.35, 1, 0.35], [1, 0.95, 0.35]];
      for (let it = 0; it < 6; it++) {
        const P = new Float64Array(12), cnt = new Float64Array(4);
        for (let k = 0; k < n; k++) {
          if (sConf[k] < 0.3 || !inSeg(k)) continue;
          let d1 = Infinity, c1 = 0;
          for (let c = 0; c < 4; c++) {
            const a = q[k * 3] - proto[c][0], b = q[k * 3 + 1] - proto[c][1], e = q[k * 3 + 2] - proto[c][2];
            const d = a * a + b * b + e * e;
            if (d < d1) { d1 = d; c1 = c; }
          }
          cnt[c1]++;
          for (let j = 0; j < 3; j++) P[c1 * 3 + j] += q[k * 3 + j];
        }
        let moved = 0;
        for (let c = 0; c < 4; c++) if (cnt[c] > 8) for (let j = 0; j < 3; j++) { const v = P[c * 3 + j] / cnt[c]; moved = Math.max(moved, Math.abs(v - proto[c][j])); proto[c][j] = v; }
        if (moved < 0.002) break;
      }
      for (let k = 0; k < n; k++) {
        if (!inSeg(k)) continue;
        let d1 = Infinity, d2 = Infinity, c1 = 0;
        for (let c = 0; c < 4; c++) {
          const a = q[k * 3] - proto[c][0], b = q[k * 3 + 1] - proto[c][1], e = q[k * 3 + 2] - proto[c][2];
          const d = a * a + b * b + e * e;
          if (d < d1) { d2 = d1; d1 = d; c1 = c; } else if (d < d2) d2 = d;
        }
        col[k] = c1;
        cConf[k] = (d2 - d1) / (d2 + d1 + 1e-6);
      }
    }
    return { sym, col, sConf, cConf };
  }

  segments(G, s) {
    const key = G.id * 100 + s;
    this.segCache ??= new Map();
    let seg = this.segCache.get(key);
    if (!seg) {
      const g = G.STRIPES[s];
      seg = new Uint8Array(g.n);
      for (let k = 0; k < g.n; k++) seg[k] = Math.min(NSEG - 1, Math.floor(((g.cells[k] % G.COLS) / G.COLS) * NSEG));
      this.segCache.set(key, seg);
    }
    return seg;
  }

  // soft: { corr, rgb } (CPU: colour regression sums) or { corr, q } (GPU: colour slopes)
  decodeStripe(G, s, { corr, rgb = null, q = null }) {
    const { hist, lastOk } = this.st(G);
    const n = G.STRIPES[s].n;
    const seg = this.segments(G, s);
    let hd = this.hard(n, corr, rgb, seg, NSEG, q);
    const agree = (a, b) => { let e = 0; for (let k = 0; k < n; k++) if (a[k] === b[k]) e++; return e / n; };
    const last = lastOk.get(s);
    if (last && agree(last, hd.sym) > 0.9) return { dup: true };
    let data = decodeStripe(G, s, hd.sym, hd.col, hd.sConf, hd.cConf, this.eraseTh);
    if (data) { lastOk.set(s, hd.sym); hist.delete(s); return { data }; }
    if (!this.combine) return {};
    // multi-frame combining: same display frame captured again -> add soft values
    const prev = hist.get(s);
    if (prev && agree(prev.sym, hd.sym) > 0.5 && !!prev.q === !!q) {
      for (let i = 0; i < corr.length; i++) prev.corr[i] += corr[i];
      if (q) for (let i = 0; i < q.length; i++) prev.q[i] += q[i]; // slopes: averaged below
      else for (let i = 0; i < rgb.length; i++) prev.rgb[i] += rgb[i]; // sums: additive
      prev.count++;
      const qAvg = q ? prev.q.map((v) => v / prev.count) : null;
      hd = this.hard(n, prev.corr, prev.rgb, seg, NSEG, qAvg);
      prev.sym = hd.sym;
      data = decodeStripe(G, s, hd.sym, hd.col, hd.sConf, hd.cConf, this.eraseTh);
      if (data) { lastOk.set(s, hd.sym); hist.delete(s); return { data, combined: true }; }
      if (prev.count >= 4) hist.delete(s);
      return {};
    }
    hist.set(s, { corr, rgb, q: q && Float32Array.from(q), sym: hd.sym, count: 1 });
    return {};
  }
}

