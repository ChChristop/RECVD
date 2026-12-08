// Finder-pattern detection and homography.

export function minChannel(rgba, W, H, out = new Uint8Array(W * H)) {
  for (let i = 0, o = 0; i < out.length; i++, o += 4) {
    const r = rgba[o], g = rgba[o + 1], b = rgba[o + 2];
    out[i] = r < g ? (r < b ? r : b) : (g < b ? g : b);
  }
  return out;
}

// Box-downsample by f (finder search runs at ~1000px width regardless of input size).
function downsample(img, W, H, f) {
  const w = Math.floor(W / f), h = Math.floor(H / f);
  const d = new Uint8Array(w * h);
  const rowAcc = new Uint32Array(w);
  const div = f * f;
  for (let y = 0; y < h; y++) {
    rowAcc.fill(0);
    for (let yy = 0; yy < f; yy++) {
      let o = (y * f + yy) * W;
      for (let x = 0; x < w; x++) { let s = 0; for (let k = 0; k < f; k++) s += img[o++]; rowAcc[x] += s; }
    }
    for (let x = 0; x < w; x++) d[y * w + x] = rowAcc[x] / div;
  }
  return { img: d, w, h };
}

// Local-mean threshold. wins: optional [x0,x1,y0,y1] regions; pixels outside stay 0 (light).
function binarize(img, w, h, r, wins = null) {
  const W1 = w + 1;
  const I = new Uint32Array(W1 * (h + 1));
  for (let y = 0; y < h; y++) {
    let row = 0;
    for (let x = 0; x < w; x++) { row += img[y * w + x]; I[(y + 1) * W1 + x + 1] = I[y * W1 + x + 1] + row; }
  }
  const bin = new Uint8Array(w * h);
  for (const [xa, xb, ya, yb] of wins || [[0, w, 0, h]]) for (let y = ya; y < yb; y++) {
    const y0 = Math.max(0, y - r), y1 = Math.min(h, y + r + 1);
    for (let x = xa; x < xb; x++) {
      const x0 = Math.max(0, x - r), x1 = Math.min(w, x + r + 1);
      const sum = I[y1 * W1 + x1] - I[y0 * W1 + x1] - I[y1 * W1 + x0] + I[y0 * W1 + x0];
      const mean = sum / ((x1 - x0) * (y1 - y0));
      bin[y * w + x] = img[y * w + x] < mean * 0.82 ? 1 : 0;
    }
  }
  return bin;
}

function ratioOk(c) {
  const t = c[0] + c[1] + c[2] + c[3] + c[4];
  if (t < 7) return false;
  const u = t / 7, v = u * 0.7;
  return Math.abs(c[0] - u) < v && Math.abs(c[1] - u) < v && Math.abs(c[2] - 3 * u) < 3 * v && Math.abs(c[3] - u) < v && Math.abs(c[4] - u) < v;
}

// Cross-check along a line through (x, y) in direction (ax, ay); returns {center, total} or null.
function cross(bin, w, h, x, y, ax, ay, max) {
  const B = (k) => { const xx = x + ax * k, yy = y + ay * k; return xx >= 0 && yy >= 0 && xx < w && yy < h ? bin[yy * w + xx] : -1; };
  const c = [0, 0, 0, 0, 0];
  let k = 0;
  while (B(k) === 1) { c[2]++; k--; }
  while (B(k) === 0 && c[1] <= max) { c[1]++; k--; }
  if (B(k) !== 1 || c[1] > max) return null;
  while (B(k) === 1 && c[0] <= max) { c[0]++; k--; }
  if (c[0] > max) return null;
  k = 1;
  while (B(k) === 1) { c[2]++; k++; }
  while (B(k) === 0 && c[3] <= max) { c[3]++; k++; }
  if (B(k) !== 1 || c[3] > max) return null;
  while (B(k) === 1 && c[4] <= max) { c[4]++; k++; }
  if (c[4] > max) return null;
  if (!ratioOk(c)) return null;
  const end = k; // first index after the last dark run
  return { center: end - c[4] - c[3] - c[2] / 2, total: c[0] + c[1] + c[2] + c[3] + c[4] };
}

export const downFactor = (W) => Math.max(1, Math.round(W / 1000));

/** Find the four finder centres (camera px, continuous coords) or null. */
export function findCorners(mn, W, H) {
  const f = downFactor(W);
  const { img, w, h } = downsample(mn, W, H, f);
  return findCornersDown(img, w, h, f);
}

/**
 * Same, on an image already min-channel-downsampled by factor f.
 * hint: previous corner positions (full-res px); if given, only windows around them are scanned.
 */
export function findCornersDown(img, w, h, f, hint = null) {
  let wins = null;
  if (hint) {
    const r = Math.max(40, Math.round(w * 0.08));
    wins = hint.map(([x, y]) => [Math.max(0, Math.round(x / f) - r), Math.min(w, Math.round(x / f) + r), Math.max(1, Math.round(y / f) - r), Math.min(h - 1, Math.round(y / f) + r)]);
  }
  const bin = binarize(img, w, h, Math.max(8, Math.round(w / 40)), wins);
  const clusters = [];
  const c = [0, 0, 0, 0, 0];
  for (let y = 1; y < h - 1; y += 2) { // every 2nd row: a finder spans ~15+ rows here
    // run-length scan (restricted to the hint windows that cover this row)
    let xs = 0, xe = w;
    if (wins) {
      const ws = wins.filter((q) => y >= q[2] && y < q[3]);
      if (!ws.length) continue;
      xs = Math.min(...ws.map((q) => q[0])); xe = Math.max(...ws.map((q) => q[1]));
    }
    let x = xs;
    const runs = [];
    while (x < xe) {
      const v = bin[y * w + x];
      let s = x;
      while (x < xe && bin[y * w + x] === v) x++;
      runs.push(v, s, x - s);
    }
    for (let i = 0; i + 14 < runs.length; i += 3) {
      if (runs[i] !== 1) continue;
      for (let j = 0; j < 5; j++) c[j] = runs[i + 3 * j + 2];
      if (!ratioOk(c)) continue;
      const total = c[0] + c[1] + c[2] + c[3] + c[4];
      const cx = Math.floor(runs[i + 6 + 1] + runs[i + 6 + 2] / 2);
      const v = cross(bin, w, h, cx, y, 0, 1, total);
      if (!v) continue;
      const cy = Math.floor(y + v.center);
      const hz = cross(bin, w, h, cx, cy, 1, 0, total * 1.5);
      if (!hz) continue;
      const fx = cx + hz.center, fy = y + v.center;
      const mod = (hz.total + v.total) / 14;
      let cl = clusters.find((q) => Math.abs(q.x - fx) < mod * 2.5 && Math.abs(q.y - fy) < mod * 2.5);
      if (cl) { cl.sx += fx; cl.sy += fy; cl.sm += mod; cl.n++; cl.x = cl.sx / cl.n; cl.y = cl.sy / cl.n; }
      else clusters.push({ x: fx, y: fy, sx: fx, sy: fy, sm: mod, n: 1 });
    }
  }
  let cand = clusters.filter((q) => q.n >= 2).map((q) => ({ x: q.x * f, y: q.y * f, mod: (q.sm / q.n) * f, n: q.n }));
  if (cand.length < 4) return null;
  const top = cand.slice().sort((a, b) => b.n - a.n).slice(0, 8).map((q) => q.mod).sort((a, b) => a - b);
  const med = top[top.length >> 1];
  cand = cand.filter((q) => q.mod > med * 0.6 && q.mod < med * 1.6);
  if (cand.length < 4) return null;
  const pick = (f) => cand.reduce((a, b) => (f(b) > f(a) ? b : a));
  const tl = pick((p) => -(p.x + p.y)), br = pick((p) => p.x + p.y);
  const tr = pick((p) => p.x - p.y), bl = pick((p) => p.y - p.x);
  const pts = [tl, tr, bl, br];
  if (new Set(pts).size < 4) return null;
  // finder spacing in module units -> identifies the frame mode
  const mod = (tl.mod + tr.mod + bl.mod + br.mod) / 4;
  const spanW = (Math.hypot(tr.x - tl.x, tr.y - tl.y) + Math.hypot(br.x - bl.x, br.y - bl.y)) / 2 / mod;
  const spanH = (Math.hypot(bl.x - tl.x, bl.y - tl.y) + Math.hypot(br.x - tr.x, br.y - tr.y)) / 2 / mod;
  return { pts: pts.map((p) => [p.x, p.y]), spanW, spanH };
}

/** Pick the mode whose finder spacing best matches; null if none is close. */
export function pickMode(found, geoms) {
  let best = null, bestErr = Infinity;
  for (const G of geoms) {
    const e = Math.abs(Math.log(found.spanW / G.spanW)) + Math.abs(Math.log(found.spanH / G.spanH));
    if (e < bestErr) { bestErr = e; best = G; }
  }
  return bestErr < 0.5 ? best : null;
}

/** Homography mapping src[i] -> dst[i] (4 points). Returns [h0..h7] (h8 = 1). */
export function homography(src, dst) {
  const A = [], b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i], [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
  }
  for (let c = 0; c < 8; c++) {
    let p = c;
    for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]]; [b[c], b[p]] = [b[p], b[c]];
    if (Math.abs(A[c][c]) < 1e-12) return null;
    for (let r = 0; r < 8; r++) {
      if (r === c) continue;
      const f = A[r][c] / A[c][c];
      if (!f) continue;
      for (let k = c; k < 8; k++) A[r][k] -= f * A[c][k];
      b[r] -= f * b[c];
    }
  }
  return Float64Array.from(b.map((v, i) => v / A[i][i]));
}

export function applyH(h, x, y) {
  const w = h[6] * x + h[7] * y + 1;
  return [(h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w];
}
