// Frame geometry for RECVD (format v2). Several frame sizes ("modes"); each mode is shown
// 1:1 on a screen of that resolution. Cell format is identical across modes.
export const VERSION = 2;
export const MAGIC = 0xc7;
export const PITCH = 9;          // cell pitch in frame px (8px symbol + 1px gap)
export const CELL = 8;
export const ANCHOR = 7;         // finder occupies 7x7 cells in each corner
export const FINDER_MOD = 7;     // finder module size (px); finder = 7 modules = 49px
export const ROWS_PER_STRIPE = 13;
export const NSYM = 24;          // RS parity bytes per codeword
export const HEADER = 16;

export const MODES = [
  { id: 1, W: 1920, H: 1080, name: '1920×1080 (16:9 FHD)' },
  { id: 2, W: 2560, H: 1080, name: '2560×1080 (21:9 UW-FHD)' },
  { id: 3, W: 2560, H: 1440, name: '2560×1440 (16:9 QHD)' },
];

// Symbol colors (dark pixels); background is white.
// Field test (S26 Ultra): green leaks into the camera's R/B channels, so bright green has weak
// shape contrast and dimmed green is hard to tell from black. Magenta (red + blue subpixels)
// keeps G dark for shape and gives a clean colour square: K (all channels track darkness),
// R (R flat), B (B flat), M (R and B flat).
export const COLORS = [
  [0, 0, 0],
  [255, 0, 0],
  [255, 0, 255],
  [0, 0, 255],
];

// 16 symbols = 8 Walsh (first-order Reed-Muller) masks x complement, on a 4x4
// grid of 2x2px blocks. Mask bits: 3=r1 2=r0 1=c1 0=c0 (block row/col bits).
// Row part in {0, r1, r1^r0} x col part in {0, c1, c1^c0}: avoids lone 2px stripes.
export const MASKS = [];
for (const rp of [0, 0b1000, 0b1100]) for (const cp of [0, 0b0010, 0b0011]) if (rp | cp) MASKS.push(rp | cp);

const parity = (x) => { x ^= x >> 2; x ^= x >> 1; return x & 1; };
// SIGNS[m*16 + i] = +1 if block i is dark for symbol (m, inv=0), else -1
export const SIGNS = new Int8Array(8 * 16);
for (let m = 0; m < 8; m++) for (let i = 0; i < 16; i++) {
  const br = i >> 2, bc = i & 3;
  const v = ((br >> 1) << 3) | ((br & 1) << 2) | ((bc >> 1) << 1) | (bc & 1);
  SIGNS[m * 16 + i] = parity(MASKS[m] & v) ? 1 : -1;
}
// 8x8 dark bitmap per symbol s = m*2 + inv
export const GLYPHS = [];
for (let s = 0; s < 16; s++) {
  const m = s >> 1, inv = s & 1;
  const g = new Uint8Array(64);
  for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) {
    const i = (y >> 1) * 4 + (x >> 1);
    g[y * 8 + x] = ((SIGNS[m * 16 + i] > 0 ? 1 : 0) ^ inv);
  }
  GLYPHS.push(g);
}
// marker pixel (px,py) in 0..16 is dark?
export const markerDark = (px, py) => { const d = Math.max(Math.abs(px - 8), Math.abs(py - 8)); return d >= 6 || d <= 2; };

const cache = new Map();
/** Geometry for a mode id (1..3). */
export function geometry(id) {
  if (cache.has(id)) return cache.get(id);
  const mode = MODES.find((m) => m.id === id);
  if (!mode) throw new Error('unknown mode ' + id);
  const W = mode.W, H = mode.H;
  const COLS = Math.floor((W - 24) / PITCH), ROWS = Math.floor((H - 24) / PITCH);
  const OX = Math.floor((W - COLS * PITCH) / 2), OY = Math.floor((H - ROWS * PITCH) / 2);
  const isAnchor = (c, r) => (c < ANCHOR || c >= COLS - ANCHOR) && (r < ANCHOR || r >= ROWS - ANCHOR);
  const fc = (cell) => cell * PITCH + 31.5;
  const FINDERS = [
    [OX + fc(0), OY + fc(0)],
    [OX + fc(COLS - ANCHOR), OY + fc(0)],
    [OX + fc(0), OY + fc(ROWS - ANCHOR)],
    [OX + fc(COLS - ANCHOR), OY + fc(ROWS - ANCHOR)],
  ];
  // Alignment markers (2x2 cells, 17x17px bullseye) on a lattice ~26 cols x ~23 rows apart;
  // corner nodes fall inside the finder anchors and are taken as zero-offset.
  const NJ = Math.round((COLS - 4) / 26) + 1, NI = Math.round((ROWS - 4) / 23) + 1;
  const MARK_C = Array.from({ length: NJ }, (_, j) => Math.round(1 + (j * (COLS - 4)) / (NJ - 1)));
  const MARK_R = Array.from({ length: NI }, (_, i) => Math.round(1 + (i * (ROWS - 4)) / (NI - 1)));
  const MARKERS = [];
  for (let i = 0; i < NI; i++) for (let j = 0; j < NJ; j++) {
    const c = MARK_C[j], r = MARK_R[i];
    MARKERS.push({ i, j, c, r, x: OX + c * PITCH + 8.5, y: OY + r * PITCH + 8.5, corner: isAnchor(c, r) });
  }
  const reserved = new Uint8Array(COLS * ROWS);
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) if (isAnchor(c, r)) reserved[r * COLS + c] = 1;
  for (const m of MARKERS) if (!m.corner) for (const [dc, dr] of [[0, 0], [1, 0], [0, 1], [1, 1]]) reserved[(m.r + dr) * COLS + m.c + dc] = 1;
  const isReserved = (c, r) => reserved[r * COLS + c] === 1;

  // rows split evenly so every stripe carries (almost) the same payload
  const NSTRIPES = Math.max(1, Math.round(ROWS / ROWS_PER_STRIPE));
  const STRIPES = [];
  for (let s = 0; s < NSTRIPES; s++) {
    const r0 = Math.floor((s * ROWS) / NSTRIPES), r1 = Math.floor(((s + 1) * ROWS) / NSTRIPES);
    const cells = [];
    for (let r = r0; r < r1; r++) for (let c = 0; c < COLS; c++) if (!isReserved(c, r)) cells.push(r * COLS + c);
    const n = cells.length;
    const shapeBytes = n >> 1, colorBytes = n >> 2;
    const T = shapeBytes + colorBytes;
    const m = Math.ceil(T / 255);
    const lens = [], dataLens = [];
    for (let j = 0; j < m; j++) { const L = Math.floor(T / m) + (j < T % m ? 1 : 0); lens.push(L); dataLens.push(L - NSYM); }
    const D = dataLens.reduce((a, b) => a + b, 0);
    STRIPES.push({ s, r0, r1, cells: Int32Array.from(cells), n, shapeBytes, colorBytes, T, m, lens, dataLens, D });
  }
  const PAYLOAD = Math.min(...STRIPES.map((g) => g.D)) - HEADER;
  const G = {
    id, name: mode.name, W, H, COLS, ROWS, OX, OY, FINDERS, NI, NJ, MARK_C, MARK_R, MARKERS,
    reserved, isAnchor, isReserved, NSTRIPES, STRIPES, PAYLOAD, BYTES_PER_FRAME: PAYLOAD * NSTRIPES,
    // finder spacing in finder-module units (used for mode auto-detection)
    spanW: (FINDERS[1][0] - FINDERS[0][0]) / FINDER_MOD,
    spanH: (FINDERS[2][1] - FINDERS[0][1]) / FINDER_MOD,
  };
  cache.set(id, G);
  return G;
}

/** Largest mode that a w x h (physical px) screen shows at an integer scale. */
export function bestModeFor(w, h) {
  let best = null;
  for (const m of MODES) {
    const f = Math.min(w / m.W, h / m.H);
    if (f < 1 || Math.abs(f - Math.round(f)) > 0.01) continue;
    if (!best || m.W * m.H > best.W * best.H) best = m;
  }
  return best || MODES[0];
}
