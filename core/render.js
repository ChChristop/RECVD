import { PITCH, ANCHOR, FINDER_MOD, COLORS, GLYPHS, markerDark } from './layout.js';

function drawFinder(G, px, x0, y0) {
  for (let my = 0; my < 7; my++) for (let mx = 0; mx < 7; mx++) {
    const ring = Math.max(Math.abs(mx - 3), Math.abs(my - 3));
    if (ring === 2) continue; // light ring
    for (let y = 0; y < FINDER_MOD; y++) {
      let o = ((y0 + my * FINDER_MOD + y) * G.W + x0 + mx * FINDER_MOD) * 4;
      for (let x = 0; x < FINDER_MOD; x++, o += 4) { px[o] = px[o + 1] = px[o + 2] = 0; }
    }
  }
}

/** Render symbol/color grids into an RGBA buffer (G.W x G.H). */
export function renderFrame(G, px, symGrid, colGrid) {
  const { W, COLS, ROWS, OX, OY } = G;
  px.fill(255);
  const off = (ANCHOR * PITCH - 7 * FINDER_MOD) >> 1;
  for (const [c, r] of [[0, 0], [COLS - ANCHOR, 0], [0, ROWS - ANCHOR], [COLS - ANCHOR, ROWS - ANCHOR]]) {
    drawFinder(G, px, OX + c * PITCH + off, OY + r * PITCH + off);
  }
  for (const m of G.MARKERS) {
    if (m.corner) continue;
    const x0 = OX + m.c * PITCH, y0 = OY + m.r * PITCH;
    for (let y = 0; y < 17; y++) for (let x = 0; x < 17; x++) {
      if (!markerDark(x, y)) continue;
      const o = ((y0 + y) * W + x0 + x) * 4;
      px[o] = px[o + 1] = px[o + 2] = 0;
    }
  }
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    const gi = r * COLS + c;
    if (G.reserved[gi]) continue;
    const glyph = GLYPHS[symGrid[gi]];
    const [R, Gc, B] = COLORS[colGrid[gi]];
    const x0 = OX + c * PITCH, y0 = OY + r * PITCH;
    for (let y = 0; y < 8; y++) {
      let o = ((y0 + y) * W + x0) * 4;
      for (let x = 0; x < 8; x++, o += 4) {
        if (glyph[y * 8 + x]) { px[o] = R; px[o + 1] = Gc; px[o + 2] = B; }
      }
    }
  }
  return px;
}

export const newFrameBuffer = (G) => new Uint8ClampedArray(G.W * G.H * 4);
