// Stripe <-> bytes <-> cells. All functions take a geometry G (see layout.geometry).
import { NSYM, HEADER, MAGIC, VERSION } from './layout.js';
import { rsEncode, rsDecode, rsIsClean } from './rs.js';
import { crc32, writeU32, readU32 } from './util.js';

const headerCrc = (b, P) => {
  const tmp = new Uint8Array(12 + P);
  tmp.set(b.subarray(0, 12)); tmp.set(b.subarray(HEADER, HEADER + P), 12);
  return crc32(tmp);
};

/** Build the D-byte data block of a stripe from a fountain packet. */
export function makeStripeData(G, s, fileId, totalLen, seq, payload) {
  const g = G.STRIPES[s];
  const b = new Uint8Array(g.D);
  b[0] = MAGIC; b[1] = (VERSION << 4) | G.id; b[2] = fileId >> 8; b[3] = fileId & 255;
  writeU32(b, 4, totalLen); writeU32(b, 8, seq);
  b.set(payload.subarray(0, G.PAYLOAD), HEADER);
  writeU32(b, 12, headerCrc(b, G.PAYLOAD));
  return b;
}

export function parseStripeData(G, b) {
  if (b[0] !== MAGIC || b[1] !== ((VERSION << 4) | G.id)) return null;
  if (headerCrc(b, G.PAYLOAD) !== readU32(b, 12)) return null;
  return { mode: G.id, fileId: (b[2] << 8) | b[3], totalLen: readU32(b, 4), seq: readU32(b, 8), payload: b.subarray(HEADER, HEADER + G.PAYLOAD) };
}

/** Encode stripe data into symbol/color grids (COLS*ROWS arrays). */
export function encodeStripe(G, s, data, symGrid, colGrid) {
  const g = G.STRIPES[s];
  const B = new Uint8Array(g.T);
  let off = 0;
  for (let j = 0; j < g.m; j++) {
    const cw = rsEncode(data.subarray(off, off + g.dataLens[j]), NSYM);
    off += g.dataLens[j];
    for (let i = 0; i < cw.length; i++) B[i * g.m + j] = cw[i];
  }
  for (let k = 0; k < g.n; k++) {
    const gi = g.cells[k];
    const sb = k >> 1;
    const sym = sb < g.shapeBytes ? (k & 1 ? B[sb] & 15 : B[sb] >> 4) : (k * 7) & 15;
    const cb = k >> 2;
    const col = cb < g.colorBytes ? (B[g.shapeBytes + cb] >> ((3 - (k & 3)) * 2)) & 3 : k & 3;
    symGrid[gi] = sym; colGrid[gi] = col;
  }
}

/**
 * Decode stripe from hard symbol/color decisions and confidences (per stripe cell index).
 * Low-confidence bytes are passed to RS as erasures. Returns D data bytes or null.
 */
export function decodeStripe(G, s, sym, col, sConf, cConf, eraseTh = 0.2) {
  const g = G.STRIPES[s];
  const B = new Uint8Array(g.T);
  const C = new Float32Array(g.T);
  for (let b = 0; b < g.shapeBytes; b++) {
    B[b] = (sym[2 * b] << 4) | sym[2 * b + 1];
    C[b] = Math.min(sConf[2 * b], sConf[2 * b + 1]);
  }
  for (let b = 0; b < g.colorBytes; b++) {
    const k = 4 * b;
    B[g.shapeBytes + b] = (col[k] << 6) | (col[k + 1] << 4) | (col[k + 2] << 2) | col[k + 3];
    C[g.shapeBytes + b] = Math.min(cConf[k], cConf[k + 1], cConf[k + 2], cConf[k + 3]);
  }
  const out = new Uint8Array(g.D);
  let off = 0;
  for (let j = 0; j < g.m; j++) {
    const L = g.lens[j];
    const cw = new Uint8Array(L), cf = new Float32Array(L);
    for (let i = 0; i < L; i++) { cw[i] = B[i * g.m + j]; cf[i] = C[i * g.m + j]; }
    if (rsIsClean(cw, NSYM)) { out.set(cw.subarray(0, L - NSYM), off); off += L - NSYM; continue; }
    const order = Array.from({ length: L }, (_, i) => i).sort((a, b) => cf[a] - cf[b]);
    const below = order.filter((i) => cf[i] < eraseTh);
    // never erase all parity: keep >= 6 symbols of redundancy as a check
    const cap = NSYM - 6;
    const tries = [below.slice(0, cap), [], order.slice(0, NSYM >> 1), below.slice(0, NSYM >> 1), order.slice(0, cap)];
    let dec = null;
    for (const er of tries) { dec = rsDecode(cw, NSYM, er); if (dec) break; }
    if (!dec) return null;
    out.set(dec, off);
    off += dec.length;
  }
  return out;
}

export function newGrids(G) {
  return { sym: new Uint8Array(G.COLS * G.ROWS), col: new Uint8Array(G.COLS * G.ROWS) };
}
