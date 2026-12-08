// Systematic LT fountain code: seq < K sends source block seq; seq >= K sends an
// XOR of a robust-soliton number of pseudo-random source blocks.
// Decoder: incremental peeling, with a GF(2) Gaussian-elimination fallback on
// the residual system when peeling stalls.
import { mulberry32 } from './util.js';

export const REPAIR_DEGREE = 40;

export function blockIndices(seq, K) {
  if (seq < K) return [seq];
  const rnd = mulberry32(Math.imul(seq, 0x9e3779b1) ^ Math.imul(K, 0x85ebca6b) ^ 0x5bd1e995);
  // Systematic phase already delivered most blocks, so repair packets must be
  // dense enough that their residual (over the still-missing blocks) is rarely
  // empty. Fixed moderate degree + Gaussian elimination gives low overhead.
  // A share of denser rows makes sure every missing block gets covered quickly
  // even when only a handful are missing (coupon-collector problem).
  const r = rnd();
  // Cap at K/2: a degree-K row is the same for every packet (all ones) and useless.
  let d = Math.min(Math.max(1, K >> 1), r < 0.5 ? REPAIR_DEGREE + Math.floor(rnd() * 8) : r < 0.75 ? 128 : 512);
  if (d * 2 > K) {
    const a = Array.from({ length: K }, (_, i) => i);
    for (let i = 0; i < d; i++) {
      const j = i + Math.floor(rnd() * (K - i));
      const t = a[i]; a[i] = a[j]; a[j] = t;
    }
    return a.slice(0, d);
  }
  const s = new Set();
  while (s.size < d) s.add(Math.floor(rnd() * K));
  return [...s];
}

function xorInto(dst, src) {
  const n = dst.length;
  if ((dst.byteOffset & 3) === 0 && (src.byteOffset & 3) === 0 && (n & 3) === 0) {
    const a = new Uint32Array(dst.buffer, dst.byteOffset, n >> 2);
    const b = new Uint32Array(src.buffer, src.byteOffset, n >> 2);
    for (let i = 0; i < a.length; i++) a[i] ^= b[i];
  } else {
    for (let i = 0; i < n; i++) dst[i] ^= src[i];
  }
}

export class FountainEncoder {
  constructor(data, P) {
    this.P = P;
    this.len = data.length;
    this.K = Math.max(1, Math.ceil(data.length / P));
    this.blocks = [];
    for (let i = 0; i < this.K; i++) {
      const b = new Uint8Array(P);
      b.set(data.subarray(i * P, Math.min(data.length, (i + 1) * P)));
      this.blocks.push(b);
    }
  }
  packet(seq) {
    const idx = blockIndices(seq, this.K);
    const out = new Uint8Array(this.P);
    for (const i of idx) xorInto(out, this.blocks[i]);
    return out;
  }
}

export class FountainDecoder {
  constructor(totalLen, P) {
    this.P = P;
    this.len = totalLen;
    this.K = Math.max(1, Math.ceil(totalLen / P));
    this.known = new Array(this.K).fill(null);
    this.nKnown = 0;
    this.byBlock = Array.from({ length: this.K }, () => []);
    this.pending = [];
    this.seen = new Set();
    this.unique = 0;
    this.lastSolve = 0;
  }
  get done() { return this.nKnown === this.K; }
  get progress() { return this.nKnown / this.K; }

  _resolve(b, data) {
    const stack = [[b, data]];
    while (stack.length) {
      const [blk, d] = stack.pop();
      if (this.known[blk]) continue;
      this.known[blk] = d;
      this.nKnown++;
      for (const p of this.byBlock[blk]) {
        if (!p.alive) continue;
        const at = p.idx.indexOf(blk);
        if (at < 0) continue;
        xorInto(p.data, d);
        p.idx.splice(at, 1);
        if (p.idx.length === 1) { p.alive = false; stack.push([p.idx[0], p.data]); }
        else if (p.idx.length === 0) p.alive = false;
      }
      this.byBlock[blk] = [];
    }
  }

  /** Returns true once the file is complete. */
  add(seq, payload) {
    if (this.done || this.seen.has(seq)) return this.done;
    this.seen.add(seq);
    this.unique++;
    const data = Uint8Array.from(payload.subarray(0, this.P));
    let idx = blockIndices(seq, this.K).filter((i) => {
      if (this.known[i]) { xorInto(data, this.known[i]); return false; }
      return true;
    });
    if (idx.length === 1) this._resolve(idx[0], data);
    else if (idx.length > 1) {
      const p = { idx, data, alive: true };
      this.pending.push(p);
      for (const i of idx) this.byBlock[i].push(p);
    }
    if (!this.done && this.unique >= this.K && this.unique - this.lastSolve >= Math.max(1, Math.ceil(this.K * 0.01))) {
      this.lastSolve = this.unique;
      this._gauss();
    }
    return this.done;
  }

  _gauss() {
    this.pending = this.pending.filter((p) => p.alive);
    const unknown = [];
    const col = new Map();
    for (let i = 0; i < this.K; i++) if (!this.known[i]) { col.set(i, unknown.length); unknown.push(i); }
    const u = unknown.length;
    if (u === 0 || this.pending.length < u) return;
    const W = (u + 31) >>> 5;
    const rows = this.pending.map((p) => {
      const bits = new Uint32Array(W);
      for (const i of p.idx) { const c = col.get(i); if (c !== undefined) bits[c >>> 5] ^= 1 << (c & 31); }
      return { bits, data: Uint8Array.from(p.data) };
    });
    let r = 0;
    for (let c = 0; c < u; c++) {
      const w = c >>> 5, m = 1 << (c & 31);
      let piv = -1;
      for (let i = r; i < rows.length; i++) if (rows[i].bits[w] & m) { piv = i; break; }
      if (piv < 0) return; // rank deficient: wait for more packets
      [rows[r], rows[piv]] = [rows[piv], rows[r]];
      const pr = rows[r];
      for (let i = 0; i < rows.length; i++) {
        if (i !== r && rows[i].bits[w] & m) {
          const b = rows[i].bits;
          for (let k = 0; k < W; k++) b[k] ^= pr.bits[k];
          xorInto(rows[i].data, pr.data);
        }
      }
      r++;
    }
    for (let c = 0; c < u; c++) this._resolve(unknown[c], rows[c].data);
  }

  result() {
    if (!this.done) return null;
    const out = new Uint8Array(this.len);
    for (let i = 0; i < this.K; i++) {
      const start = i * this.P;
      out.set(this.known[i].subarray(0, Math.min(this.P, this.len - start)), start);
    }
    return out;
  }
}
