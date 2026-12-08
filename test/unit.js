import { rsEncode, rsDecode } from '../core/rs.js';
import { FountainEncoder, FountainDecoder } from '../core/fountain.js';
import { MODES, geometry } from '../core/layout.js';
import { makeStripeData, parseStripeData, encodeStripe, decodeStripe, newGrids } from '../core/codec.js';
import { pack, unpack } from '../core/container.js';
import { mulberry32 } from '../core/util.js';

let fails = 0;
const ok = (c, m) => { if (!c) { fails++; console.log('FAIL', m); } };
const rnd = mulberry32(42);
const rbytes = (n) => Uint8Array.from({ length: n }, () => (rnd() * 256) | 0);
const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);

// --- RS
{
  let good = 0, total = 0;
  for (let t = 0; t < 300; t++) {
    const k = 50 + ((rnd() * 180) | 0), nsym = 24;
    const msg = rbytes(k);
    const cw = rsEncode(msg, nsym);
    const n = cw.length;
    const nerase = (rnd() * 14) | 0;
    const nerr = (rnd() * ((nsym - nerase) / 2 + 1)) | 0;
    const pos = [...new Set(Array.from({ length: nerase + nerr }, () => (rnd() * n) | 0))];
    const bad = cw.slice();
    for (const p of pos) bad[p] ^= 1 + ((rnd() * 255) | 0);
    const er = pos.slice(0, Math.min(nerase, pos.length));
    const e = pos.length - er.length;
    if (2 * e + er.length > nsym) continue;
    total++;
    const d = rsDecode(bad, nsym, er);
    if (d && eq(d, msg)) good++;
  }
  ok(good === total, `RS correctable cases ${good}/${total}`);
  console.log(`RS: ${good}/${total} correctable cases decoded`);
}

// --- geometry + stripe round trip with corruption, every mode
for (const md of MODES) {
  const G = geometry(md.id);
  const { STRIPES, PAYLOAD, NSTRIPES } = G;
  console.log(`${G.name}: grid ${G.COLS}x${G.ROWS}, ${NSTRIPES} stripes, markers ${G.NI}x${G.NJ}, payload/stripe ${PAYLOAD} B, per frame ${G.BYTES_PER_FRAME} B`);
  const g = newGrids(G);
  let okc = 0;
  for (let s = 0; s < NSTRIPES; s++) {
    const data = makeStripeData(G, s, 0x1234, 999999, 77 + s, rbytes(PAYLOAD));
    encodeStripe(G, s, data, g.sym, g.col);
    const st = STRIPES[s];
    const sym = new Uint8Array(st.n), col = new Uint8Array(st.n);
    const sc = new Float32Array(st.n).fill(1), cc = new Float32Array(st.n).fill(1);
    for (let k = 0; k < st.n; k++) { sym[k] = g.sym[st.cells[k]]; col[k] = g.col[st.cells[k]]; }
    // 2% symbol errors flagged low-confidence, 0.5% silent colour errors
    for (let k = 0; k < st.n; k++) {
      const r = rnd();
      if (r < 0.02) { sym[k] ^= 1 + ((rnd() * 15) | 0); sc[k] = 0.05; }
      else if (r < 0.025) { col[k] ^= 1 + ((rnd() * 3) | 0); }
    }
    const out = decodeStripe(G, s, sym, col, sc, cc);
    const p = out && parseStripeData(G, out);
    if (p && p.seq === 77 + s && p.fileId === 0x1234) okc++;
  }
  ok(okc === NSTRIPES, `${G.name} stripe round trip ${okc}/${NSTRIPES}`);
  console.log(`  stripe codec with 2% erased + 0.5% silent errors: ${okc}/${NSTRIPES}`);
}

// --- fountain with various loss
for (const [size, loss] of [[500000, 0.3], [1000000, 0.05], [1000000, 0.15], [3000000, 0.3]]) {
  const data = rbytes(size);
  const t0 = performance.now();
  const P = geometry(1).PAYLOAD;
  const enc = new FountainEncoder(data, P);
  const dec = new FountainDecoder(data.length, P);
  let seq = 0, recv = 0;
  while (!dec.done && seq < enc.K * 5) {
    const s = seq++;
    if (rnd() < loss) continue;
    recv++;
    dec.add(s, enc.packet(s));
  }
  ok(dec.done && eq(dec.result(), data), 'fountain');
  console.log(`fountain ${size / 1e6}MB K=${enc.K} loss ${loss * 100}%: done=${dec.done}, received ${recv} (overhead ${((recv / enc.K - 1) * 100).toFixed(1)}%), ${(performance.now() - t0) | 0} ms`);
}

// --- container
{
  const data = new TextEncoder().encode('hello '.repeat(5000));
  const c = await pack('테스트.txt', data);
  const u = await unpack(c);
  ok(u.name === '테스트.txt' && eq(u.data, data), 'container');
  console.log(`container: ${data.length} -> ${c.length} bytes`);
}

console.log(fails ? `${fails} FAILED` : 'unit tests OK');
process.exitCode = fails ? 1 : 0;
