// Decoder cost breakdown (fixed per-frame work vs per-stripe work) for 1080p and 4K input.
import { FrameSource } from '../core/sender.js';
import { FrameDecoder } from '../core/decoder.js';
import { minChannel, findCorners, homography } from '../core/detect.js';
import { geometry } from '../core/layout.js';
import { pickMode } from '../core/detect.js';
import { decodeStripe } from '../core/codec.js';
import { makeCamera, capture } from './camsim.js';

const G = geometry(+(process.argv[2] ?? 1));
const { FINDERS, NSTRIPES } = G;
console.log(G.name);
const src = new FrameSource(Uint8Array.from({ length: 100000 }, (_, i) => (i * 131) & 255), G.id);
const fr = src.next().px.slice();
for (const [name, cam] of [['1080p', makeCamera({ scale: 0.92 * 1920 / G.W }, G)], ['4K', makeCamera({ width: 3840, height: 2160, scale: 1.85 * 1920 / G.W, blur: 0.9 }, G)]]) {
  const sh = capture(cam, fr);
  const dec = new FrameDecoder();
  const T = { min: 0, corners: 0, markers: 0, soft: 0, hard: 0, rs: 0 };
  const N = 5;
  for (let it = 0; it < N + 1; it++) {
    const w = it > 0; // first iteration = warm-up
    let t = performance.now();
    const mn = minChannel(sh.rgba, sh.W, sh.H);
    if (w) T.min += performance.now() - t; t = performance.now();
    const c = findCorners(mn, sh.W, sh.H);
    if (w) T.corners += performance.now() - t; t = performance.now();
    const h = homography(FINDERS, c.pts);
    dec.frameNo++;
    dec.locateMarkers(G, h, (m, u, v, J) => dec.searchCpu(mn, sh.W, sh.H, u, v, J, 20), true);
    if (w) T.markers += performance.now() - t;
    for (let s = 0; s < NSTRIPES; s++) {
      t = performance.now();
      const { corr, rgb } = dec.softCpu(G, s, sh.rgba, mn, sh.W, sh.H, h);
      if (w) T.soft += performance.now() - t; t = performance.now();
      const hd = dec.hard(G.STRIPES[s].n, corr, rgb);
      if (w) T.hard += performance.now() - t; t = performance.now();
      decodeStripe(G, s, hd.sym, hd.col, hd.sConf, hd.cConf);
      if (w) T.rs += performance.now() - t;
    }
  }
  const f = (v) => (v / N).toFixed(1).padStart(6);
  const fixed = (T.min + T.corners + T.markers) / N, per = (T.soft + T.hard + T.rs) / N / NSTRIPES;
  console.log(`${name}: minChannel ${f(T.min)} | finders ${f(T.corners)} | markers ${f(T.markers)} | soft ${f(T.soft)} | hard ${f(T.hard)} | RS ${f(T.rs)}  ms`);
  console.log(`   fixed ${fixed.toFixed(1)} ms/frame + ${per.toFixed(1)} ms/stripe -> total ${(fixed + per * NSTRIPES).toFixed(1)} ms (1 thread)`);
}
