// End-to-end simulation: file -> frames -> simulated camera -> decoder -> fountain -> file.
import { FrameSource } from '../core/sender.js';
import { FrameDecoder } from '../core/decoder.js';
import { parseStripeData } from '../core/codec.js';
import { FountainDecoder } from '../core/fountain.js';
import { geometry } from '../core/layout.js';
import { makeCamera, capture } from './camsim.js';
import { mulberry32 } from '../core/util.js';

// blur/motion are in camera pixels
const K4 = { width: 3840, height: 2160 };
const SCEN = {
  tripod1080: { blur: 0.6, noise: 3, rotDeg: 1, persp: 0.02, k1: 0.01 },
  handheld1080: { blur: 0.9, noise: 5, rotDeg: 4, persp: 0.05, k1: 0.02, motion: [0.8, 0.5], scale: 0.9 },
  tripod4k: { ...K4, scale: 1.85, blur: 0.9, noise: 3, rotDeg: 1, persp: 0.02, k1: 0.01 },
  handheld4k: { ...K4, scale: 1.8, blur: 1.0, noise: 5, rotDeg: 4, persp: 0.05, k1: 0.02, motion: [1.6, 1.0] },
  // handheld with short exposure locked (~1/1000 s): little motion blur, a bit more noise
  steady4k: { ...K4, scale: 1.8, blur: 1.0, noise: 7, rotDeg: 4, persp: 0.05, k1: 0.02, motion: [0.5, 0.3] },
  shaky4k: { ...K4, scale: 1.7, blur: 1.2, noise: 7, rotDeg: 6, persp: 0.07, k1: 0.025, motion: [2.2, 1.4], mix: 0.12 },
};
const args = Object.fromEntries(process.argv.slice(2).map((a) => a.split('=')));
const names = args.scen ? args.scen.split(',') : Object.keys(SCEN);
const size = +(args.size ?? 200000);
const tearP = +(args.tear ?? 0.3); // probability a capture straddles two display frames
const maxFrames = +(args.max ?? 60);
const G = geometry(+(args.mode ?? 1));
const { PAYLOAD, BYTES_PER_FRAME, NSTRIPES } = G;

console.log(`mode ${G.name}: payload/stripe ${PAYLOAD} B, ${NSTRIPES} stripes, ${BYTES_PER_FRAME} B/frame raw`);
for (const name of names) {
  const rnd = mulberry32(9);
  const file = Uint8Array.from({ length: size }, () => (rnd() * 256) | 0);
  const src = new FrameSource(file, G.id, 0x4242);
  const cam = makeCamera({ ...SCEN[name], scale: (SCEN[name].scale ?? 0.92) * 1920 / G.W }, G);
  const dec = new FrameDecoder();
  let fd = null, frames = 0, caps = 0, ms = 0, okS = 0, failS = 0, comb = 0, notFound = 0;
  let prev = src.next().px.slice(); frames++;
  while (frames <= maxFrames) {
    const cur = src.next().px.slice(); frames++;
    // capture 1: clean shot of prev frame (or torn between prev and cur)
    const shots = [];
    if (rnd() < tearP) shots.push(capture(cam, prev, cur, Math.floor(rnd() * cam.CH)));
    else shots.push(capture(cam, prev));
    for (const sh of shots) {
      caps++;
      const r = dec.decode(sh.rgba, sh.W, sh.H);
      ms += r.stats.ms; okS += r.stats.ok; failS += r.stats.fail; comb += r.stats.combined;
      if (!r.stats.found) notFound++;
      for (const p of r.packets) {
        const h = parseStripeData(G, p.data);
        if (!h) continue;
        if (!fd) fd = new FountainDecoder(h.totalLen, PAYLOAD);
        fd.add(h.seq, h.payload);
      }
    }
    prev = cur;
    if (fd && fd.done) break;
  }
  const res = fd && fd.done ? fd.result() : null;
  const okFile = res && res.length === file.length && res.every((v, i) => v === file[i]);
  const shown = frames - 1;
  console.log(`[${name}] file ${size} B: ${okFile ? 'OK' : 'NOT DONE'} after ${shown} display frames; ` +
    `stripes ok ${okS} / fail ${failS} (combined ${comb}), finder miss ${notFound}/${caps}, ` +
    `decode ${(ms / caps).toFixed(0)} ms/frame; effective ${(size / shown / 1024).toFixed(1)} KB per display frame`);
}
