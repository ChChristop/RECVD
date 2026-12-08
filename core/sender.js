import { geometry } from './layout.js';
import { FountainEncoder } from './fountain.js';
import { makeStripeData, encodeStripe, newGrids } from './codec.js';
import { renderFrame, newFrameBuffer } from './render.js';

/** Produces successive rendered frames for one file (container bytes). */
export class FrameSource {
  constructor(bytes, modeId = 1, fileId = (Math.random() * 65536) | 0) {
    this.G = geometry(modeId);
    this.fileId = fileId & 0xffff;
    this.len = bytes.length;
    this.enc = new FountainEncoder(bytes, this.G.PAYLOAD);
    this.seq = 0;
    this.grids = newGrids(this.G);
  }
  get K() { return this.enc.K; }
  /** Fill px (RGBA W x H) with the next frame; returns first seq used. */
  next(px = newFrameBuffer(this.G)) {
    const G = this.G, first = this.seq;
    for (let s = 0; s < G.NSTRIPES; s++) {
      const seq = this.seq++;
      const data = makeStripeData(G, s, this.fileId, this.len, seq, this.enc.packet(seq));
      encodeStripe(G, s, data, this.grids.sym, this.grids.col);
    }
    renderFrame(G, px, this.grids.sym, this.grids.col);
    return { px, first };
  }
}
