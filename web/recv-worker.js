import { FrameDecoder } from '../core/decoder.js';
import { GpuBackend } from './gpu.js';

let dec = new FrameDecoder(), gpu = null, canvas = null, ctx = null;

self.onmessage = (e) => {
  const msg = e.data;
  if (msg.init) {
    dec = new FrameDecoder(msg.modes ? { modes: msg.modes } : {});
    let err = null;
    if (msg.gpu) { try { gpu = GpuBackend.create(); } catch (x) { err = String(x.message || x); gpu = null; } }
    self.postMessage({ ready: true, gpu: gpu ? gpu.name : null, err });
    return;
  }
  const { bitmap } = msg;
  const W = bitmap.displayWidth ?? bitmap.width, H = bitmap.displayHeight ?? bitmap.height; // VideoFrame or ImageBitmap
  const t = performance.now();
  let r;
  if (gpu) {
    gpu.upload(bitmap);
    bitmap.close();
    const grab = performance.now() - t;
    r = dec.decodeGpu(gpu);
    r.stats.grab = grab;
    if (r.stats.tm) r.stats.tm.upload = grab;
  } else {
    if (!canvas || canvas.width !== W || canvas.height !== H) {
      canvas = new OffscreenCanvas(W, H);
      ctx = canvas.getContext('2d', { willReadFrequently: true });
    }
    ctx.drawImage(bitmap, 0, 0);
    bitmap.close();
    const { data } = ctx.getImageData(0, 0, W, H);
    const grab = performance.now() - t;
    r = dec.decode(data, W, H);
    r.stats.grab = grab;
  }
  r.stats.W = W; r.stats.H = H; r.stats.total = performance.now() - t; r.stats.queued = msg.sent ? performance.timeOrigin + t - msg.sent : 0;
  self.postMessage({ packets: r.packets, stats: r.stats }, r.packets.map((p) => p.data.buffer));
};
