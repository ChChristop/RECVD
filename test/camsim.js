// Simple phone-camera simulator: perspective, lens distortion, optics/motion blur,
// colour crosstalk, white balance, noise, rolling-shutter tearing.
import { homography } from '../core/detect.js';
import { mulberry32 } from '../core/util.js';

export function makeCamera(p = {}, G = { W: 1920, H: 1080 }) {
  const FRAME_W = G.W, FRAME_H = G.H;
  const CW = p.width ?? 1920, CH = p.height ?? 1080;
  const scale = p.scale ?? 0.92, rot = ((p.rotDeg ?? 2) * Math.PI) / 180;
  const persp = p.persp ?? 0.03; // relative trapezoid
  const cx = CW / 2 + (p.shiftX ?? 0), cy = CH / 2 + (p.shiftY ?? 0);
  const fw = FRAME_W * scale / 2, fh = FRAME_H * scale / 2;
  const cs = Math.cos(rot), sn = Math.sin(rot);
  const R = (x, y) => [cx + x * cs - y * sn, cy + x * sn + y * cs];
  const dst = [R(-fw * (1 - persp), -fh), R(fw * (1 - persp), -fh), R(-fw, fh), R(fw, fh)];
  const src = [[0, 0], [FRAME_W, 0], [0, FRAME_H], [FRAME_W, FRAME_H]];
  const Hinv = homography(dst, src); // camera -> frame
  return { FW: FRAME_W, FH: FRAME_H, CW, CH, Hinv, k1: p.k1 ?? 0.02, blur: p.blur ?? 0.7, motion: p.motion ?? [0, 0], noise: p.noise ?? 4,
    gain: p.gain ?? [0.92, 0.95, 0.9], mix: p.mix ?? 0.08, seed: p.seed ?? 1 };
}

function sampleFrame(fr, FRAME_W, FRAME_H, x, y, out) {
  x -= 0.5; y -= 0.5;
  const xi = Math.floor(x), yi = Math.floor(y);
  if (xi < 0 || yi < 0 || xi >= FRAME_W - 1 || yi >= FRAME_H - 1) { out[0] = out[1] = out[2] = 25; return; }
  const fx = x - xi, fy = y - yi, o = (yi * FRAME_W + xi) * 4;
  for (let c = 0; c < 3; c++) {
    const a = fr[o + c], b = fr[o + 4 + c], d = fr[o + FRAME_W * 4 + c], e = fr[o + FRAME_W * 4 + 4 + c];
    out[c] = a + (b - a) * fx + (d - a) * fy + (a - b - d + e) * fx * fy;
  }
}

function blur1d(buf, W, H, sigma, horiz) {
  if (sigma <= 0.05) return;
  const r = Math.ceil(sigma * 3), k = [];
  let s = 0;
  for (let i = -r; i <= r; i++) { const v = Math.exp(-(i * i) / (2 * sigma * sigma)); k.push(v); s += v; }
  for (let i = 0; i < k.length; i++) k[i] /= s;
  const tmp = new Float32Array(horiz ? W : H);
  for (let c = 0; c < 3; c++) {
    for (let a = 0; a < (horiz ? H : W); a++) {
      const len = horiz ? W : H;
      for (let b = 0; b < len; b++) {
        let acc = 0;
        for (let i = -r; i <= r; i++) {
          const bb = Math.min(len - 1, Math.max(0, b + i));
          acc += k[i + r] * buf[(horiz ? a * W + bb : bb * W + a) * 3 + c];
        }
        tmp[b] = acc;
      }
      for (let b = 0; b < len; b++) buf[(horiz ? a * W + b : b * W + a) * 3 + c] = tmp[b];
    }
  }
}

/** Capture: frames = [frameA, frameB?]; tearRow: rows >= tearRow come from frameB. */
export function capture(cam, frameA, frameB = null, tearRow = -1) {
  const { CW, CH, Hinv, k1 } = cam;
  const buf = new Float32Array(CW * CH * 3);
  const px = [0, 0, 0];
  const [h0, h1, h2, h3, h4, h5, h6, h7] = Hinv;
  const rn = Math.hypot(CW / 2, CH / 2);
  for (let y = 0; y < CH; y++) {
    const fr = frameB && y >= tearRow ? frameB : frameA;
    for (let x = 0; x < CW; x++) {
      // barrel distortion: ideal (undistorted) point for this sensor pixel
      let xx = x + 0.5 - CW / 2, yy = y + 0.5 - CH / 2;
      const r2 = (xx * xx + yy * yy) / (rn * rn), f = 1 + k1 * r2;
      xx = xx * f + CW / 2; yy = yy * f + CH / 2;
      const w = h6 * xx + h7 * yy + 1;
      sampleFrame(fr, cam.FW, cam.FH, (h0 * xx + h1 * yy + h2) / w, (h3 * xx + h4 * yy + h5) / w, px);
      const o = (y * CW + x) * 3;
      buf[o] = px[0]; buf[o + 1] = px[1]; buf[o + 2] = px[2];
    }
  }
  blur1d(buf, CW, CH, Math.hypot(cam.blur, cam.motion[0]), true);
  blur1d(buf, CW, CH, Math.hypot(cam.blur, cam.motion[1]), false);
  const rnd = mulberry32(cam.seed++);
  const gauss = () => { const u = rnd() || 1e-9, v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
  const out = new Uint8ClampedArray(CW * CH * 4);
  const m = cam.mix, g = cam.gain;
  for (let i = 0, o = 0; i < CW * CH; i++, o += 4) {
    const r = buf[i * 3], gg = buf[i * 3 + 1], b = buf[i * 3 + 2];
    out[o] = g[0] * ((1 - 2 * m) * r + m * gg + m * b) + cam.noise * gauss();
    out[o + 1] = g[1] * (m * r + (1 - 2 * m) * gg + m * b) + cam.noise * gauss();
    out[o + 2] = g[2] * (m * r + m * gg + (1 - 2 * m) * b) + cam.noise * gauss();
    out[o + 3] = 255;
  }
  return { rgba: out, W: CW, H: CH };
}
