// WebGL2 back-end for FrameDecoder.decodeGpu(): the per-pixel work runs in shaders,
// the CPU only does finder search on a small image, RS and fountain decoding.
//   pass A  min(R,G,B) + box downsample  -> finder search on CPU
//   pass B  marker NCC search grid       -> distortion field on CPU
//   pass C  per-cell 8 Walsh correlations over a 5x5 sub-pixel search + colour sums
import { SIGNS, PITCH, markerDark } from '../core/layout.js';
import { downFactor } from '../core/detect.js';
import { mapPoint } from '../core/decoder.js';

const VS = `#version 300 es
void main() { vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }`;

const HEAD = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform sampler2D src; uniform vec2 size;
float darkAt(vec2 p) {            // 255 - min(R,G,B), bilinear; 0 (white) outside the image
  if (p.x < 0.5 || p.y < 0.5 || p.x > size.x - 0.5 || p.y > size.y - 0.5) return 0.0;
  vec3 c = texture(src, p / size).rgb * 255.0;
  return 255.0 - min(c.r, min(c.g, c.b));
}
`;

// Read-back is the expensive part on phones (float readPixels ~33 MB/s on an S26 Ultra),
// so every pass writes compact RGBA8 output.
const FS_DOWN = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform sampler2D src; uniform int F;
out vec4 o;
float px(int i) {                      // downsampled pixel i of this texel's group of 4
  ivec2 b = ivec2(int(gl_FragCoord.x) * 4 + i, int(gl_FragCoord.y)) * F;
  float s = 0.0;
  for (int y = 0; y < F; y++) for (int x = 0; x < F; x++) {
    vec3 c = texelFetch(src, b + ivec2(x, y), 0).rgb;
    s += min(c.r, min(c.g, c.b));
  }
  return s / float(F * F);
}
void main() { o = vec4(px(0), px(1), px(2), px(3)); }`;

const FS_MARK = HEAD + `
uniform sampler2D mp; uniform int R; uniform float tmean, tnorm;
out vec4 o;
float ncc(int m, vec2 d) {
  vec4 a = texelFetch(mp, ivec2(m, 0), 0), b = texelFetch(mp, ivec2(m, 1), 0);
  float sv = 0.0, svv = 0.0, st = 0.0;
  for (int iy = 0; iy < 9; iy++) for (int ix = 0; ix < 9; ix++) {
    float ox = float(ix * 2 - 8), oy = float(iy * 2 - 8);
    int dd = max(abs(ix * 2 - 8), abs(iy * 2 - 8));
    float t = (dd >= 6 || dd <= 2 ? 1.0 : -1.0) - tmean;
    float v = darkAt(vec2(a.x + d.x + a.z * ox + a.w * oy, a.y + d.y + b.x * ox + b.y * oy));
    sv += v; svv += v * v; st += v * t;
  }
  float varv = svv - sv * sv / 81.0;
  return varv > 1.0 ? st / (sqrt(varv) * tnorm) : 0.0;
}
void main() {
  int S = 2 * R + 1, SW = (S + 3) / 4;
  int x = int(gl_FragCoord.x), y = int(gl_FragCoord.y);
  int m = x / SW, dx0 = (x - m * SW) * 4 - R;
  vec4 r;
  for (int i = 0; i < 4; i++) r[i] = dx0 + i <= R ? ncc(m, vec2(float(dx0 + i), float(y - R))) : -1.0;
  o = r * 0.5 + 0.5;                    // [-1,1] -> [0,1] (8-bit)
}`;

// sign table: for mask m, row r of the 4x4 block grid -> vec4 of +-1 (dark = +1)
const SG = [];
for (let m = 0; m < 8; m++) for (let r = 0; r < 4; r++) SG.push(`vec4(${[0, 1, 2, 3].map((c) => SIGNS[m * 16 + r * 4 + c].toFixed(1)).join(',')})`);
// per block row r: rowVec * MA[r] gives masks 0-3, rowVec * MB[r] masks 4-7 (columns = sign rows).
// Plain mat4 constants instead of indexed arrays: arrays spill out of registers on mobile GPUs.
const MAT = (r, m0) => `mat4(${[0, 1, 2, 3].map((m) => SG[(m0 + m) * 4 + r]).join(',')})`;

const FS_CELL = HEAD + `
uniform float H[8]; uniform vec2 org;
uniform sampler2D off;   // coarse distortion offsets (camera px), one texel per 4x4 cells
uniform vec2 offSize;
layout(location = 0) out vec4 o0; layout(location = 1) out vec4 o1; layout(location = 2) out vec4 o2;
const mat4 MA0 = ${MAT(0, 0)}, MA1 = ${MAT(1, 0)}, MA2 = ${MAT(2, 0)}, MA3 = ${MAT(3, 0)};
const mat4 MB0 = ${MAT(0, 4)}, MB1 = ${MAT(1, 4)}, MB2 = ${MAT(2, 4)}, MB3 = ${MAT(3, 4)};
float dk(vec2 p) { vec3 c = texture(src, p / size).rgb; return 255.0 - 255.0 * min(c.r, min(c.g, c.b)); }
vec4 rowv(vec2 q, vec2 ex) { return vec4(dk(q - 3.0 * ex), dk(q - ex), dk(q + ex), dk(q + 3.0 * ex)); }
vec2 offsetAt(vec2 cell) {               // bilinear over the coarse grid
  vec2 g = cell / 4.0, g0 = floor(g), f = g - g0;
  ivec2 i0 = ivec2(g0), i1 = min(i0 + 1, ivec2(offSize) - 1);
  vec2 a = texelFetch(off, i0, 0).xy, b = texelFetch(off, ivec2(i1.x, i0.y), 0).xy;
  vec2 c = texelFetch(off, ivec2(i0.x, i1.y), 0).xy, d = texelFetch(off, i1, 0).xy;
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
void main() {
  vec2 cell = floor(gl_FragCoord.xy);
  float cx = org.x + cell.x * ${PITCH.toFixed(1)} + 4.0;
  float cy = org.y + cell.y * ${PITCH.toFixed(1)} + 4.0;
  float w = H[6] * cx + H[7] * cy + 1.0;
  float u = (H[0] * cx + H[1] * cy + H[2]) / w, v = (H[3] * cx + H[4] * cy + H[5]) / w;
  vec2 ex = vec2((H[0] - u * H[6]) / w, (H[3] - v * H[6]) / w);
  vec2 ey = vec2((H[1] - u * H[7]) / w, (H[4] - v * H[7]) / w);
  vec2 base = vec2(u, v) + offsetAt(cell);
  // 3x3 search within +-0.3 frame px of the predicted position (the distortion field is
  // accurate; a wider window lets a cell lock onto a pattern shifted by one 2px block)
  float stp = 0.3 * sqrt(abs(ex.x * ey.y - ey.x * ex.y));
  float bestM = -1.0; vec2 bestP = base; vec4 bc0 = vec4(0.0), bc1 = vec4(0.0);
  for (int sy = -1; sy <= 1; sy++) for (int sx = -1; sx <= 1; sx++) {
    vec2 p0 = base + vec2(float(sx), float(sy)) * stp;
    vec4 r0 = rowv(p0 - 3.0 * ey, ex), r1 = rowv(p0 - ey, ex), r2 = rowv(p0 + ey, ex), r3 = rowv(p0 + 3.0 * ey, ex);
    vec4 cA = r0 * MA0 + r1 * MA1 + r2 * MA2 + r3 * MA3;
    vec4 cB = r0 * MB0 + r1 * MB1 + r2 * MB2 + r3 * MB3;
    vec4 aA = abs(cA), aB = abs(cB);
    float b1 = max(max(max(aA.x, aA.y), max(aA.z, aA.w)), max(max(aB.x, aB.y), max(aB.z, aB.w)));
    vec4 dA = aA * (1.0 - step(b1, aA)), dB = aB * (1.0 - step(b1, aB));   // drop the top value
    float b2 = max(max(max(dA.x, dA.y), max(dA.z, dA.w)), max(max(dB.x, dB.y), max(dB.z, dB.w)));
    float mg = (b1 - b2) * (1.0 - 0.05 * float(sx * sx + sy * sy)); // prefer the predicted spot
    if (mg > bestM) { bestM = mg; bestP = p0; bc0 = cA; bc1 = cB; }
  }
  // colour statistics: regress R,G,B on min(R,G,B) over the 16 block centres (see decoder.js)
  vec4 s1 = vec4(0.0), s2 = vec4(0.0);
  for (int b = 0; b < 16; b++) {
    float ox = float((b & 3) * 2 - 3), oy = float((b >> 2) * 2 - 3);
    vec3 c = texture(src, (bestP + ex * ox + ey * oy) / size).rgb * 255.0;
    float m = min(c.r, min(c.g, c.b));
    s1 += vec4(m, m * m, c.r, c.g); s2 += vec4(c.b, m * c.r, m * c.g, m * c.b);
  }
  // pack: correlations normalised by the cell's largest |c| (8-bit signed), colour as
  // regression slopes of R,G,B on min(R,G,B) (0..2 -> 8-bit), scale in alpha
  float mx = max(max(max(abs(bc0.x), abs(bc0.y)), max(abs(bc0.z), abs(bc0.w))), max(max(abs(bc1.x), abs(bc1.y)), max(abs(bc1.z), abs(bc1.w))));
  mx = max(mx, 1.0);
  float vm = 16.0 * s1.y - s1.x * s1.x;
  vec3 beta = vm > 1.0 ? (16.0 * s2.yzw - s1.x * vec3(s1.z, s1.w, s2.x)) / vm : vec3(1.0);
  o0 = bc0 / (2.0 * mx) + 0.5; o1 = bc1 / (2.0 * mx) + 0.5;
  o2 = vec4(clamp(beta * 0.5, 0.0, 1.0), clamp(mx / 4096.0, 0.0, 1.0));
}`;

// template constants for the marker NCC (same as decoder.js MT)
let tsum = 0; const tv = [];
for (let y = 0; y <= 16; y += 2) for (let x = 0; x <= 16; x += 2) { const t = markerDark(x, y) ? 1 : -1; tv.push(t); tsum += t; }
const TMEAN = tsum / tv.length;
const TNORM = Math.sqrt(tv.reduce((a, t) => a + (t - TMEAN) ** 2, 0));

export class GpuBackend {
  static create() {
    try {
      const canvas = new OffscreenCanvas(1, 1);
      const gl = canvas.getContext('webgl2', { antialias: false, depth: false, premultipliedAlpha: false });
      if (!gl || !gl.getExtension('EXT_color_buffer_float')) return null;
      return new GpuBackend(gl);
    } catch { return null; }
  }

  constructor(gl) {
    this.gl = gl;
    const prog = (fs) => {
      const p = gl.createProgram();
      for (const [type, src] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, fs]]) {
        const s = gl.createShader(type);
        gl.shaderSource(s, src); gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
        gl.attachShader(p, s);
      }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      return p;
    };
    this.pDown = prog(FS_DOWN); this.pMark = prog(FS_MARK); this.pCell = prog(FS_CELL);
    this.vao = gl.createVertexArray();
    this.src = this.tex(gl.LINEAR);
    this.fbo = gl.createFramebuffer();
    this.targets = new Map();
    this.name = gl.getParameter(gl.RENDERER);
    try { const d = gl.getExtension('WEBGL_debug_renderer_info'); if (d) this.name = gl.getParameter(d.UNMASKED_RENDERER_WEBGL); } catch {}
  }

  tex(filter) {
    const gl = this.gl, t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  /** Upload a camera frame (ImageBitmap / VideoFrame / canvas). */
  upload(image) {
    const gl = this.gl;
    gl.bindTexture(gl.TEXTURE_2D, this.src);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, image);
    this.W = image.displayWidth ?? image.width; this.H = image.displayHeight ?? image.height;
  }

  // float (or byte) render targets cached by key
  target(key, w, h, n, float) {
    const gl = this.gl;
    let t = this.targets.get(key);
    if (t && t.w === w && t.h === h) return t;
    t = { w, h, tex: [] };
    for (let i = 0; i < n; i++) {
      const x = this.tex(gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, float ? gl.RGBA32F : gl.RGBA8, w, h, 0, gl.RGBA, float ? gl.FLOAT : gl.UNSIGNED_BYTE, null);
      t.tex.push(x);
    }
    this.targets.set(key, t);
    return t;
  }

  run(prog, t, setup) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    // attach this pass's targets and detach leftovers: stale attachments of another size
    // would shrink the render area to their intersection
    for (let i = 0; i < 4; i++) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t.tex[i] ?? null, 0);
    gl.drawBuffers(t.tex.map((_, i) => gl.COLOR_ATTACHMENT0 + i));
    gl.viewport(0, 0, t.w, t.h);
    gl.useProgram(prog);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.src);
    gl.uniform1i(gl.getUniformLocation(prog, 'src'), 0);
    const sz = gl.getUniformLocation(prog, 'size'); if (sz) gl.uniform2f(sz, this.W, this.H);
    setup?.(gl, (n) => gl.getUniformLocation(prog, n));
    gl.bindVertexArray(this.vao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  read(t, i, float) {
    const gl = this.gl;
    gl.readBuffer(gl.COLOR_ATTACHMENT0 + i);
    const out = float ? new Float32Array(t.w * t.h * 4) : new Uint8Array(t.w * t.h * 4);
    gl.readPixels(0, 0, t.w, t.h, gl.RGBA, float ? gl.FLOAT : gl.UNSIGNED_BYTE, out);
    return out;
  }

  floatTex(data, w, h) {
    const gl = this.gl, t = this.tex(gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, w, h, 0, gl.RGBA, gl.FLOAT, data);
    return t;
  }

  minDown() {
    const f = downFactor(this.W);
    const w = Math.floor(this.W / f), h = Math.floor(this.H / f);
    const tw = Math.ceil(w / 4);
    const t = this.target('down', tw, h, 1, false);
    this.run(this.pDown, t, (gl, U) => gl.uniform1i(U('F'), f));
    const px = this.read(t, 0, false);
    const img = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) { const o = y * tw * 4; img.set(px.subarray(o, o + w), y * w); }
    return { img, w, h, f };
  }

  // pred: optional per-marker predicted offsets [ox, oy] (camera px) added to the homography
  markerNcc(G, h, R, pred = null) {
    const gl = this.gl, NM = G.MARKERS.length, S = 2 * R + 1;
    const mp = new Float32Array(NM * 2 * 4);
    G.MARKERS.forEach((m, i) => {
      const [u, v, ux, uy, vx, vy] = mapPoint(h, m.x, m.y);
      mp.set([u + (pred ? pred[i * 2] : 0), v + (pred ? pred[i * 2 + 1] : 0), ux, uy], i * 4); mp.set([vx, vy, 0, 0], (NM + i) * 4);
    });
    const mtex = this.floatTex(mp, NM, 2);
    const SW = (S + 3) >> 2;
    const t = this.target('mark', SW * NM, S, 1, false);
    this.run(this.pMark, t, (gl, U) => {
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, mtex); gl.uniform1i(U('mp'), 1);
      gl.uniform1i(U('R'), R); gl.uniform1f(U('tmean'), TMEAN); gl.uniform1f(U('tnorm'), TNORM);
    });
    const px = this.read(t, 0, false);
    gl.deleteTexture(mtex);
    // unpack to per-marker grids [m][dy][dx]
    const out = new Float32Array(NM * S * S);
    const rowBytes = SW * NM * 4;
    for (let m = 0; m < NM; m++) for (let y = 0; y < S; y++) {
      const src = y * rowBytes + m * SW * 4, dst = m * S * S + y * S;
      for (let dx = 0; dx < S; dx++) out[dst + dx] = px[src + dx] / 127.5 - 1;
    }
    return out;
  }

  cells(G, h, coarse) {
    const gl = this.gl, { COLS, ROWS } = G;
    const off = new Float32Array(coarse.gw * coarse.gh * 4);
    for (let q = 0; q < coarse.gw * coarse.gh; q++) { off[q * 4] = coarse.ox[q]; off[q * 4 + 1] = coarse.oy[q]; }
    const otex = this.floatTex(off, coarse.gw, coarse.gh);
    const t = this.target('cell' + G.id, COLS, ROWS, 3, false);
    this.run(this.pCell, t, (gl, U) => {
      gl.uniform1fv(U('H'), Float32Array.from(h.subarray(0, 8)));
      gl.uniform2f(U('org'), G.OX, G.OY);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, otex); gl.uniform1i(U('off'), 1);
      gl.uniform2f(U('offSize'), coarse.gw, coarse.gh);
    });
    const a = [0, 1, 2].map((i) => this.read(t, i, false));
    gl.deleteTexture(otex);
    const N = COLS * ROWS;
    const corr = new Float32Array(N * 8), q = new Float32Array(N * 3);
    const [A, B, C] = a;
    for (let k = 0; k < N; k++) {
      const o = k * 4, mx = (C[o + 3] / 255) * 4096, sc = (2 * mx) / 255;
      const c8 = k * 8;
      corr[c8] = (A[o] - 127.5) * sc; corr[c8 + 1] = (A[o + 1] - 127.5) * sc; corr[c8 + 2] = (A[o + 2] - 127.5) * sc; corr[c8 + 3] = (A[o + 3] - 127.5) * sc;
      corr[c8 + 4] = (B[o] - 127.5) * sc; corr[c8 + 5] = (B[o + 1] - 127.5) * sc; corr[c8 + 6] = (B[o + 2] - 127.5) * sc; corr[c8 + 7] = (B[o + 3] - 127.5) * sc;
      q[k * 3] = C[o] / 127.5; q[k * 3 + 1] = C[o + 1] / 127.5; q[k * 3 + 2] = C[o + 2] / 127.5;
    }
    return { corr, q };
  }
}
