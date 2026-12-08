// Reed-Solomon over GF(256), primitive poly 0x11d, fcr = 0, generator 2.
// Errors-and-erasures decoder (Berlekamp-Massey + Forney syndromes), after the
// classic "reedsolo" formulation.

const EXP = new Uint8Array(512);
const LOG = new Uint8Array(256);
{
  let x = 1;
  for (let i = 0; i < 255; i++) {
    EXP[i] = x; LOG[x] = i;
    x <<= 1; if (x & 0x100) x ^= 0x11d;
  }
  for (let i = 255; i < 512; i++) EXP[i] = EXP[i - 255];
}

const mul = (a, b) => (a === 0 || b === 0) ? 0 : EXP[LOG[a] + LOG[b]];
const div = (a, b) => (a === 0 ? 0 : EXP[(LOG[a] + 255 - LOG[b]) % 255]);
const pow2 = (n) => EXP[((n % 255) + 255) % 255];
const inv = (a) => EXP[255 - LOG[a]];

function pmul(p, q) {
  const r = new Array(p.length + q.length - 1).fill(0);
  for (let j = 0; j < q.length; j++) {
    if (!q[j]) continue;
    for (let i = 0; i < p.length; i++) r[i + j] ^= mul(p[i], q[j]);
  }
  return r;
}
function padd(p, q) {
  const n = Math.max(p.length, q.length);
  const r = new Array(n).fill(0);
  for (let i = 0; i < p.length; i++) r[i + n - p.length] = p[i];
  for (let i = 0; i < q.length; i++) r[i + n - q.length] ^= q[i];
  return r;
}
const pscale = (p, x) => p.map((c) => mul(c, x));
function peval(p, x) {
  let y = p[0];
  for (let i = 1; i < p.length; i++) y = mul(y, x) ^ p[i];
  return y;
}

const genCache = new Map();
function generator(nsym) {
  let g = genCache.get(nsym);
  if (!g) {
    g = [1];
    for (let i = 0; i < nsym; i++) g = pmul(g, [1, pow2(i)]);
    g = Uint8Array.from(g);
    genCache.set(nsym, g);
  }
  return g;
}

/** Systematic encode: returns msg || parity (length msg.length + nsym, max 255). */
export function rsEncode(msg, nsym) {
  const gen = generator(nsym);
  const out = new Uint8Array(msg.length + nsym);
  out.set(msg);
  for (let i = 0; i < msg.length; i++) {
    const coef = out[i];
    if (coef === 0) continue;
    const lc = LOG[coef];
    for (let j = 1; j < gen.length; j++) {
      const g = gen[j];
      if (g) out[i + j] ^= EXP[LOG[g] + lc];
    }
  }
  out.set(msg);
  return out;
}

function syndromes(msg, nsym) {
  const s = new Array(nsym + 1);
  s[0] = 0;
  for (let i = 0; i < nsym; i++) s[i + 1] = peval(msg, pow2(i));
  return s;
}

function forneySyndromes(synd, pos, n) {
  const f = synd.slice(1);
  for (const p of pos) {
    const x = pow2(n - 1 - p);
    for (let j = 0; j < f.length - 1; j++) f[j] = mul(f[j], x) ^ f[j + 1];
  }
  return f;
}

function findErrorLocator(synd, nsym, eraseCount) {
  let errLoc = [1];
  let oldLoc = [1];
  const shift = synd.length > nsym ? synd.length - nsym : 0;
  for (let i = 0; i < nsym - eraseCount; i++) {
    const K = i + shift;
    let delta = synd[K];
    for (let j = 1; j < errLoc.length; j++) delta ^= mul(errLoc[errLoc.length - (j + 1)], synd[K - j]);
    oldLoc = oldLoc.concat([0]);
    if (delta !== 0) {
      if (oldLoc.length > errLoc.length) {
        const newLoc = pscale(oldLoc, delta);
        oldLoc = pscale(errLoc, inv(delta));
        errLoc = newLoc;
      }
      errLoc = padd(errLoc, pscale(oldLoc, delta));
    }
  }
  while (errLoc.length && errLoc[0] === 0) errLoc.shift();
  const errs = errLoc.length - 1;
  if (errs * 2 + eraseCount > nsym) return null;
  return errLoc;
}

function findErrors(errLocRev, n) {
  const errs = errLocRev.length - 1;
  const pos = [];
  for (let i = 0; i < n; i++) if (peval(errLocRev, pow2(i)) === 0) pos.push(n - 1 - i);
  return pos.length === errs ? pos : null;
}

function correctErrata(msg, synd, errPos) {
  const n = msg.length;
  const coefPos = errPos.map((p) => n - 1 - p);
  let eLoc = [1];
  for (const c of coefPos) eLoc = pmul(eLoc, padd([1], [pow2(c), 0]));
  const prod = pmul(synd.slice().reverse(), eLoc);
  const ne = eLoc.length - 1;
  const rem = prod.slice(Math.max(0, prod.length - (ne + 1)));
  const X = coefPos.map((c) => pow2(c));
  const out = msg.slice();
  for (let i = 0; i < X.length; i++) {
    const Xi = X[i];
    const XiInv = inv(Xi);
    let elp = 1;
    for (let j = 0; j < X.length; j++) if (j !== i) elp = mul(elp, 1 ^ mul(XiInv, X[j]));
    if (elp === 0) return null;
    const y = mul(Xi, peval(rem, XiInv));
    out[errPos[i]] ^= div(y, elp);
  }
  return out;
}

/** True when all syndromes are zero (codeword clean). Fast path, typed arrays only. */
export function rsIsClean(cw, nsym) {
  const n = cw.length;
  for (let i = 0; i < nsym; i++) {
    const lx = i % 255; // log of x = 2^i
    let y = cw[0];
    for (let k = 1; k < n; k++) y = (y === 0 ? 0 : EXP[LOG[y] + lx]) ^ cw[k];
    if (y !== 0) return false;
  }
  return true;
}

/**
 * Decode codeword (data || parity). erasePos: indices known to be unreliable.
 * Returns data bytes (Uint8Array) or null when uncorrectable.
 */
export function rsDecode(cw, nsym, erasePos = []) {
  const n = cw.length;
  if (erasePos.length > nsym) return null;
  const msg = Array.from(cw);
  for (const e of erasePos) msg[e] = 0;
  const synd = syndromes(msg, nsym);
  let clean = true;
  for (let i = 1; i <= nsym; i++) if (synd[i]) { clean = false; break; }
  if (clean) return Uint8Array.from(msg.slice(0, n - nsym));
  const fs = forneySyndromes(synd, erasePos, n);
  const errLoc = findErrorLocator(fs, nsym, erasePos.length);
  if (!errLoc) return null;
  const errPos = findErrors(errLoc.slice().reverse(), n);
  if (!errPos) return null;
  const fixed = correctErrata(msg, synd, erasePos.concat(errPos));
  if (!fixed) return null;
  const s2 = syndromes(fixed, nsym);
  for (let i = 1; i <= nsym; i++) if (s2[i]) return null;
  return Uint8Array.from(fixed.slice(0, n - nsym));
}
