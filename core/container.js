// File container: 'CX' | flags(1: deflate-raw) | nameLen u16 | name utf8 | body
async function pipe(bytes, stream) {
  const s = new Blob([bytes]).stream().pipeThrough(stream);
  return new Uint8Array(await new Response(s).arrayBuffer());
}

export async function pack(name, data) {
  let body = data, flags = 0;
  if (typeof CompressionStream !== 'undefined') {
    const z = await pipe(data, new CompressionStream('deflate-raw'));
    if (z.length < data.length * 0.97) { body = z; flags = 1; }
  }
  const nm = new TextEncoder().encode(name).subarray(0, 1000);
  const out = new Uint8Array(5 + nm.length + body.length);
  out[0] = 0x43; out[1] = 0x58; out[2] = flags; out[3] = nm.length >> 8; out[4] = nm.length & 255;
  out.set(nm, 5); out.set(body, 5 + nm.length);
  return out;
}

export async function unpack(bytes) {
  if (bytes[0] !== 0x43 || bytes[1] !== 0x58) throw new Error('bad container');
  const flags = bytes[2], nl = (bytes[3] << 8) | bytes[4];
  const name = new TextDecoder().decode(bytes.subarray(5, 5 + nl));
  let body = bytes.subarray(5 + nl);
  if (flags & 1) body = await pipe(body, new DecompressionStream('deflate-raw'));
  return { name, data: body };
}
