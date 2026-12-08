// Minimal static server. Phone access via USB: adb reverse tcp:8080 tcp:8080,
// then open http://localhost:8080/web/recv.html on the phone (localhost = secure context, camera allowed).
import http from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('.', import.meta.url));
const port = +(process.env.PORT || 8080);
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.json': 'application/json', '.css': 'text/css' };

http.createServer(async (req, res) => {
  let p = decodeURIComponent(new URL(req.url, 'http://x').pathname);
  if (p === '/log' && req.method === 'POST') { // field diagnostics from the pages
    let body = '';
    req.on('data', (c) => { if (body.length < 10000) body += c; });
    req.on('end', () => { console.log('[LOG]', new Date().toISOString().slice(11, 19), body); res.writeHead(204); res.end(); });
    return;
  }
  if (p === '/') { res.writeHead(302, { Location: '/web/' }); return res.end(); }
  if (p.endsWith('/')) p += 'index.html';
  const file = normalize(join(root, p));
  if (!file.startsWith(root) || /[\\/](test|node_modules)[\\/]/.test(file)) { res.writeHead(403); return res.end(); }
  try {
    const body = await readFile(file);
    res.writeHead(200, { 'Content-Type': TYPES[extname(file)] || 'application/octet-stream', 'Cache-Control': 'no-store' });
    res.end(body);
  } catch { res.writeHead(404); res.end('not found'); }
}).listen(port, '127.0.0.1', () => {
  console.log(`CIMX server: http://localhost:${port}/web/`);
  console.log(`  PC sender:    http://localhost:${port}/web/send.html`);
  console.log(`  Phone (USB):  adb reverse tcp:${port} tcp:${port}  ->  http://localhost:${port}/web/recv.html`);
});
