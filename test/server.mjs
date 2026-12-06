// Serves the check page, the built engine and a raw with the cross-origin isolation headers the
// engine needs.

import { createReadStream, existsSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

// the workspace, in the source tree's layout whether this runs from it or from Bazel's runfiles
const ROOT = fileURLToPath(new URL('..', import.meta.url));

const CONTENT_TYPES = {
  '.html': 'text/html',
  '.js': 'text/javascript',
  '.wasm': 'application/wasm',
};

function getFilePath(path, raw) {
  if (path === '/raw') return raw;
  if (path === '/') return join(ROOT, 'test', 'index.html');
  // the engine, the compiled js/ helpers the page imports, and the page itself
  if (/^\/(dist|js|test)\/[\w.-]+$/.test(path)) return join(ROOT, path);
  return undefined;
}

/**
 * Starts serving on a port, 0 for any that's free. Without raw the page builds a synthetic one.
 * onReport gets the text the page shows once its checks are done.
 */
export function startServer(port, raw, onReport) {
  const server = createServer((request, response) => {
    const headers = {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cache-Control': 'no-store',
    };
    if (request.method === 'POST') {
      const chunks = [];
      request.on('data', chunk => chunks.push(chunk));
      request.on('end', () => {
        response.writeHead(204, headers).end();
        onReport?.(Buffer.concat(chunks).toString());
      });
      return;
    }
    const file = getFilePath(new URL(request.url, 'http://localhost').pathname, raw);
    if (!file || !existsSync(file)) {
      response.writeHead(404, headers).end();
      return;
    }
    const type = CONTENT_TYPES[extname(file)] ?? 'application/octet-stream';
    response.writeHead(200, {...headers, 'Content-Type': type});
    createReadStream(file).pipe(response);
  });
  return new Promise(resolve => {
    server.listen(port, '127.0.0.1', () => resolve(server));
  });
}
