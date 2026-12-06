// Serves the check page for looking at in a browser, optionally on a real raw.
//
// bazel run //test:serve -- /path/to/photo.raw

import { startServer } from './server.mjs';

const PORT = 7171;

await startServer(PORT, process.argv[2]);
console.log(`http://127.0.0.1:${PORT}/`);
