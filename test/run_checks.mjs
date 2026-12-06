// Runs the check page in headless Chrome and exits with whether every check passed. Chrome comes
// from the machine, at $CHROME if that's set, because the checks need its WebGPU.

import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { startServer } from './server.mjs';

const CHROMES = [
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
];
const TIMEOUT_MS = 240_000;

const chromePath = process.env.CHROME ?? CHROMES.find(existsSync);
if (!chromePath) {
  console.error('Chrome was not found. Set CHROME to its path, with --test_env=CHROME under Bazel.');
  process.exit(1);
}

let finish;
const report = new Promise(resolve => {
  finish = resolve;
});
const server = await startServer(0, process.env.RAW, finish);
const profile = mkdtempSync(join(process.env.TEST_TMPDIR ?? tmpdir(), 'chrome-'));
const chrome = spawn(chromePath, [
  '--headless=new',
  '--enable-unsafe-webgpu',
  '--no-first-run',
  `--user-data-dir=${profile}`,
  ...(process.env.CHROME_FLAGS ?? '').split(' ').filter(flag => flag),
  `http://127.0.0.1:${server.address().port}/`,
], {stdio: 'ignore'});

const timeout = new Promise(resolve => {
  setTimeout(() => resolve(`the check page did not finish in ${TIMEOUT_MS / 1000} seconds`), TIMEOUT_MS);
});
const text = await Promise.race([report, timeout]);
chrome.kill();
console.log(text);
process.exit(text.startsWith('all passed') ? 0 : 1);
