// Drives the engine worker through opens, edits, renders and exports of one raw and checks that
// the results agree with each other. //test:engine_test runs it, and //test:serve shows it. The page shows each check's result and
// how long each request took, and window.checks resolves to the same once everything ran.

const WAVEFORM_WIDTH = 512;
const WAVEFORM_HEIGHT = 128;
// Keep in sync with SAMPLES in js/waveform.ts.
const WAVEFORM_SAMPLES = 500_000;

// llap writes array textures and curves has many images of one size, which are the hard cases for
// reusing results, see _memo in cc/webgpu/vulkan_webgpu.c.
const MODULES = ['denoise', 'hilite', 'demosaic', 'crop', 'colour', 'filmcurv', 'llap', 'curves'];

// Builds a graph config that chains MODULES from i-raw:main to out:main. With pickSpot, colour
// takes its white balance from a spot that pick measures.
function buildGraph(pickSpot = false) {
  const lines = ['module:i-raw:main'];
  let previous = 'i-raw:main:output';
  for (const module of MODULES) {
    lines.push(`module:${module}:01`, `connect:${previous}:${module}:01:input`);
    previous = `${module}:01:output`;
  }
  lines.push(
      'module:colenc:main',
      'module:out:main',
      `connect:${previous}:colenc:main:input`,
      'connect:colenc:main:output:out:main:input',
      // s_colour_primaries_srgb and s_colour_trc_srgb
      'param:colenc:main:prim:1',
      'param:colenc:main:trc:2');
  if (pickSpot) {
    lines.push(
        'module:pick:01',
        'connect:crop:01:output:pick:01:input',
        'connect:pick:01:picked:colour:01:picked');
  }
  return {graph: lines.join('\n') + '\n', disabled: []};
}

const PICK_SPOT_EDITS = [
  {module: 'pick', inst: '01', name: 'nspots', values: [1]},
  {module: 'pick', inst: '01', name: 'spots', values: [0.4, 0.45, 0.4, 0.45]},
  {module: 'colour', inst: '01', name: 'picked', values: [1]},
];

function buildExposureEdit(value) {
  return {module: 'colour', inst: '01', name: 'exposure', values: [value]};
}

const worker = new Worker('/dist/engine_worker.js', {type: 'module'});
const pending = new Map();
const timings = [];
let nextId = 0;

worker.onmessage = e => {
  const {resolve, reject} = pending.get(e.data.id);
  pending.delete(e.data.id);
  if (e.data.ok) {
    resolve(e.data);
  } else {
    reject(new Error(e.data.error));
  }
};

function sendRequest(body, transfer = []) {
  const id = nextId++;
  const start = performance.now();
  return new Promise((resolve, reject) => {
    pending.set(id, {
      resolve: response => {
        timings.push(`${body.kind} ${Math.round(performance.now() - start)} ms`);
        resolve(response);
      },
      reject,
    });
    worker.postMessage({...body, id}, transfer);
  });
}

function readPixels(bitmap) {
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const context = canvas.getContext('2d', {willReadFrequently: true});
  context.drawImage(bitmap, 0, 0);
  return context.getImageData(0, 0, bitmap.width, bitmap.height);
}

function cropPixels(image, {x, y, width, height}) {
  const cropped = new ImageData(width, height);
  for (let row = 0; row < height; row++) {
    const start = 4 * ((y + row) * image.width + x);
    cropped.data.set(image.data.subarray(start, start + 4 * width), 4 * row * width);
  }
  return cropped;
}

// Returns undefined when two images are the same size and no channel differs by more than
// tolerance, and otherwise a description of how they differ.
function describeDifference(a, b, tolerance = 0) {
  if (a.width !== b.width || a.height !== b.height) {
    return `${a.width}x${a.height} against ${b.width}x${b.height}`;
  }
  let differing = 0;
  let largest = 0;
  for (let i = 0; i < a.data.length; i++) {
    const difference = Math.abs(a.data[i] - b.data[i]);
    if (difference > tolerance) differing++;
    largest = Math.max(largest, difference);
  }
  return differing ? `${differing} channels differ, by up to ${largest}` : undefined;
}

// Keep in sync with js/orientation.ts#displayPoint.
function displayPoint(orientation, x, y) {
  switch (orientation) {
    case 2: return [1 - x, y];
    case 3: return [1 - x, 1 - y];
    case 4: return [x, 1 - y];
    case 5: return [y, x];
    case 6: return [1 - y, x];
    case 7: return [1 - y, 1 - x];
    case 8: return [y, 1 - x];
    default: return [x, y];
  }
}

// Draws on the CPU what Presenter#drawWaveform draws on the GPU.
function drawReferenceWaveform(image, waveform) {
  const {width, height, data} = image;
  const [x0, x1, y0, y1] = waveform.crop ?? [0, 1, 0, 1];
  const counts = new Uint32Array(WAVEFORM_WIDTH * WAVEFORM_HEIGHT * 3);
  const step = Math.max(
      1, Math.round(Math.sqrt(width * height * (x1 - x0) * (y1 - y0) / WAVEFORM_SAMPLES)));
  let samples = 0;
  for (let y = 0; y < height; y += step) {
    for (let x = 0; x < width; x += step) {
      const [dx, dy] = displayPoint(waveform.orientation, (x + 0.5) / width, (y + 0.5) / height);
      if (dx < x0 || dx >= x1 || dy < y0 || dy >= y1) continue;
      const column =
          Math.min(WAVEFORM_WIDTH - 1, Math.floor((dx - x0) / (x1 - x0) * WAVEFORM_WIDTH));
      for (let c = 0; c < 3; c++) {
        const level = data[4 * (y * width + x) + c];
        const row = WAVEFORM_HEIGHT - 1 - Math.floor(level * (WAVEFORM_HEIGHT - 1) / 255);
        counts[3 * (row * WAVEFORM_WIDTH + column) + c]++;
      }
      samples++;
    }
  }
  const full = Math.max(1, 4 * samples / (WAVEFORM_WIDTH * WAVEFORM_HEIGHT));
  const drawn = new ImageData(WAVEFORM_WIDTH, WAVEFORM_HEIGHT);
  for (let i = 0; i < WAVEFORM_WIDTH * WAVEFORM_HEIGHT; i++) {
    for (let c = 0; c < 3; c++) {
      drawn.data[4 * i + c] = 255 * Math.sqrt(Math.min(1, counts[3 * i + c] / full));
    }
    drawn.data[4 * i + 3] = 255;
  }
  return drawn;
}

// Over twice 1024 pixels each way, so that a render to fit those halves it.
const SYNTHETIC_WIDTH = 2800;
const SYNTHETIC_HEIGHT = 2100;

// The raw the server was started with, or else a synthetic one.
async function readRaw() {
  const response = await fetch('/raw');
  if (response.ok) return response.arrayBuffer();
  const {buildSyntheticRaw} = await import('/js/synthetic_raw.js');
  return buildSyntheticRaw(SYNTHETIC_WIDTH, SYNTHETIC_HEIGHT);
}

async function runChecks() {
  const results = [];
  const check = (name, problem) =>
      results.push(problem ? `FAIL ${name}: ${problem}` : `ok   ${name}`);
  // The GPU and the CPU round a waveform's brightness differently by at most one level.
  const checkWaveform = (name, histogram, image, waveform) => check(
      name, describeDifference(readPixels(histogram), drawReferenceWaveform(image, waveform), 1));

  const graph = buildGraph();
  const bytes = await readRaw();
  const copy = bytes.slice(0);

  let response = await sendRequest({
    kind: 'open', slot: 'fit', key: 'a', bytes, ...graph, edits: [], maxWidth: 1024,
    maxHeight: 1024, waveform: {orientation: 1},
  }, [bytes]);
  let fit = readPixels(response.bitmap);
  checkWaveform('waveform of an open', response.histogram, fit, {orientation: 1});

  response = await sendRequest({
    kind: 'open', slot: 'fit', key: 'a', ...graph, edits: [], maxWidth: 1024, maxHeight: 1024,
  });
  response.bitmap.close();
  check(
      'the first reopen reruns nothing',
      response.timing.ran === 0 ? undefined : `${response.timing.ran} dispatches ran`);

  response = await sendRequest({
    kind: 'set', slot: 'fit', edits: [buildExposureEdit(0.5)],
    waveform: {orientation: 6, crop: [0.2, 0.7, 0.1, 0.9]},
  });
  const edited = readPixels(response.bitmap);
  check('an edit changes the image', describeDifference(fit, edited) ? undefined : 'identical');
  checkWaveform(
      'waveform of an edit, cropped', response.histogram, edited,
      {orientation: 6, crop: [0.2, 0.7, 0.1, 0.9]});
  fit = edited;
  for (let orientation = 1; orientation <= 8; orientation++) {
    response = await sendRequest({kind: 'waveform', slot: 'fit', waveform: {orientation}});
    checkWaveform(`waveform in orientation ${orientation}`, response.histogram, fit, {orientation});
  }

  response = await sendRequest({
    kind: 'render', key: 'a', ...graph, edits: [buildExposureEdit(0.5)], maxWidth: 1024,
    maxHeight: 1024,
  });
  check(
      'render matches the same look open for editing',
      describeDifference(fit, readPixels(response.bitmap), 1));

  response = await sendRequest({
    kind: 'open', slot: 'fit', key: 'a', ...graph, edits: [buildExposureEdit(0.5)], maxWidth: 1024,
    maxHeight: 1024,
  });
  check(
      'reopening without bytes renders the same',
      describeDifference(fit, readPixels(response.bitmap), 1));
  check(
      'reopening without changes reruns nothing',
      response.timing.ran === 0 ? undefined : `${response.timing.ran} dispatches ran`);
  const sharpened = [
    buildExposureEdit(0.5),
    {module: 'llap', inst: '01', name: 'clarity', values: [0.5]},
  ];
  const tuned = await sendRequest({kind: 'set', slot: 'fit', edits: sharpened});
  const scratch = await sendRequest({
    kind: 'render', key: 'a', ...graph, edits: sharpened, maxWidth: 1024, maxHeight: 1024,
  });
  const tunedPixels = readPixels(tuned.bitmap);
  check(
      'an edit over reused results matches a render from scratch',
      describeDifference(tunedPixels, readPixels(scratch.bitmap), 1));

  // Switching curves into and out of ych makes vkdt work out the graph's sizes again.
  await sendRequest({
    kind: 'set', slot: 'fit', edits: [{module: 'curves', inst: '01', name: 'mode', values: [2]}],
  });
  const rebuilt = await sendRequest({
    kind: 'set', slot: 'fit', edits: [{module: 'curves', inst: '01', name: 'mode', values: [0]}],
  });
  check(
      'an edit that rebuilds a half size graph renders what it did before',
      describeDifference(readPixels(rebuilt.bitmap), tunedPixels, 1));
  check(
      'an edit that rebuilds a half size graph reports the same full size',
      rebuilt.fullWidth === tuned.fullWidth && rebuilt.fullHeight === tuned.fullHeight
          ? undefined
          : `${rebuilt.fullWidth}x${rebuilt.fullHeight} of ${tuned.fullWidth}x${tuned.fullHeight}`);

  const halved = `${tuned.fullWidth}x${tuned.fullHeight}`;
  response = await sendRequest({
    kind: 'open', slot: 'full', key: 'a', ...graph, edits: [buildExposureEdit(0.5)], maxWidth: 0,
    maxHeight: 0,
  });
  const {fullWidth, fullHeight} = response;
  check(
      'a half size render reports the size at full resolution',
      halved === `${fullWidth}x${fullHeight}` ? undefined : `${halved} of ${fullWidth}x${fullHeight}`);
  let full = readPixels(response.bitmap);
  check(
      'full slot is full size',
      full.width === fullWidth && full.height === fullHeight
          ? undefined : `${full.width}x${full.height} of ${fullWidth}x${fullHeight}`);
  check(
      'an open at under half size renders below full size',
      fit.width < fullWidth ? undefined : `${fit.width} of ${fullWidth}`);

  // Curves only builds its guided filters in ych mode, see third_party/vkdt/vkdt.patch.
  const ych = [buildExposureEdit(0.5), {module: 'curves', inst: '01', name: 'mode', values: [2]}];
  const switched = await sendRequest({kind: 'set', slot: 'full', edits: ych});
  const scratchYch =
      await sendRequest({kind: 'render', key: 'a', ...graph, edits: ych, maxWidth: 0, maxHeight: 0});
  check(
      'switching curves to ych matches a render from scratch',
      describeDifference(readPixels(switched.bitmap), readPixels(scratchYch.bitmap), 1));
  const rgb = [{module: 'curves', inst: '01', name: 'mode', values: [0]}];
  const switchedBack = await sendRequest({kind: 'set', slot: 'full', edits: rgb});
  check(
      'switching curves back to rgb matches the render before',
      describeDifference(readPixels(switchedBack.bitmap), full, 1));
  check(
      'switching curves back to rgb drops the guided filters',
      switchedBack.timing.textureMegabytes < switched.timing.textureMegabytes
          ? undefined
          : `${switchedBack.timing.textureMegabytes} MB after ${switched.timing.textureMegabytes} MB`);

  const asked = {x: 100.4, y: 80.2, width: 600.5, height: 400};
  const edit = {kind: 'set', slot: 'full', edits: [buildExposureEdit(0.7)]};
  response = await sendRequest({...edit, region: asked});
  const region = response.region;
  const part = readPixels(response.bitmap);
  full = readPixels((await sendRequest(edit)).bitmap);
  check('an edit returns the region asked for', describeDifference(part, cropPixels(full, region)));

  const corner = {x: 0, y: 0, width: 512, height: 512};
  const cornerPixels = cropPixels(full, corner);
  response = await sendRequest({kind: 'region', slot: 'full', region: corner});
  check(
      'region reads the latest output',
      describeDifference(readPixels(response.bitmap), cornerPixels));

  // A second photo's render and export must leave the photo open for editing alone.
  response = await sendRequest({
    kind: 'render', key: 'b', bytes: copy, ...graph, edits: [buildExposureEdit(-1)], maxWidth: 512,
    maxHeight: 512,
  }, [copy]);
  response.bitmap.close();
  response = await sendRequest({kind: 'region', slot: 'full', region: corner});
  check(
      'region is unchanged by a render',
      describeDifference(readPixels(response.bitmap), cornerPixels));
  check(
      'a render\'s raw is gone afterwards',
      await sendRequest({kind: 'render', key: 'b', ...graph, edits: [], maxWidth: 64, maxHeight: 64})
          .then(() => 'rendered without bytes', () => undefined));

  response = await sendRequest({
    kind: 'export', key: 'a', ...graph, edits: [buildExposureEdit(0.7)], quality: 0.92,
    orientation: 6,
  });
  const jpeg = await createImageBitmap(response.jpeg);
  check(
      'export is full size and rotated',
      jpeg.width === fullHeight && jpeg.height === fullWidth
          ? undefined : `${jpeg.width}x${jpeg.height} of ${fullWidth}x${fullHeight}`);
  response = await sendRequest({kind: 'region', slot: 'full', region: corner});
  check(
      'region is unchanged by an export',
      describeDifference(readPixels(response.bitmap), cornerPixels));
  response = await sendRequest({kind: 'set', slot: 'full', edits: [buildExposureEdit(0.7)]});
  check(
      'editing goes on after an export',
      describeDifference(readPixels(response.bitmap), full, 1));

  const picking = buildGraph(/* pickSpot= */ true);
  const rendered = await sendRequest({
    kind: 'render', key: 'a', ...picking, edits: PICK_SPOT_EDITS, maxWidth: 256, maxHeight: 256,
    spotWhite: true,
  });
  await sendRequest({
    kind: 'open', slot: 'fit', key: 'a', ...picking, edits: PICK_SPOT_EDITS, maxWidth: 256,
    maxHeight: 256,
  });
  const opened = await sendRequest({kind: 'spotWhite', slot: 'fit'});
  check(
      'spot white balance of a render matches the open photo\'s',
      rendered.spotWhite.every((v, i) => Math.abs(v - opened.spotWhite[i]) < 1e-4)
          ? undefined : `${rendered.spotWhite} against ${opened.spotWhite}`);
  check(
      'spot white balance is finite and positive',
      opened.spotWhite.slice(0, 3).every(v => Number.isFinite(v) && v > 0)
          ? undefined : `${opened.spotWhite}`);

  response = await sendRequest(
      {kind: 'callback', slot: 'fit', module: 'crop', inst: '01', param: 'crop', arg: 1.5});
  check(
      'a callback reports module state',
      response.state.some(m => m.module === 'crop') ? undefined : 'no crop module');

  return {results, timings, failed: results.filter(r => r.startsWith('FAIL')).length};
}

window.checks = runChecks().catch(e => ({results: [`FAIL ${e.stack}`], timings, failed: 1}));
window.checks.then(({results, failed}) => {
  const report = [failed ? `${failed} FAILED` : 'all passed', ...results, '', ...timings].join('\n');
  document.getElementById('out').textContent = report;
  // for test/run_checks.mjs
  fetch('/report', {method: 'POST', body: report});
});
