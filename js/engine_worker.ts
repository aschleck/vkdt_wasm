import { rasterise } from './brush';
import { drawOriented } from './orientation';
import { Presenter } from './present';
import { Edit, formatEditLine, getFileName, ModuleState, Region, Request, Response, Slot, Source } from './protocol';
import { Waveform } from './waveform';

// Keep in sync with WASM_FIT, WASM_FULL and WASM_SCRATCH in cc/engine.c.
const SLOTS: Record<Slot, number> = {fit: 0, full: 1};
const SCRATCH = 2;

// The subset of the Emscripten module built by //cc:engine that we call. Functions listed in
// JSPI_EXPORTS return promises because they wait on the GPU.
interface EngineModule {
  HEAP32: Int32Array;
  HEAPF32: Float32Array;
  FS: {
    writeFile(path: string, data: Uint8Array): void;
    unlink(path: string): void;
    mkdir(path: string): void;
  };
  // library_wvk.js's device and the objects it keeps by id
  wvk: {device: GPUDevice, objects: unknown[], stats: Record<string, number>};
  _wasm_init(): Promise<number>;
  _wasm_open(slot: number, path: number, maxWidth: number, maxHeight: number, graph: number,
            extra: number, disabled: number): Promise<number>;
  _wasm_close(slot: number): Promise<void>;
  _wasm_forget(path: number): void;
  _wasm_set_params(slot: number, edits: number): Promise<number>;
  _wasm_ui_callback(slot: number, module: number, inst: number, param: number, arg: number): number;
  _wasm_state_json(slot: number): number;
  _wasm_output(slot: number, out: number): number;
  _wasm_spot_white(slot: number, out: number): Promise<number>;
  _wasm_dispatch_stats(): number;
  _malloc(size: number): number;
  _free(ptr: number): void;
  stringToNewUTF8(s: string): number;
  UTF8ToString(ptr: number): string;
}

// i-brush's read_source calls this, see cc/modules/i-brush/main.c
(self as unknown as {wasmRasteriseBrush: typeof rasterise}).wasmRasteriseBrush = rasterise;

let engine: Promise<{m: EngineModule, presenter: Presenter}>|undefined;

function loadEngine(): Promise<{m: EngineModule, presenter: Presenter}> {
  return (engine ??= (async () => {
    const glue = new URL('engine_cc.js', import.meta.url).href;
    const m = await (await import(/* webpackIgnore: true */ glue)).default() as EngineModule;
    const err = await m._wasm_init();
    if (err) {
      throw new Error(err === 2 ? 'WebGPU is unavailable' : `engine failed to start (${err})`);
    }
    m.FS.mkdir('/img');
    return {m, presenter: await Presenter.create(m.wvk.device)};
  })());
}

/** Calls fn with C strings that are freed afterwards. */
async function withStrings<T>(
    m: EngineModule, strings: string[], fn: (...ptrs: number[]) => T|Promise<T>): Promise<T> {
  const ptrs = strings.map(s => m.stringToNewUTF8(s));
  try {
    return await fn(...ptrs);
  } finally {
    ptrs.forEach(p => m._free(p));
  }
}

function getRawPath(key: string): string {
  return `/img/${getFileName(key)}`;
}

// The keys of the raws in the engine's file system. The raws of the photo open for editing stay
// there until another photo opens, so that reopening it doesn't need to send them again.
const rawKeys = new Set<string>();
let editing: {key: string, files: Set<string>}|undefined;

// Writes the raws a source came with to the engine's file system and returns the keys of every
// raw the source reads.
function writeRaws(m: EngineModule, source: Source): Set<string> {
  const raws = [{key: source.key, bytes: source.bytes}, ...(source.extras ?? [])];
  for (const {key, bytes} of raws) {
    if (!bytes || rawKeys.has(key)) continue;
    m.FS.writeFile(getRawPath(key), new Uint8Array(bytes));
    rawKeys.add(key);
  }
  if (!rawKeys.has(source.key)) throw new Error('image is not loaded');
  return new Set(raws.map(r => r.key));
}

async function deleteUnusedRaws(m: EngineModule): Promise<void> {
  for (const key of rawKeys) {
    if (editing?.files.has(key)) continue;
    m.FS.unlink(getRawPath(key));
    await withStrings(m, [getRawPath(key)], p => m._wasm_forget(p));
    rawKeys.delete(key);
  }
}

// milliseconds by phase of the request being handled
let timings: Record<string, number> = {};

async function measureTime<T>(name: string, fn: () => T|Promise<T>): Promise<T> {
  const start = performance.now();
  try {
    return await fn();
  } finally {
    timings[name] = (timings[name] ?? 0) + performance.now() - start;
  }
}

interface Output {
  texture: GPUTexture;
  fullWidth: number;
  fullHeight: number;
}

function getOutput(m: EngineModule, slot: number): Output {
  const out = m._malloc(20);
  try {
    if (m._wasm_output(slot, out)) throw new Error('vkdt has no image');
    const [id, , , fullWidth, fullHeight] = m.HEAP32.subarray(out >> 2, (out >> 2) + 5);
    return {texture: m.wvk.objects[id] as GPUTexture, fullWidth, fullHeight};
  } finally {
    m._free(out);
  }
}

function presentOutput(
    presenter: Presenter, {texture, fullWidth, fullHeight}: Output, waveform?: Waveform,
    region?: Region) {
  const part = region && clampRegionToImage(region, texture.width, texture.height);
  return {
    bitmap: presenter.copyToBitmap(texture, part),
    histogram: waveform && presenter.drawWaveform(texture, waveform),
    region: part,
    fullWidth,
    fullHeight,
  };
}

function clampRegionToImage(r: Region, width: number, height: number): Region {
  const x = Math.max(0, Math.min(width - 1, Math.floor(r.x)));
  const y = Math.max(0, Math.min(height - 1, Math.floor(r.y)));
  return {
    x,
    y,
    width: Math.max(1, Math.min(width - x, Math.ceil(r.width))),
    height: Math.max(1, Math.min(height - y, Math.ceil(r.height))),
  };
}

function readModuleState(m: EngineModule, slot: number): ModuleState[] {
  const start = performance.now();
  const parsed = JSON.parse(m.UTF8ToString(m._wasm_state_json(slot))) as ModuleState[];
  timings.state = performance.now() - start;
  return parsed;
}

function formatEdits(edits: Edit[]): string {
  return edits.map(formatEditLine).join('\n');
}

function openGraph(
    m: EngineModule, slot: number, source: Source, maxWidth: number, maxHeight: number):
    Promise<number> {
  return measureTime('engine', () => withStrings(
      m, [getRawPath(source.key), source.graph, formatEdits(source.edits), source.disabled.join('\n')],
      (p, g, e, d) => m._wasm_open(slot, p, maxWidth, maxHeight, g, e, d)));
}

async function measureSpotWhite(m: EngineModule, slot: number): Promise<number[]> {
  const out = m._malloc(16);
  try {
    const err = await measureTime('engine', () => m._wasm_spot_white(slot, out));
    if (err) throw new Error(`vkdt couldn't measure the white balance spot (${err})`);
    return [...m.HEAPF32.subarray(out >> 2, (out >> 2) + 4)];
  } finally {
    m._free(out);
  }
}

// Keep in sync with FORMATS in cc/webgpu/library_wvk.js.
const TEXEL_BYTES: Record<string, number> = {
  r32float: 4, rg32float: 8, rgba16float: 8, rgba32float: 16, rgba8unorm: 4, r32uint: 4,
  rgba32uint: 16,
};

// The size of every texture the engine holds, for profiling.
function getTextureMegabytes(m: EngineModule): number {
  let bytes = 0;
  for (const o of m.wvk.objects) {
    if (!(o instanceof GPUTexture)) continue;
    bytes += o.width * o.height * o.depthOrArrayLayers * TEXEL_BYTES[o.format];
  }
  return Math.round(bytes / 2 ** 20);
}

type Result = Omit<Extract<Response, {ok: true}>, 'id'|'ok'|'ms'|'timing'>;

async function handleRequest(m: EngineModule, presenter: Presenter, request: Request): Promise<Result> {
  if (request.kind === 'open') {
    const reads = writeRaws(m, request);
    editing = {
      key: request.key,
      // a photo that's reopened only sends the raws the engine doesn't have yet
      files: new Set([...(editing?.key === request.key ? editing.files : []), ...reads]),
    };
    const slot = SLOTS[request.slot];
    const err = await openGraph(m, slot, request, request.maxWidth, request.maxHeight);
    await deleteUnusedRaws(m);
    if (err) throw new Error(`vkdt failed to process the image (${err})`);
    return {...presentOutput(presenter, getOutput(m, slot), request.waveform), state: readModuleState(m, slot)};
  } else if (request.kind === 'set') {
    const slot = SLOTS[request.slot];
    const err = await measureTime('engine', () => withStrings(
        m, [formatEdits(request.edits)], e => m._wasm_set_params(slot, e)));
    if (err) throw new Error(`vkdt failed to apply the edit (${err})`);
    return {
      ...presentOutput(presenter, getOutput(m, slot), request.waveform, request.region),
      state: readModuleState(m, slot),
    };
  } else if (request.kind === 'waveform') {
    const {texture} = getOutput(m, SLOTS[request.slot]);
    return {histogram: presenter.drawWaveform(texture, request.waveform)};
  } else if (request.kind === 'region') {
    const {texture} = getOutput(m, SLOTS[request.slot]);
    const region = clampRegionToImage(request.region, texture.width, texture.height);
    return {bitmap: presenter.copyToBitmap(texture, region), region};
  } else if (request.kind === 'callback') {
    const {module, inst, param, arg} = request;
    const slot = SLOTS[request.slot];
    const err = await withStrings(
        m, [module, inst, param], (a, b, c) => m._wasm_ui_callback(slot, a, b, c, arg));
    if (err) throw new Error(`vkdt failed to run ${module}'s callback (${err})`);
    return {state: readModuleState(m, slot)};
  } else if (request.kind === 'spotWhite') {
    return {spotWhite: await measureSpotWhite(m, SLOTS[request.slot])};
  } else {
    writeRaws(m, request);
    try {
      const [maxWidth, maxHeight] =
          request.kind === 'render' ? [request.maxWidth, request.maxHeight] : [0, 0];
      const err = await openGraph(m, SCRATCH, request, maxWidth, maxHeight);
      if (err) throw new Error(`vkdt failed to render (${err})`);
      const {bitmap} = presentOutput(presenter, getOutput(m, SCRATCH));
      if (request.kind === 'render') {
        return {bitmap, spotWhite: request.spotWhite ? await measureSpotWhite(m, SCRATCH) : undefined};
      }
      const canvas = drawOriented(bitmap, request.orientation);
      bitmap.close();
      return {
        jpeg: await measureTime(
            'encode', () => canvas.convertToBlob({type: 'image/jpeg', quality: request.quality})),
      };
    } finally {
      await m._wasm_close(SCRATCH);
      await deleteUnusedRaws(m);
    }
  }
}

// Starts the engine before the first request needs it. A failure is reported by that request.
loadEngine().catch(() => {});

// The engine isn't reentrant, so requests run one at a time.
let queue = Promise.resolve();
self.onmessage = (e: MessageEvent<Request>) => {
  queue = queue.then(async () => {
    let response: Response;
    try {
      const loading = performance.now();
      const {m, presenter} = await loadEngine();
      const start = performance.now();
      timings = {load: start - loading};
      const result = await handleRequest(m, presenter, e.data);
      const dispatches = m._wasm_dispatch_stats();
      response = {
        ...result, id: e.data.id, ok: true, ms: performance.now() - start,
        timing: {
          ...timings, ...m.wvk.stats, ran: dispatches >>> 16, reused: dispatches & 0xffff,
          textureMegabytes: getTextureMegabytes(m),
        },
      };
      for (const k of Object.keys(m.wvk.stats)) m.wvk.stats[k] = 0;
    } catch (err) {
      response = {id: e.data.id, ok: false, error: err instanceof Error ? err.message : String(err)};
    }
    const transfer = response.ok
        ? [response.bitmap, response.histogram].filter((b): b is ImageBitmap => !!b)
        : [];
    (self as unknown as Worker).postMessage(response, transfer);
  });
};
