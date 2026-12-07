// Getting rendered images out of the engine's WebGPU device. The images vkdt renders are textures,
// and a canvas on the same device turns one into an ImageBitmap that never leaves the GPU, where
// reading it back through the wasm heap would copy it several times.

import { Region } from './protocol';
import { Waveform, WAVEFORM_HEIGHT, WAVEFORM_WIDTH, getWaveformStep } from './waveform';

// TypeScript's DOM types have WebGPU's interfaces but neither its flags nor a webgpu context on
// OffscreenCanvas.
declare const GPUBufferUsage: {COPY_DST: number, STORAGE: number, UNIFORM: number};
declare const GPUTextureUsage: {COPY_DST: number, RENDER_ATTACHMENT: number};

const FORMAT: GPUTextureFormat = 'rgba8unorm';

// one count per bin and channel, and then how many pixels were counted
const BINS = 3 * WAVEFORM_WIDTH * WAVEFORM_HEIGHT;

const WAVEFORM_COMMON = `
const WIDTH = ${WAVEFORM_WIDTH}u;
const HEIGHT = ${WAVEFORM_HEIGHT}u;
const BINS = ${BINS}u;
`;

// Counts every step-th pixel along both axes into its column's bin for each channel's level.
const WAVEFORM_COUNT = `${WAVEFORM_COMMON}
struct Params {
  // x0, x1, y0, y1 as fractions of the displayed image
  crop: vec4f,
  size: vec2u,
  step: u32,
  orientation: u32,
}
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> counts: array<atomic<u32>>;

// Keep in sync with orientation.ts#displayPoint. Flips whole pixels because 1 - x in 32-bit floats
// rounds differently than x does, which would move pixels on a column's edge to its neighbour.
fn displayPixel(p: vec2u) -> vec2u {
  let last = params.size - 1;
  switch params.orientation {
    case 2u { return vec2u(last.x - p.x, p.y); }
    case 3u { return last - p; }
    case 4u { return vec2u(p.x, last.y - p.y); }
    case 5u { return p.yx; }
    case 6u { return vec2u(last.y - p.y, p.x); }
    case 7u { return (last - p).yx; }
    case 8u { return vec2u(p.y, last.x - p.x); }
    default { return p; }
  }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let at = id.xy * params.step;
  if (any(at >= params.size)) { return; }
  let displayed = select(params.size, params.size.yx, params.orientation >= 5);
  let d = (vec2f(displayPixel(at)) + 0.5) / vec2f(displayed);
  let crop = params.crop;
  if (d.x < crop[0] || d.x >= crop[1] || d.y < crop[2] || d.y >= crop[3]) { return; }
  let column = min(WIDTH - 1, u32((d.x - crop[0]) / (crop[1] - crop[0]) * f32(WIDTH)));
  let levels = vec3u(textureLoad(image, at, 0).rgb * 255 + 0.5);
  let rows = HEIGHT - 1 - levels * (HEIGHT - 1) / 255;
  for (var c = 0u; c < 3; c++) {
    atomicAdd(&counts[3 * (rows[c] * WIDTH + column) + c], 1);
  }
  atomicAdd(&counts[BINS], 1);
}`;

const WAVEFORM_DRAW = `${WAVEFORM_COMMON}
@group(0) @binding(0) var<storage, read> counts: array<u32>;

@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  // one triangle that covers the target
  return vec4f(f32(i32(i & 1) * 4 - 1), f32(i32(i >> 1) * 4 - 1), 0, 1);
}

@fragment fn fragment(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let i = 3 * (u32(p.y) * WIDTH + u32(p.x));
  // a bin with this many is at full brightness, four times what an even spread would give it
  let full = max(1, 4 * f32(counts[BINS]) / f32(WIDTH * HEIGHT));
  let bin = vec3f(f32(counts[i]), f32(counts[i + 1]), f32(counts[i + 2]));
  // square root so that sparse levels still show
  return vec4f(sqrt(min(vec3f(1), bin / full)), 1);
}`;

// A canvas on the engine's device, so that textures copy into it and leave as bitmaps without
// being read back from the GPU.
class Surface {
  private readonly canvas = new OffscreenCanvas(1, 1);
  private readonly context: GPUCanvasContext;

  constructor(device: GPUDevice) {
    const context = this.canvas.getContext('webgpu' as never) as unknown as GPUCanvasContext|null;
    if (!context) throw new Error('WebGPU canvas unavailable');
    this.context = context;
    context.configure({
      device,
      format: FORMAT,
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
      // vkdt leaves alpha unset
      alphaMode: 'opaque',
    });
  }

  // Resizes the canvas and returns the texture that takeBitmap hands over.
  getTexture(width: number, height: number): GPUTexture {
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    return this.context.getCurrentTexture();
  }

  takeBitmap(): ImageBitmap {
    return this.canvas.transferToImageBitmap();
  }
}

export class Presenter {
  private readonly images: Surface;
  private readonly waveforms: Surface;
  private readonly counts: GPUBuffer;
  private readonly params: GPUBuffer;

  // Async for the pipelines, which compile as WVK.compile's do, see cc/webgpu/library_wvk.js.
  static async create(device: GPUDevice): Promise<Presenter> {
    const draw = device.createShaderModule({code: WAVEFORM_DRAW});
    const [countPipeline, drawPipeline] = await Promise.all([
      device.createComputePipelineAsync({
        layout: 'auto',
        compute: {module: device.createShaderModule({code: WAVEFORM_COUNT}), entryPoint: 'main'},
      }),
      device.createRenderPipelineAsync({
        layout: 'auto',
        vertex: {module: draw, entryPoint: 'vertex'},
        fragment: {module: draw, entryPoint: 'fragment', targets: [{format: FORMAT}]},
      }),
    ]);
    return new Presenter(device, countPipeline, drawPipeline);
  }

  private constructor(
      private readonly device: GPUDevice,
      private readonly countPipeline: GPUComputePipeline,
      private readonly drawPipeline: GPURenderPipeline) {
    this.images = new Surface(device);
    this.waveforms = new Surface(device);
    this.counts = device.createBuffer({
      size: 4 * (BINS + 1),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.params = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  /** Copies an rgba8unorm texture, or the part of it region covers, into a bitmap. */
  copyToBitmap(texture: GPUTexture, region?: Region): ImageBitmap {
    const {x, y, width, height} = region ?? {x: 0, y: 0, width: texture.width, height: texture.height};
    const encoder = this.device.createCommandEncoder();
    encoder.copyTextureToTexture(
        {texture, origin: [x, y]}, {texture: this.images.getTexture(width, height)}, [width, height]);
    this.device.queue.submit([encoder.finish()]);
    return this.images.takeBitmap();
  }

  /** Draws the waveform of an rgba8unorm texture in the sensor's orientation. */
  drawWaveform(texture: GPUTexture, waveform: Waveform): ImageBitmap {
    const {width, height} = texture;
    const step = getWaveformStep(width, height, waveform);
    // crop, size, step, orientation, see Params in WAVEFORM_COUNT
    const params = new ArrayBuffer(32);
    new Float32Array(params, 0, 4).set(waveform.crop ?? [0, 1, 0, 1]);
    new Uint32Array(params, 16, 4).set([width, height, step, waveform.orientation]);
    this.device.queue.writeBuffer(this.params, 0, params);

    const encoder = this.device.createCommandEncoder();
    encoder.clearBuffer(this.counts);
    const count = encoder.beginComputePass();
    count.setPipeline(this.countPipeline);
    count.setBindGroup(0, this.device.createBindGroup({
      layout: this.countPipeline.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: texture.createView()},
        {binding: 1, resource: {buffer: this.params}},
        {binding: 2, resource: {buffer: this.counts}},
      ],
    }));
    count.dispatchWorkgroups(Math.ceil(width / step / 8), Math.ceil(height / step / 8));
    count.end();
    const draw = encoder.beginRenderPass({
      colorAttachments: [{
        view: this.waveforms.getTexture(WAVEFORM_WIDTH, WAVEFORM_HEIGHT).createView(),
        loadOp: 'clear',
        storeOp: 'store',
      }],
    });
    draw.setPipeline(this.drawPipeline);
    draw.setBindGroup(0, this.device.createBindGroup({
      layout: this.drawPipeline.getBindGroupLayout(0),
      entries: [{binding: 0, resource: {buffer: this.counts}}],
    }));
    draw.draw(3);
    draw.end();
    this.device.queue.submit([encoder.finish()]);
    return this.waveforms.takeBitmap();
  }
}
