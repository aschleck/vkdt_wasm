// A made-up raw, for rendering without a photo: a page compiles a look's shaders on a small one
// before the first real photo needs them, and the tests run on one.

const BLACK_LEVEL = 256;
const WHITE_LEVEL = 4095;

// TIFF field types
const BYTE = 1;
const ASCII = 2;
const SHORT = 3;
const LONG = 4;
const RATIONAL = 5;
const SRATIONAL = 10;
const TYPE_BYTES: Record<number, number> = {
  [BYTE]: 1, [ASCII]: 1, [SHORT]: 2, [LONG]: 4, [RATIONAL]: 8, [SRATIONAL]: 8,
};

/** Builds an uncompressed 12-bit Bayer DNG of a noisy gradient, the same one every time. */
export function buildSyntheticRaw(width: number, height: number): ArrayBuffer {
  const name = [...'Synthetic\0'].map(c => c.charCodeAt(0));
  // An identity matrix from XYZ to the camera, as numerator and denominator pairs.
  const colorMatrix = [1, 0, 0, 0, 1, 0, 0, 0, 1].flatMap(v => [v, 1]);
  // tag, type, values, sorted by tag as TIFF requires
  const fields: Array<[number, number, number[]]> = [
    [254 /* NewSubFileType */, LONG, [0]],
    [256 /* ImageWidth */, LONG, [width]],
    [257 /* ImageLength */, LONG, [height]],
    [258 /* BitsPerSample */, SHORT, [16]],
    [259 /* Compression */, SHORT, [1]],
    [262 /* PhotometricInterpretation */, SHORT, [32803]],
    [271 /* Make */, ASCII, name],
    [272 /* Model */, ASCII, name],
    [273 /* StripOffsets */, LONG, [0]],
    [277 /* SamplesPerPixel */, SHORT, [1]],
    [278 /* RowsPerStrip */, LONG, [height]],
    [279 /* StripByteCounts */, LONG, [2 * width * height]],
    [284 /* PlanarConfiguration */, SHORT, [1]],
    [33421 /* CFARepeatPatternDim */, SHORT, [2, 2]],
    [33422 /* CFAPattern */, BYTE, [0, 1, 1, 2]],
    [50706 /* DNGVersion */, BYTE, [1, 4, 0, 0]],
    [50707 /* DNGBackwardVersion */, BYTE, [1, 1, 0, 0]],
    [50708 /* UniqueCameraModel */, ASCII, name],
    [50714 /* BlackLevel */, LONG, [BLACK_LEVEL]],
    [50717 /* WhiteLevel */, LONG, [WHITE_LEVEL]],
    [50721 /* ColorMatrix1 */, SRATIONAL, colorMatrix],
    [50728 /* AsShotNeutral */, RATIONAL, [1, 2, 1, 1, 2, 3]],
    [50778 /* CalibrationIlluminant1 */, SHORT, [21]],
  ];

  // 8 bytes of header, then the directory: a count, 12 bytes per field, and the next directory's
  // offset. Values over 4 bytes follow it, and then the pixels.
  const directoryEnd = 8 + 2 + 12 * fields.length + 4;
  const getValueBytes = ([, type, values]: [number, number, number[]]) =>
      TYPE_BYTES[type] * (type === RATIONAL || type === SRATIONAL ? values.length / 2 : values.length);
  const overflow = fields.reduce((sum, f) => sum + (getValueBytes(f) > 4 ? getValueBytes(f) + 1 & ~1 : 0), 0);
  const pixels = directoryEnd + overflow;
  const buffer = new ArrayBuffer(pixels + 2 * width * height);
  const view = new DataView(buffer);
  view.setUint16(0, 0x4949, true);  // little endian
  view.setUint16(2, 42, true);
  view.setUint32(4, 8, true);
  view.setUint16(8, fields.length, true);

  const writeValues = (at: number, type: number, values: number[]) => {
    for (const v of values) {
      if (type === BYTE || type === ASCII) {
        view.setUint8(at, v);
      } else if (type === SHORT) {
        view.setUint16(at, v, true);
      } else {
        view.setInt32(at, v, true);
      }
      at += type === RATIONAL || type === SRATIONAL ? 4 : TYPE_BYTES[type];
    }
  };
  let nextOverflow = directoryEnd;
  fields.forEach((field, i) => {
    const [tag, type, values] = field;
    const entry = 10 + 12 * i;
    const bytes = getValueBytes(field);
    view.setUint16(entry, tag, true);
    view.setUint16(entry + 2, type, true);
    view.setUint32(entry + 4, bytes / TYPE_BYTES[type], true);
    if (tag === 273) {
      view.setUint32(entry + 8, pixels, true);
    } else if (bytes <= 4) {
      writeValues(entry + 8, type, values);
    } else {
      view.setUint32(entry + 8, nextOverflow, true);
      writeValues(nextOverflow, type, values);
      nextOverflow += bytes + 1 & ~1;
    }
  });

  let seed = 1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const gradient = (x + y) / (width + height);
      seed = Math.imul(seed, 1664525) + 1013904223 >>> 0;
      const noise = 0.05 * seed / 2 ** 32;
      const level = BLACK_LEVEL + (WHITE_LEVEL - BLACK_LEVEL) * Math.min(1, gradient + noise);
      view.setUint16(pixels + 2 * (y * width + x), level, true);
    }
  }
  return buffer;
}
