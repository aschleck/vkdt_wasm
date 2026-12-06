// A waveform of the output: across, the image's columns as displayed, and up, each of red, green
// and blue's levels there, brighter for more pixels at that level. See Presenter#waveform.

/** What a waveform covers: the image in its EXIF orientation, or a crop of it. */
export interface Waveform {
  orientation: number;
  // x0, x1, y0, y1 as fractions of the displayed image
  crop?: [number, number, number, number];
}

export const WAVEFORM_WIDTH = 512;
export const WAVEFORM_HEIGHT = 128;
// Enough samples to look the same as all of them, and few enough to draw for every edit.
const SAMPLES = 500_000;

/** The spacing along both axes of the pixels a waveform of a width by height image samples. */
export function getWaveformStep(width: number, height: number, waveform: Waveform): number {
  const [x0, x1, y0, y1] = waveform.crop ?? [0, 1, 0, 1];
  return Math.max(1, Math.round(Math.sqrt(width * height * (x1 - x0) * (y1 - y0) / SAMPLES)));
}
