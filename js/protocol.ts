// Messages to and from engine_worker.ts.

import { Waveform } from './waveform';

export interface Param {
  name: string;
  type: 'float'|'int'|'string';
  cnt: number;
  // from the module's params.ui, such as slider or combo
  widget: string;
  min: number;
  max: number;
  // The widget only applies while the param at index grpid has the value grp (and likewise for
  // tabid and tab). -1 means always.
  grpid: number;
  grp: number;
  tabid: number;
  tab: number;
  // the index of the param whose value is how many of this one's components show, or -1 for all
  cntid: number;
  label: string;
  // combo entries, in value order
  options: string[];
  value: number[];
  default: number[];
  // decimal places to show, for params we make up such as the Basic panel's
  digits?: number;
}

export interface ModuleState {
  module: string;
  inst: string;
  params: Param[];
}

/** A rectangle of the output in pixels, in the sensor's orientation. */
export interface Region {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** One changed parameter of a module, see formatEditLine. */
export interface Edit {
  module: string;
  inst: string;
  name: string;
  values: number[];
}

/**
 * The engine keeps a graph of the photo being edited that fits the screen and one at full
 * resolution, so that zooming past the first switches to the second rather than rebuilding either.
 */
export type Slot = 'fit'|'full';

/** A photo's raw, and the look to render it with. */
export interface Source {
  // names the raw, whose bytes may be left out while the engine still has them, which it does
  // for the photo that's open for editing
  key: string;
  bytes?: ArrayBuffer;
  // more raws the graph reads, such as a stack's other frames
  extras?: Array<{key: string, bytes: ArrayBuffer}>;
  // a vkdt graph config from i-raw:main to out:main, see cc/modules/out
  graph: string;
  // module:inst of modules in graph to bypass
  disabled: string[];
  edits: Edit[];
}

export type Request = {id: number}&({
  // opens a photo for editing, in place of whichever photo was
  kind: 'open';
  slot: Slot;
  maxWidth: number;
  maxHeight: number;
  // what to draw a waveform of, if anything
  waveform?: Waveform;
}&Source|{
  kind: 'set';
  slot: Slot;
  edits: Edit[];
  // only this part of the output comes back, such as what shows at 1:1
  region?: Region;
  waveform?: Waveform;
}|{
  // the waveform of a slot's latest output, without running anything
  kind: 'waveform';
  slot: Slot;
  waveform: Waveform;
}|{
  // part of a slot's latest output, without running anything
  kind: 'region';
  slot: Slot;
  region: Region;
}|{
  // runs a module's ui_callback, such as crop's auto crop, and reports the params it changed
  kind: 'callback';
  slot: Slot;
  module: string;
  inst: string;
  param: string;
  arg: number;
}|{
  // works out the plain white balance that matches a slot's spot white balance
  kind: 'spotWhite';
  slot: Slot;
}|{
  // renders a photo in a graph of its own, leaving the one open for editing alone
  kind: 'render';
  // 0 for full size
  maxWidth: number;
  maxHeight: number;
  // also works out the plain white balance that matches the look's spot white balance
  spotWhite?: boolean;
}&Source|{
  // renders a photo at full size as a JPEG, likewise in a graph of its own
  kind: 'export';
  quality: number;
  // EXIF orientation to bake into the JPEG, since vkdt leaves the sensor's orientation alone
  orientation: number;
}&Source);

export type Response = {
  id: number;
  ok: true;
  bitmap?: ImageBitmap;
  // the waveform the request asked for, see waveform.ts
  histogram?: ImageBitmap;
  // the part of the output bitmap holds, when it's not the whole
  region?: Region;
  jpeg?: Blob;
  // every module's params after the request, which modules may change beyond what was asked
  state?: ModuleState[];
  // the size of the open image at full resolution, in the sensor's orientation
  fullWidth?: number;
  fullHeight?: number;
  // colour's white red, green, blue and exposure, see wasm_spot_white
  spotWhite?: number[];
  ms: number;
  // where the time went, in milliseconds by phase, for profiling
  timing?: Record<string, number>;
}|{
  id: number;
  ok: false;
  error: string;
};

/** The name an engine key's file has in the engine's file system, under /img. */
export function getFileName(key: string): string {
  return key.replace(/[^A-Za-z0-9_.-]/g, '_');
}

/** An edit as a vkdt config line. */
export function formatEditLine(e: Edit): string {
  return `param:${e.module}:${e.inst}:${e.name}:${e.values.join(':')}`;
}
