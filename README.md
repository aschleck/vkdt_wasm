# vkdt_wasm

[vkdt](https://github.com/hanatos/vkdt)'s processing in the browser, compiled to WebAssembly and
running on WebGPU in a worker. [rawspeed](https://github.com/darktable-org/rawspeed) is used to
decode raw files. vkdt_wasm is not affiliated with or endorsed by hanatos or the vkdt project.

This repository is Claude-slop.

* vkdt's C sources and GLSL shaders are pulled in as `@vkdt`.
  * We apply a small patch `third_party/vkdt/vkdt.patch`
  * To avoid the GPL license: our archive import deletes GPL-licensed vkdt sources and replacements
    are written in `cc/replacements`
  * `cc/webgpu` implements the Vulkan subset vkdt uses on top of WebGPU.
  * `third_party/vkdt/shaders.bzl` transpiles each compute shader to WGSL with glslang, spirv-opt,
     and naga (with some rewrites in `glsl_fix.pl` and `spv_bindings.pl`.)
  * `third_party/vkdt/module_wrap.pl` lets vkdt's dlopen'ed modules link into one binary.
* For WASM, we add several modules to `cc/modules`:
  * `i-brush` for painted masks
  * `out`: the sink whose input texture the worker presents
  * `heal`: spot removal, cloning, and healing. `inpaint` isn't WebGPU compatible.
* JS interoperability is achieved via `js/protocol.ts` and `js/engine_worker.ts`
  * A request carries a vkdt graph config, ending in `out:main`, and edits in vkdt's
  `param:<module>:<inst>:<name>:<values>` form.
  * The photo being edited lives in the `fit` and `full` slots. `render` and `export` requests
    build a graph of their own, so batch work leaves the photo being edited alone.
  * Images come back as `ImageBitmap`s copied from the sink's texture on the GPU
    (`js/present.ts`), which also draws the waveform.

## Building

```
bazel build //cc:engine //js:worker //third_party/licenses
```

Downstream JS/TS libraries can depend on `@vkdt_wasm//js`.

## Testing

```
bazel test //test:engine_test
```

This opens, edits, renders and exports a raw in headless Chrome and checks that the results agree
with each other (`test/check.js`). The engine needs WebGPU, so the test uses the machine's Chrome
and GPU and runs outside Bazel's sandbox. It finds Chrome in the usual places, or at `CHROME`:

```
bazel test //test:engine_test --test_env=CHROME=/path/to/chrome --test_env=CHROME_FLAGS="--no-sandbox"
```

The raw is a synthetic one unless `--test_env=RAW=/path/to/photo.raw` names a real one. To see the
checks and how long each request took in a browser, run `bazel run //test:serve`, optionally with
`-- /path/to/photo.raw`, and open the URL it prints.

## Licensing

vkdt_wasm is BSD-2-Clause but has a LGPL 2.1 or later dependency on rawspeed. `licenses.txt` is
provided to maintain compliance.
