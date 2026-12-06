// The C API the browser calls. An image is opened the way vkdt's command line exporter runs it
// (see src/cli/main.c), with a sink whose input the worker reads as a texture instead of a module
// that writes a file (see modules/out), and the graph stays alive afterwards so parameter edits
// only rerun what vkdt's GUI would.

#include <emscripten.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "core/log.h"
#include "pipe/global.h"
#include "pipe/graph-io.h"
#include "pipe/graph.h"
#include "pipe/module.h"
#include "pipe/modules/api.h"
#include "pipe/modules/matrices.h"
#include "qvk/qvk.h"
#include "vulkan_webgpu.h"

// Graphs stay open in slots. The first two are the photo being edited, one that fits the screen
// and one at full resolution for zooming past it, so that zooming switches between them rather
// than rebuilding either. The last is for one-off renders such as exports and thumbnails, which
// leave the other two alone.
#define WASM_SLOTS 3
#define WASM_FIT 0
#define WASM_FULL 1
#define WASM_SCRATCH 2
// at least as many as a graph has modules
#define WASM_MODULES 128
// What a crop module's commit_params made of its automatic crop and rotation, see _run_sizing.
typedef struct wasm_crop_t {
  int resolved;
  float crop[4], rotate;
} wasm_crop_t;

typedef struct wasm_slot_t {
  dt_graph_t graph;
  int open;
  // demosaics at half size, and the method each module asked for before, see _halve
  int halved;
  int32_t method[WASM_MODULES];
  // The output's size at full resolution over its size while halved. This isn't quite 2, because
  // modules that trim a fixed number of pixels trim as many from the half size image.
  double full_scale[2];
  wasm_crop_t crop[WASM_MODULES];
  // what it was built from, see wasm_open
  char *path, *cfg;
  int max_wd, max_ht;
} wasm_slot_t;
static wasm_slot_t slots[WASM_SLOTS];
// wasm_state_json's result, its length and its allocation
static char *json;
static size_t json_len, json_cap;

// The slot whose graph the full slot uses. A raw too small for _halve fits the screen at full
// resolution, and then one graph serves as both rather than two that only differ in name.
static int full = WASM_FULL;

static wasm_slot_t *_slot(int slot) {
  if(slot == WASM_FULL) slot = full;
  return slot >= 0 && slot < WASM_SLOTS && slots[slot].open ? slots + slot : NULL;
}

EMSCRIPTEN_KEEPALIVE
int wasm_init(void) {
  dt_log_init(s_log_err);
  if(dt_pipe_global_init()) return 1;
  if(qvk_init(0, -1, 0, 0, 0)) return 2;
  return 0;
}

// demosaic's method that bins each 2x2 block into a pixel
#define HALF_SIZE 2

/**
 * Switches every demosaic in g to half size when the output fits in half the raw's size, keeping
 * the methods they had in method by module. Returns whether it did.
 *
 * This is the only way a graph renders smaller than the raw. i-raw marks its size hard_fwd and
 * demosaic passes that on, which beats the hard_bck size out asks for (see dt_roi_stronger), so
 * everything after demosaic runs at its size and out gets that too.
 */
static int _halve(dt_graph_t *g, int32_t *method, int max_wd, int max_ht, int *full_size) {
  const int raw = dt_module_get(g, dt_token("i-raw"), dt_token("main"));
  const int out = dt_module_get(g, dt_token("out"), dt_token("main"));
  // only works out sizes, and i-raw keeps the raw it reads for the run after
  if(max_wd <= 0 || max_ht <= 0 || raw < 0 || out < 0 || dt_graph_run(g, s_graph_run_roi))
    return 0;
  const dt_roi_t *roi = &g->module[raw].connector[0].roi;
  if(2 * max_wd > roi->full_wd || 2 * max_ht > roi->full_ht) return 0;
  full_size[0] = g->module[out].connector[0].roi.full_wd;
  full_size[1] = g->module[out].connector[0].roi.full_ht;
  for(int m = 0; m < g->num_modules && m < WASM_MODULES; m++) {
    dt_module_t *mod = g->module + m;
    if(mod->name != dt_token("demosaic")) continue;
    int32_t *p =
        (int32_t *)dt_module_param_int(mod, dt_module_get_param(mod->so, dt_token("method")));
    if(method) method[m] = p[0];
    p[0] = HALF_SIZE;
  }
  return 1;
}

static int _run(dt_graph_t *graph, dt_graph_run_t flags) {
  return dt_graph_run(graph, flags | s_graph_run_record_cmd_buf | s_graph_run_wait_done);
}

/**
 * Runs g with flags that make vkdt work out its sizes.
 *
 * crop's defaults stand for the whole image at the raw's orientation, less a margin of three
 * pixels at the size it runs at, and its commit_params writes what that came to back into the
 * params. Sizing from those gives another margin than sizing from the defaults did, so the
 * defaults go back first wherever the params are still what commit_params wrote.
 */
static VkResult _run_sizing(dt_graph_t *g, dt_graph_run_t flags, wasm_crop_t *crops) {
  const float auto_crop[4] = {1.0f, 3.0f, 3.0f, 7.0f}, auto_rotate = 1337.0f;
  for(int m = 0; m < g->num_modules && m < WASM_MODULES; m++) {
    dt_module_t *mod = g->module + m;
    if(mod->name != dt_token("crop")) continue;
    float *crop = (float *)dt_module_param_float(mod, dt_module_get_param(mod->so, dt_token("crop")));
    float *rotate =
        (float *)dt_module_param_float(mod, dt_module_get_param(mod->so, dt_token("rotate")));
    if(crops[m].resolved && !memcmp(crop, crops[m].crop, sizeof(crops[m].crop))
       && rotate[0] == crops[m].rotate) {
      memcpy(crop, auto_crop, sizeof(auto_crop));
      rotate[0] = auto_rotate;
    }
    crops[m].resolved = rotate[0] == auto_rotate;
  }
  const VkResult res = _run(g, flags);
  for(int m = 0; m < g->num_modules && m < WASM_MODULES; m++) {
    dt_module_t *mod = g->module + m;
    if(mod->name != dt_token("crop") || !crops[m].resolved) continue;
    memcpy(crops[m].crop,
           dt_module_param_float(mod, dt_module_get_param(mod->so, dt_token("crop"))),
           sizeof(crops[m].crop));
    crops[m].rotate =
        dt_module_param_float(mod, dt_module_get_param(mod->so, dt_token("rotate")))[0];
  }
  return res;
}

// Reads each of the newline separated config lines in lines that start with prefix, or all of
// them without one.
static void _read_lines(dt_graph_t *g, const char *lines, const char *prefix) {
  char *copy = strdup(lines ? lines : "");
  char *save;
  for(char *l = strtok_r(copy, "\n", &save); l; l = strtok_r(NULL, "\n", &save)) {
    if(prefix && strncmp(l, prefix, strlen(prefix))) continue;
    if(dt_graph_read_config_line(g, l)) dt_log(s_log_pipe | s_log_err, "bad config line '%s'", l);
  }
  free(copy);
}

/**
 * Builds a graph from graph_cfg, as vkdt's dt_graph_export does for a graph that ends in a sink
 * named main, and runs it. extra holds config lines to apply over it, and disabled the
 * module:inst of modules to bypass, each newline separated.
 *
 * With reuse, g is already built from the same graph_cfg and keeps its modules, so i-raw keeps
 * the decoded raw and wvk keeps every result the change doesn't reach. Its params go back to
 * where building would have left them before extra applies.
 */
static VkResult _build(dt_graph_t *g, int reuse, const char *path, int max_wd, int max_ht,
                       const char *graph_cfg, const char *extra, const char *disabled,
                       int *halved, int32_t *method, double *full_scale, wasm_crop_t *crops) {
  if(reuse) {
    for(int m = 0; m < g->num_modules; m++) dt_module_reset_params(g->module + m);
    _read_lines(g, graph_cfg, "param:");
  } else {
    // first, so that the caller can always clean up
    dt_graph_init(g, s_queue_compute);
    // vkdt reads graphs from files
    FILE *f = fopen("/graph.cfg", "wb");
    if(!f) return VK_ERROR_INITIALIZATION_FAILED;
    fputs(graph_cfg, f);
    fclose(f);
    if(dt_graph_read_config_ascii(g, "/graph.cfg")) return VK_INCOMPLETE;
    // resources such as the raw resolve against the image's directory
    dt_graph_set_searchpath(g, path);
  }
  const int raw = dt_module_get(g, dt_token("i-raw"), dt_token("main"));
  const char *slash = strrchr(path, '/');
  if(raw < 0 || dt_module_set_param_string(g->module + raw, dt_token("filename"),
                                           slash ? slash + 1 : path))
    return VK_INCOMPLETE;
  _read_lines(g, extra, NULL);
  for(int m = 0; m < g->num_modules; m++) g->module[m].disabled = 0;
  char *off = strdup(disabled ? disabled : "");
  char *save;
  for(char *l = strtok_r(off, "\n", &save); l; l = strtok_r(NULL, "\n", &save)) {
    char *inst = strchr(l, ':');
    if(!inst) continue;
    *inst++ = 0;
    const int m = dt_module_get(g, dt_token(l), dt_token(inst));
    if(m >= 0) g->module[m].disabled = 1;
  }
  free(off);
  for(int m = 0; m < g->num_modules; m++) dt_module_keyframe_post_update(g->module + m);
  const int out = dt_module_get(g, dt_token("out"), dt_token("main"));
  if(out < 0) return VK_INCOMPLETE;
  g->module[out].connector[0].max_wd = max_wd;
  g->module[out].connector[0].max_ht = max_ht;
  g->frame = 0;
  int full_size[2];
  *halved = _halve(g, method, max_wd, max_ht, full_size);
  const VkResult res = _run_sizing(g, s_graph_run_all, crops);
  const dt_roi_t *roi = &g->module[out].connector[0].roi;
  if(*halved && roi->full_wd > 0 && roi->full_ht > 0) {
    full_scale[0] = (double)full_size[0] / roi->full_wd;
    full_scale[1] = (double)full_size[1] / roi->full_ht;
  }
  return res;
}

static int _same(const char *a, const char *b) { return a && b && !strcmp(a, b); }

static void _close(wasm_slot_t *s) {
  if(s->open) dt_graph_cleanup(&s->graph);
  s->open = 0;
}

/**
 * Opens the raw at path in slot with graph_cfg, a vkdt graph whose input is i-raw:main and whose
 * output is out:main, and renders it to fit within max_wd by max_ht, 0 for full size. extra
 * holds newline separated vkdt config lines, such as "param:colour:01:exposure:1.0", applied over
 * it, and disabled the newline separated module:inst of modules to bypass. The graph stays open
 * until wasm_close or until another raw opens in its slot. Opening another raw at full size
 * also closes the fit slot.
 */
EMSCRIPTEN_KEEPALIVE
int wasm_open(int slot, const char *path, int max_wd, int max_ht, const char *graph_cfg,
             const char *extra, const char *disabled) {
  if(slot < 0 || slot >= WASM_SLOTS) return VK_ERROR_INITIALIZATION_FAILED;
  // A graph of another photo only holds memory. The full size one stays until this photo opens
  // at full size, because its graph then takes over the textures, which costs far less than
  // setting up new ones.
  if(slot == WASM_FULL && !_same(slots[WASM_FIT].path, path)) _close(slots + WASM_FIT);
  const wasm_slot_t *fit = slots + WASM_FIT;
  if(slot == WASM_FULL) {
    full = fit->open && !fit->halved ? WASM_FIT : WASM_FULL;
    if(full == WASM_FIT) {
      _close(slots + WASM_FULL);
      slot = WASM_FIT;
      // the size it has, at which it stays unhalved
      max_wd = fit->max_wd;
      max_ht = fit->max_ht;
    }
  }
  wasm_slot_t *s = slots + slot;
  const int reuse = s->open && _same(s->path, path) && _same(s->cfg, graph_cfg)
      && s->max_wd == max_wd && s->max_ht == max_ht;
  if(!reuse) _close(s);
  s->open = 0;
  const VkResult res = _build(&s->graph, reuse, path, max_wd, max_ht, graph_cfg, extra, disabled,
                              &s->halved, s->method, s->full_scale, s->crop);
  if(res != VK_SUCCESS) {
    dt_graph_cleanup(&s->graph);
    return res;
  }
  s->open = 1;
  free(s->path);
  free(s->cfg);
  s->path = strdup(path);
  s->cfg = strdup(graph_cfg);
  s->max_wd = max_wd;
  s->max_ht = max_ht;
  if(slot == WASM_FIT && s->halved) full = WASM_FULL;
  return res;
}

EMSCRIPTEN_KEEPALIVE
void wasm_close(int slot) {
  // the fit slot's graph isn't the full slot's to close
  if(slot == WASM_FULL && full != WASM_FULL) return;
  if(slot >= 0 && slot < WASM_SLOTS) _close(slots + slot);
}

// Sets a parameter from colon separated values and adds the run flags vkdt's GUI would use for
// the change (see src/gui/dragkey.h) to flags. Unknown parameters are ignored.
static void _set_param(dt_graph_t *graph, const char *module, const char *inst, const char *name,
                      char *values, dt_graph_run_t *flags) {
  const int m = dt_module_get(graph, dt_token(module), dt_token(inst));
  if(m < 0) return;
  dt_module_t *mod = graph->module + m;
  const int p = dt_module_get_param(mod->so, dt_token(name));
  if(p < 0) return;
  const dt_ui_param_t *param = mod->so->param[p];

  // the first value before the edit, which check_params reads as the param's type
  union { float f; int32_t i; } oldval = {0};
  int i = 0;
  char *save;
  if(param->type == dt_token("string")) {
    snprintf((char *)(mod->param + param->offset), param->cnt, "%s", values);
    values = NULL;
  }
  for(char *v = values ? strtok_r(values, ":", &save) : NULL; v && i < param->cnt;
      v = strtok_r(NULL, ":", &save), i++) {
    if(param->type == dt_token("float")) {
      float *f = (float *)(mod->param + param->offset);
      if(i == 0) oldval.f = f[0];
      f[i] = strtof(v, NULL);
    } else if(param->type == dt_token("int")) {
      int32_t *n = (int32_t *)(mod->param + param->offset);
      if(i == 0) oldval.i = n[0];
      n[i] = atoi(v);
    }
  }

  *flags |= s_graph_run_record_cmd_buf;
  if(mod->so->check_params) *flags |= mod->so->check_params(mod, p, 0, &oldval);
  // These change the size of the image, so vkdt's GUI reruns everything for them. See
  // render_darkroom.h.
  const dt_token_t w = param->widget.type;
  if(w == dt_token("crop") || w == dt_token("pers") || w == dt_token("straight"))
    *flags |= s_graph_run_all;
}

/**
 * Sets several parameters of the graph in slot and reruns it once. Each line of edits is a vkdt
 * config line, param:module:inst:name:values, as wasm_open's extra takes.
 */
EMSCRIPTEN_KEEPALIVE
int wasm_set_params(int slot, const char *edits) {
  wasm_slot_t *s = _slot(slot);
  if(!s) return 1;
  dt_graph_t *graph = &s->graph;
  char *copy = strdup(edits);
  dt_graph_run_t flags = 0;
  char *save;
  for(char *line = strtok_r(copy, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
    // param, module, inst, name, and then the values, which keep their colons
    char *fields[5] = {0};
    int n = 0;
    for(char *f = line; f && n < 5; n++) {
      fields[n] = f;
      f = n < 4 ? strchr(f, ':') : NULL;
      if(f) *f++ = 0;
    }
    if(n < 5 || strcmp(fields[0], "param")) continue;
    _set_param(graph, fields[1], fields[2], fields[3], fields[4], &flags);
    // a crop that was asked for stays as it is, even where it matches the automatic one
    const int m = dt_module_get(graph, dt_token(fields[1]), dt_token(fields[2]));
    if(m >= 0 && m < WASM_MODULES && !strcmp(fields[1], "crop")
       && (!strcmp(fields[3], "crop") || !strcmp(fields[3], "rotate")))
      s->crop[m].resolved = 0;
  }
  free(copy);
  if(s->halved) {
    // an edit to the method is the one to report, see wasm_state_json
    for(int m = 0; m < graph->num_modules && m < WASM_MODULES; m++) {
      dt_module_t *mod = graph->module + m;
      if(mod->name != dt_token("demosaic")) continue;
      int32_t *p =
          (int32_t *)dt_module_param_int(mod, dt_module_get_param(mod->so, dt_token("method")));
      if(p[0] != HALF_SIZE) s->method[m] = p[0];
      p[0] = HALF_SIZE;
    }
  }
  return flags & s_graph_run_roi ? _run_sizing(graph, flags, s->crop) : _run(graph, flags);
}

static void _json(const char *format, ...) {
  va_list args;
  va_start(args, format);
  char *s;
  if(vasprintf(&s, format, args) < 0) s = NULL;
  va_end(args);
  if(!s) return;
  const size_t n = strlen(s);
  if(json_len + n + 1 > json_cap) {
    json_cap = 2 * (json_len + n + 1);
    json = realloc(json, json_cap);
  }
  memcpy(json + json_len, s, n + 1);
  json_len += n;
  free(s);
}

static void _json_string(const char *s) {
  _json("\"");
  for(const char *c = s; *c; c++) {
    if(*c == '"' || *c == '\\') _json("\\%c", *c);
    else if((unsigned char)*c < 0x20) _json("\\u%04x", *c);
    else _json("%c", *c);
  }
  _json("\"");
}

/**
 * Describes every module of the graph in slot: its parameters, their widgets from params.ui, and
 * their current values.
 */
EMSCRIPTEN_KEEPALIVE
const char *wasm_state_json(int slot) {
  wasm_slot_t *s = _slot(slot);
  dt_graph_t *graph = s ? &s->graph : NULL;
  json_len = 0;
  _json("[");
  for(int m = 0; s && m < graph->num_modules; m++) {
    dt_module_t *mod = graph->module + m;
    if(!mod->so || mod->name == 0) continue;
    _json("%s{\"module\":\"%" PRItkn "\",\"inst\":\"%" PRItkn "\",\"params\":[", m ? "," : "",
          dt_token_str(mod->name), dt_token_str(mod->inst));
    for(int p = 0; p < mod->so->num_params; p++) {
      const dt_ui_param_t *param = mod->so->param[p];
      _json("%s{\"name\":\"%" PRItkn "\",\"type\":\"%" PRItkn "\",\"cnt\":%d,", p ? "," : "",
            dt_token_str(param->name), dt_token_str(param->type), param->cnt);
      _json("\"widget\":\"%" PRItkn "\",\"min\":%g,\"max\":%g,", dt_token_str(param->widget.type),
            param->widget.min, param->widget.max);
      // the widget only applies while param grpid has value grp, and likewise for tabs, and shows
      // as many components as param cntid says
      _json("\"grpid\":%d,\"grp\":%d,\"tabid\":%d,\"tab\":%d,\"cntid\":%d,\"label\":",
            param->widget.grpid, param->widget.grp, param->widget.tabid, param->widget.tab,
            param->widget.cntid);
      _json_string(param->long_name ? param->long_name : "");
      _json(",\"options\":[");
      const dt_token_t w = param->widget.type;
      if((w == dt_token("combo") || w == dt_token("bitmask") || w == dt_token("btngrid")
          || w == dt_token("tabs")) && param->widget.data) {
        int k = 0;
        for(const char *o = param->widget.data; *o; o += strlen(o) + 1, k++) {
          if(k) _json(",");
          _json_string(o);
        }
      }
      _json("],\"value\":[");
      // Long arrays, such as i-brush's strokes or colour's rbmap, mostly end in unused zeros.
      int cnt = param->cnt;
      if(cnt > 16 && param->type != dt_token("string")) {
        const uint32_t *bits = (const uint32_t *)(mod->param + param->offset);
        while(cnt > 1 && !bits[cnt - 1]) cnt--;
      }
      // a halved graph's demosaic reports the method the look has, see _halve
      if(s->halved && mod->name == dt_token("demosaic") && param->name == dt_token("method")
         && m < WASM_MODULES) {
        _json("%d", s->method[m]);
        cnt = 0;
      }
      for(int i = 0; i < cnt; i++) {
        if(param->type == dt_token("float"))
          _json("%s%g", i ? "," : "", ((float *)(mod->param + param->offset))[i]);
        else if(param->type == dt_token("int"))
          _json("%s%d", i ? "," : "", ((int32_t *)(mod->param + param->offset))[i]);
      }
      _json("],\"default\":[");
      for(int i = 0; i < (param->cnt < 16 ? param->cnt : 16); i++) {
        if(param->type == dt_token("float")) _json("%s%g", i ? "," : "", param->val[i]);
        else if(param->type == dt_token("int")) _json("%s%d", i ? "," : "", param->vali[i]);
      }
      _json("]}");
    }
    _json("]}");
  }
  _json("]");
  return json;
}

/**
 * Describes the image the graph in slot last rendered. out gets the id library_wvk.js knows its
 * texture by, its width and height, and then the width and height it would have at full
 * resolution. Returns 0 on success.
 */
EMSCRIPTEN_KEEPALIVE
int wasm_output(int slot, int32_t *out) {
  wasm_slot_t *s = _slot(slot);
  if(!s) return 1;
  dt_graph_t *graph = &s->graph;
  for(int n = 0; n < graph->num_nodes; n++) {
    const dt_node_t *node = graph->node + n;
    if(node->module->name != dt_token("out") || node->module->inst != dt_token("main")) continue;
    const dt_connector_image_t *img = dt_graph_connector_image(graph, n, 0, 0, graph->double_buffer);
    if(!img) return 2;
    const dt_roi_t *roi = &node->connector[0].roi;
    out[0] = wvk_image_texture(img->image);
    out[1] = roi->wd;
    out[2] = roi->ht;
    out[3] = roi->full_wd;
    out[4] = roi->full_ht;
    if(s->halved) {
      out[3] = (int)(roi->full_wd * s->full_scale[0] + 0.5);
      out[4] = (int)(roi->full_ht * s->full_scale[1] + 0.5);
    }
    return out[0] ? 0 : 2;
  }
  return 2;
}

static void _mul3(const float m[9], const float v[3], float out[3]) {
  for(int j = 0; j < 3; j++) out[j] = m[3 * j] * v[0] + m[3 * j + 1] * v[1] + m[3 * j + 2] * v[2];
}

/**
 * Works out the white and exposure for colour:01 that balance white as pick:01's spot does in
 * the graph in slot, so
 * that the balance carries over to photos without that spot. out gets the white's red, green and
 * blue, then the exposure. Returns 0 on success.
 */
EMSCRIPTEN_KEEPALIVE
int wasm_spot_white(int slot, float *out) {
  wasm_slot_t *s = _slot(slot);
  if(!s) return 1;
  dt_graph_t *graph = &s->graph;
  const int pm = dt_module_get(graph, dt_token("pick"), dt_token("01"));
  const int cm = dt_module_get(graph, dt_token("colour"), dt_token("01"));
  if(pm < 0 || cm < 0) return 2;
  dt_module_t *pick = graph->module + pm, *colour = graph->module + cm;

  // pick only writes what it measured into its params while grabbing
  int32_t *grab = (int32_t *)dt_module_param_int(pick, dt_module_get_param(pick->so, dt_token("grab")));
  *grab = 1;
  pick->flags |= s_module_request_write_sink;
  const int res = _run(graph, s_graph_run_record_cmd_buf);
  *grab = 0;
  pick->flags = 0;
  if(res) return 3;

  // Spot white balance runs cat16(rgb, picked, mul) in colour's main-impl.glsl, where picked is
  // the spot in rec2020 with green at 1 and mul is colour's white with green at 1. CAT16 scales
  // cone responses by dst / src, with cones c(x) = M16 * rec2020_to_xyz * x, so the plain white
  // balance cat16(rgb, 1, w) matches when
  // c(w) / c(1) = c(mul) / c(picked)
  // => w = c^-1(c(1) * c(mul) / c(picked))
  // Colour normalises w to green 1, so the rest of w's green goes into exposure.
  const float *spot = dt_module_param_float(pick, dt_module_get_param(pick->so, dt_token("picked")));
  const float *white = dt_module_param_float(colour, dt_module_get_param(colour->so, dt_token("white")));
  const float exposure =
      dt_module_param_float(colour, dt_module_get_param(colour->so, dt_token("exposure")))[0];
  if(!(spot[1] > 0.0f) || !(white[1] > 0.0f)) return 4;

  const float m16[] = matrix_cat16_M, m16i[] = matrix_cat16_Mi;
  const float to_xyz[] = matrix_rec2020_to_xyz, from_xyz[] = matrix_xyz_to_rec2020;
  float picked[3], mul[3] = {white[0] / white[1], 1.0f, white[2] / white[1]}, one[3] = {1, 1, 1};
  // colour marks its own output as rec2020, so the camera's matrix is on its input
  const dt_image_params_t *input = dt_module_get_input_img_param(graph, colour, dt_token("input"));
  if(!input) return 6;
  _mul3(input->cam_to_rec2020, spot, picked);
  const float green = picked[1];
  if(!(green > 0.0f)) return 7;
  for(int k = 0; k < 3; k++) picked[k] /= green;

  float xyz[3], c_one[3], c_mul[3], c_picked[3], c_w[3], w[3];
  _mul3(to_xyz, one, xyz);
  _mul3(m16, xyz, c_one);
  _mul3(to_xyz, mul, xyz);
  _mul3(m16, xyz, c_mul);
  _mul3(to_xyz, picked, xyz);
  _mul3(m16, xyz, c_picked);
  for(int k = 0; k < 3; k++) c_w[k] = c_one[k] * c_mul[k] / c_picked[k];
  _mul3(m16i, c_w, xyz);
  _mul3(from_xyz, xyz, w);
  if(!(w[1] > 0.0f)) return 5;

  out[0] = w[0] / w[1];
  out[1] = 1.0f;
  out[2] = w[2] / w[1];
  out[3] = exposure + log2f(w[1]);
  return 0;
}

/**
 * Runs a module's ui_callback with arg, such as crop's auto crop with an aspect ratio. These
 * change params from the last run's state and don't rerun the graph.
 */
EMSCRIPTEN_KEEPALIVE
int wasm_ui_callback(int slot, const char *module, const char *inst, const char *param, float arg) {
  wasm_slot_t *s = _slot(slot);
  if(!s) return 1;
  dt_graph_t *graph = &s->graph;
  const int m = dt_module_get(graph, dt_token(module), dt_token(inst));
  if(m < 0 || !graph->module[m].so->ui_callback) return 2;
  graph->module[m].so->ui_callback(graph->module + m, dt_token(param), arg);
  return 0;
}

/** Dispatches that ran and were skipped since the last call, ran in the high 16 bits. */
EMSCRIPTEN_KEEPALIVE
int wasm_dispatch_stats(void) {
  uint32_t ran, skipped;
  wvk_dispatch_stats(&ran, &skipped);
  return (int)((ran << 16) | (skipped & 0xffff));
}
