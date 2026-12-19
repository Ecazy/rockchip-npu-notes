/*
 * Offline-built host harness for rknn3_dump_features().
 *
 * SAFETY: `--dry-run` and `--help` never initialize RKNN3.  Without
 * `--dry-run`, this program opens the NPU device, loads the model, and calls
 * `rknn3_dump_features()`.  That is a device operation and must be explicitly
 * authorized and frozen before use.
 *
 * SEMANTICS (rknn3_api.h L1824, C-1035): the API performs LAYER-BY-LAYER
 * execution and writes selected intermediate tensors as .npy into dump_dir.
 * It therefore does NOT reproduce a fused dual-core run and its outputs must
 * not be used to infer fused-run scheduling or completion.
 *
 * `core_mask` must be a subset of the run_core_mask given to
 * rknn3_model_init.  `dump_selector` NULL/empty/"*"/"all" dumps every op on
 * the selected cores.
 *
 * This program intentionally does not call `rknn3_run()`.
 */
#include "rknn3_api.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Config {
  std::string model;
  std::string weight;
  std::string dump_dir;
  std::string dump_selector = "*";
  uint32_t core_mask = 0;
  int32_t shape_id = 0;
  bool dry_run = false;
};

void usage(const char* argv0) {
  std::printf(
      "Usage: %s --model PATH --weight PATH --dump-dir DIR [options]\n"
      "  host harness for rknn3_dump_features (dry-run is device-free)\n"
      "  --core-mask HEX      cores to dump; must be a subset of the model run core mask\n"
      "  --dump-selector STR  NULL/empty/\"*\"/\"all\" => all ops on selected cores (default \"*\")\n"
      "  --shape-id 0         only static shape 0 is supported; nonzero is rejected\n"
      "  --dry-run            print configuration; do not initialize/run device\n"
      "  --help               show this help\n"
      "NOTE: dump_features runs layer-by-layer; results do not describe a fused run.\n",
      argv0);
}

bool parse_u32(const char* text, uint32_t* out) {
  if (!text || !*text) return false;
  char* end = nullptr;
  unsigned long v = std::strtoul(text, &end, 0);
  if (end == text || *end || v > 0xffffffffUL) return false;
  *out = static_cast<uint32_t>(v);
  return true;
}

bool parse_i32(const char* text, int32_t* out) {
  if (!text || !*text) return false;
  char* end = nullptr;
  long v = std::strtol(text, &end, 0);
  if (end == text || *end || v < INT32_MIN || v > INT32_MAX) return false;
  *out = static_cast<int32_t>(v);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    auto next = [&](const char* what) -> const char* {
      if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", what); std::exit(2); }
      return argv[++i];
    };
    if (!std::strcmp(a, "--help") || !std::strcmp(a, "-h")) { usage(argv[0]); return 0; }
    else if (!std::strcmp(a, "--model")) cfg.model = next(a);
    else if (!std::strcmp(a, "--weight")) cfg.weight = next(a);
    else if (!std::strcmp(a, "--dump-dir")) cfg.dump_dir = next(a);
    else if (!std::strcmp(a, "--dump-selector")) cfg.dump_selector = next(a);
    else if (!std::strcmp(a, "--core-mask")) { if (!parse_u32(next(a), &cfg.core_mask)) { std::fprintf(stderr, "bad --core-mask\n"); return 2; } }
    else if (!std::strcmp(a, "--shape-id")) { if (!parse_i32(next(a), &cfg.shape_id)) { std::fprintf(stderr, "bad --shape-id\n"); return 2; } }
    else if (!std::strcmp(a, "--dry-run")) cfg.dry_run = true;
    else { std::fprintf(stderr, "unknown argument: %s\n", a); usage(argv[0]); return 2; }
  }
  if (cfg.model.empty() || cfg.weight.empty() || cfg.dump_dir.empty()) {
    usage(argv[0]);
    return 2;
  }
  if (cfg.shape_id != 0) {
    std::fprintf(stderr, "only static shape 0 is supported (got %d)\n", cfg.shape_id);
    return 2;
  }
  if (cfg.dry_run) {
    std::printf(
        "{\n \"dry_run\": true,\n \"api\": \"rknn3_dump_features\",\n"
        " \"model\": \"%s\",\n \"weight\": \"%s\",\n \"dump_dir\": \"%s\",\n"
        " \"dump_selector\": \"%s\",\n \"core_mask\": \"0x%x\",\n \"shape_id\": %d,\n"
        " \"note\": \"layer-by-layer execution; no device access in dry-run\"\n}\n",
        cfg.model.c_str(), cfg.weight.c_str(), cfg.dump_dir.c_str(),
        cfg.dump_selector.c_str(), cfg.core_mask, cfg.shape_id);
    return 0;
  }
  /* ---- device path (requires explicit authorization/freeze) ---- */
  rknn3_context ctx = 0;
  int ret = rknn3_init(&ctx, nullptr);
  if (ret != RKNN3_SUCCESS) { std::fprintf(stderr, "rknn3_init failed: %d\n", ret); return ret; }
  ret = rknn3_load_model_from_path(ctx, cfg.model.c_str(), cfg.weight.c_str());
  if (ret != RKNN3_SUCCESS) { std::fprintf(stderr, "load_model failed: %d\n", ret); rknn3_destroy(ctx); return ret; }
  rknn3_config config;
  std::memset(&config, 0, sizeof(config));
  config.run_core_mask = cfg.core_mask;
  ret = rknn3_model_init(ctx, &config);
  if (ret != RKNN3_SUCCESS) { std::fprintf(stderr, "model_init(core_mask=0x%x) failed: %d\n", cfg.core_mask, ret); rknn3_destroy(ctx); return ret; }
  std::printf("calling rknn3_dump_features(dump_dir=%s, core_mask=0x%x, selector=%s)...\n",
              cfg.dump_dir.c_str(), cfg.core_mask, cfg.dump_selector.c_str());
  ret = rknn3_dump_features(ctx, nullptr, 0, nullptr, 0, cfg.dump_dir.c_str(), cfg.core_mask,
                            cfg.dump_selector.c_str());
  std::printf("rknn3_dump_features returned %d\n", ret);
  rknn3_destroy(ctx);
  return ret;
}