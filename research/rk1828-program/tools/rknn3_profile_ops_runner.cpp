/*
 * Offline-built host harness for rknn3_profile_ops().
 *
 * SAFETY: `--dry-run` and `--help` never initialize RKNN3.  Without
 * `--dry-run`, this program opens the NPU device, loads the model, and calls
 * `rknn3_profile_ops()`.  That is a device operation and must be explicitly
 * authorized and frozen before use.
 *
 * The program intentionally does not call `rknn3_run()`.  `rknn3_profile_ops`
 * performs layer-by-layer execution; its core/task/op records are not
 * evidence for the scheduling or completion behavior of a fused dual-core run.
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
  uint32_t core_mask = 0;
  uint32_t log_level = 2;
  int32_t shape_id = 0;
  bool dry_run = false;
};

void usage(const char* argv0) {
  std::printf(
      "Usage: %s --model PATH --weight PATH --core-mask HEX [options]\n"
      "  host harness for rknn3_profile_ops (dry-run is device-free)\n"
      "  --log-level 0|1|2   profile_ops verbosity (default 2)\n"
      "  --shape-id 0        only static shape 0 is supported; nonzero is rejected\n"
      "  --dry-run           print configuration; do not initialize/run device\n"
      "  --help              show this help\n",
      argv0);
}

bool parse_u32(const char* text, uint32_t* out) {
  if (text == nullptr || *text == '\0') return false;
  char* end = nullptr;
  unsigned long value = std::strtoul(text, &end, 0);
  if (end == text || *end != '\0' || value > 0xffffffffUL) return false;
  *out = static_cast<uint32_t>(value);
  return true;
}

bool parse_i32(const char* text, int32_t* out) {
  if (text == nullptr || *text == '\0') return false;
  char* end = nullptr;
  long value = std::strtol(text, &end, 0);
  if (end == text || *end != '\0' || value < INT32_MIN || value > INT32_MAX)
    return false;
  *out = static_cast<int32_t>(value);
  return true;
}

int parse_args(int argc, char** argv, Config* cfg) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need = [&](const char* name) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "%s requires a value\n", name);
        return nullptr;
      }
      return argv[++i];
    };
    if (arg == "--help" || arg == "-h") {
      usage(argv[0]);
      return 1;
    } else if (arg == "--dry-run") {
      cfg->dry_run = true;
    } else if (arg == "--model") {
      const char* v = need("--model");
      if (!v) return -1;
      cfg->model = v;
    } else if (arg == "--weight") {
      const char* v = need("--weight");
      if (!v) return -1;
      cfg->weight = v;
    } else if (arg == "--core-mask") {
      const char* v = need("--core-mask");
      if (!v || !parse_u32(v, &cfg->core_mask)) {
        std::fprintf(stderr, "invalid --core-mask\n");
        return -1;
      }
    } else if (arg == "--log-level") {
      const char* v = need("--log-level");
      if (!v || !parse_u32(v, &cfg->log_level) || cfg->log_level > 2) {
        std::fprintf(stderr, "invalid --log-level (0/1/2)\n");
        return -1;
      }
    } else if (arg == "--shape-id") {
      const char* v = need("--shape-id");
      if (!v || !parse_i32(v, &cfg->shape_id) || cfg->shape_id < 0) {
        std::fprintf(stderr, "invalid --shape-id\n");
        return -1;
      }
    } else {
      std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
      return -1;
    }
  }
  if (cfg->model.empty() || cfg->weight.empty()) {
    std::fprintf(stderr, "--model and --weight are required\n");
    return -1;
  }
  if (cfg->core_mask == 0) {
    std::fprintf(stderr, "--core-mask must be nonzero\n");
    return -1;
  }
  if (cfg->shape_id != 0) {
    std::fprintf(stderr,
                 "--shape-id=%d is not supported by this offline harness; "
                 "only static shape 0 is implemented\n",
                 cfg->shape_id);
    return -1;
  }
  return 0;
}

void print_dry_run(const Config& cfg) {
  std::printf(
      "{\n"
      " \"dry_run\": true,\n"
      " \"api\": \"rknn3_profile_ops\",\n"
      " \"model\": \"%s\",\n"
      " \"weight\": \"%s\",\n"
      " \"core_mask\": \"0x%x\",\n"
      " \"log_level\": %u,\n"
      " \"shape_id\": %d,\n"
      " \"note\": \"layer-by-layer execution; no device access in dry-run\"\n"
      "}\n",
      cfg.model.c_str(), cfg.weight.c_str(), cfg.core_mask,
      cfg.log_level, cfg.shape_id);
}

struct TensorHolder {
  std::vector<rknn3_tensor_attr> attrs;
  std::vector<rknn3_tensor> tensors;
  std::vector<rknn3_tensor_mem*> mems;
};

void release_tensors(rknn3_context ctx, TensorHolder* h) {
  for (auto* mem : h->mems) {
    if (mem != nullptr) {
      rknn3_destroy_mem(ctx, mem);
    }
  }
  h->mems.clear();
  h->tensors.clear();
  h->attrs.clear();
}

int alloc_tensor_set(rknn3_context ctx, rknn3_query_cmd cmd, uint32_t count,
                     TensorHolder* h, const char* label) {
  h->attrs.resize(count);
  h->tensors.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    std::memset(&h->attrs[i], 0, sizeof(h->attrs[i]));
    h->attrs[i].index = i;
    int ret = rknn3_query(ctx, cmd, &h->attrs[i], sizeof(h->attrs[i]));
    if (ret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "query %s attr %u failed: %d\n", label, i, ret);
      return ret;
    }
    h->tensors[i].attr = &h->attrs[i];
    h->tensors[i].mem = rknn3_create_mem(
        ctx, h->attrs[i].aligned_size, h->attrs[i].core_id,
        RKNN3_FLAG_MEMORY_CACHEABLE);
    if (h->tensors[i].mem == nullptr) {
      std::fprintf(stderr, "create_mem %s %u failed\n", label, i);
      return RKNN3_ERR_OUT_OF_MEMORY;
    }
    h->mems.push_back(h->tensors[i].mem);
    if (std::strcmp(label, "input") == 0) {
      std::memset(h->tensors[i].mem->virt_addr, 0,
                  static_cast<size_t>(h->tensors[i].mem->size));
    }
  }
  return RKNN3_SUCCESS;
}

int run_profile(const Config& cfg) {
  rknn3_context ctx = 0;
  TensorHolder inputs;
  TensorHolder outputs;
  int ret = RKNN3_SUCCESS;

  ret = rknn3_init(&ctx, nullptr);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "rknn3_init failed: %d\n", ret);
    return ret;
  }

  ret = rknn3_load_model_from_path(ctx, cfg.model.c_str(), cfg.weight.c_str());
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "rknn3_load_model_from_path failed: %d\n", ret);
    rknn3_destroy(ctx);
    return ret;
  }

  rknn3_config config;
  std::memset(&config, 0, sizeof(config));
  config.run_core_mask = cfg.core_mask;
  config.run_timeout = 0;
  ret = rknn3_model_init(ctx, &config);
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "rknn3_model_init(core_mask=0x%x) failed: %d\n",
                 cfg.core_mask, ret);
    rknn3_destroy(ctx);
    return ret;
  }

  rknn3_input_output_num io{};
  ret = rknn3_query(ctx, RKNN3_QUERY_IN_OUT_NUM, &io, sizeof(io));
  if (ret != RKNN3_SUCCESS) {
    std::fprintf(stderr, "query IN_OUT_NUM failed: %d\n", ret);
    rknn3_destroy(ctx);
    return ret;
  }
  std::printf("io: inputs=%u outputs=%u core_mask=0x%x log_level=%u\n",
              io.n_input, io.n_output, cfg.core_mask, cfg.log_level);

  ret = alloc_tensor_set(ctx, RKNN3_QUERY_INPUT_ATTR, io.n_input, &inputs, "input");
  if (ret != RKNN3_SUCCESS) {
    release_tensors(ctx, &inputs);
    rknn3_destroy(ctx);
    return ret;
  }
  ret = alloc_tensor_set(ctx, RKNN3_QUERY_OUTPUT_ATTR, io.n_output, &outputs, "output");
  if (ret != RKNN3_SUCCESS) {
    release_tensors(ctx, &outputs);
    release_tensors(ctx, &inputs);
    rknn3_destroy(ctx);
    return ret;
  }

  for (uint32_t i = 0; i < io.n_input; ++i) {
    ret = rknn3_mem_sync(ctx, inputs.tensors[i].mem,
                         RKNN3_MEMORY_SYNC_TO_DEVICE);
    if (ret != RKNN3_SUCCESS) {
      std::fprintf(stderr, "input mem sync %u failed: %d\n", i, ret);
      break;
    }
  }
  if (ret == RKNN3_SUCCESS) {
    std::printf("calling rknn3_profile_ops (log_level=%u)...\n", cfg.log_level);
    std::fflush(stdout);
    ret = rknn3_profile_ops(ctx, inputs.tensors.data(), io.n_input,
                            outputs.tensors.data(), io.n_output, cfg.log_level);
    std::printf("rknn3_profile_ops returned %d\n", ret);
  }
  if (ret == RKNN3_SUCCESS) {
    for (uint32_t i = 0; i < io.n_output; ++i) {
      int sync_ret = rknn3_mem_sync(ctx, outputs.tensors[i].mem,
                                    RKNN3_MEMORY_SYNC_FROM_DEVICE);
      if (sync_ret != RKNN3_SUCCESS) {
        std::fprintf(stderr, "output mem sync %u failed: %d\n", i, sync_ret);
        ret = sync_ret;
        break;
      }
    }
  }

  release_tensors(ctx, &outputs);
  release_tensors(ctx, &inputs);
  rknn3_destroy(ctx);
  return ret;
}

}  // namespace

int main(int argc, char** argv) {
  Config cfg;
  int parsed = parse_args(argc, argv, &cfg);
  if (parsed == 1) return 0;
  if (parsed != 0) return 2;
  if (cfg.dry_run) {
    print_dry_run(cfg);
    return 0;
  }
  int ret = run_profile(cfg);
  return ret == RKNN3_SUCCESS ? 0 : 1;
}
