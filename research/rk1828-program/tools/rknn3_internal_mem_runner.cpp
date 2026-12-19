// Host-side reader for RKNN3 (RK1828) INTERNAL memory.
//
// Why: the C layer (our own RV32 program driving a real vendor container) is
// blocked on "busy bit never falls back", and every registered observation
// channel is blind to what the DPU actually wrote into internal memory.  The
// runtime exposes a host-side path that leaves NORMAL fused execution in place:
// rknn3_config.user_mem_internal + rknn3_set_internal_mem() let the caller own
// the per-core internal buffers, so the caller can read them back after (or
// during) an ordinary rknn3_run().
//
// Ordering is forced by the runtime, not chosen here:
//   * rknn3_query(RKNN3_QUERY_CORE_NUMBER) demands a 4-byte buffer
//     ("size = 64, expect 4!"), and
//   * the per-core sizes only exist after rknn3_model_init, so the allocation
//     sizes come from RKNN3_QUERY_ALLOCATION_INFO (exactly core_num structs,
//     as the vendor samples do) and set_internal_mem runs after model_init.
//
// SAFETY: --help and --dry-run call no rknn3_* entry point.  Every other
// invocation programs the NPU: it is a device operation that needs a written
// pass/fail predicate plus a health baseline before and after.
//
// Header references (local copy of rknn3_api.h):
//   user_mem_internal         :514      set_internal_mem        :1477
//   core_mem_size             :408      allocation_info         :559
//   mem_sync                  :1409     create_mem              :1383
#include "rknn3_api.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Options {
  std::string model;
  std::string weight;
  std::string inputs;
  std::string out_dir;
  uint32_t core_mask = 0;
  uint32_t input_fill = 0;
  uint32_t internal_fill = 0x7fc0;
  uint32_t runs = 1;
  uint32_t watch_us = 0;      // 0 = do not sample internal mem during the run
  uint32_t internal_read_repeats = 1;
  uint64_t internal_size = 0; // 0 = take the size from RKNN3_QUERY_ALLOCATION_INFO
  bool user_internal = false; // the single variable against the stock path
  bool internal_noncache = false;
  bool sync_internal_fill = false;
  bool no_run = false;        // control arm: allocate + dump without rknn3_run
  std::string internal_read = "sync";  // sync | none | range-half
  bool dry_run = false;
};

void usage(const char* argv0) {
  std::printf(
      "Usage: %s --model PATH --weight PATH --inputs LIST --out-dir DIR --core-mask HEX [options]\n"
      "  host-side reader for RKNN3 internal memory (dry-run is device-free)\n"
      "  --inputs a.bin[,b.bin]  raw bytes memcpy'd into each input tensor\n"
      "  --input-fill HEX        pre-fill word for inputs/outputs/internal (default 0)\n"
      "  --runs N                inference repetitions (default 1)\n"
      "  --user-internal         own the per-core internal memory\n"
      "                          (config.user_mem_internal = 1 + set_internal_mem)\n"
      "  --internal-size N       force the per-core internal size instead of the\n"
      "                          RKNN3_QUERY_ALLOCATION_INFO value\n"
      "  --internal-noncache     allocate internal mem NON-cacheable\n"
      "  --internal-fill HEX     uint16 internal prefill (default 0x7fc0)\n"
      "  --sync-internal-fill    upload the internal prefill before inference\n"
      "  --watch-us N            sample 4 windows of core0 internal mem every N us\n"
      "                          during the run; N=1 spins without sleeping\n"
      "  --no-run                control arm: allocate and dump, never call rknn3_run\n"
      "  --internal-read MODE    sync (default) | none | range-half\n"
      "  --internal-read-repeats N  1..3 synchronized readbacks after each completed run\n"
      "                          none: dump without any mem_sync; range-half: sync only the\n"
      "                          upper half first. Both discriminate a mapped view from a copy.\n"
      "  --dry-run               print the plan; no rknn3_* call, no device access\n"
      "  --help                  show this help\n",
      argv0);
}

bool parse_u32(const char* text, uint32_t* out) {
  if (text == nullptr || *text == '\0') return false;
  char* end = nullptr;
  unsigned long v = std::strtoul(text, &end, 0);
  if (end == text || *end != '\0' || v > 0xffffffffUL) return false;
  *out = static_cast<uint32_t>(v);
  return true;
}

bool parse_u64(const char* text, uint64_t* out) {
  if (text == nullptr || *text == '\0') return false;
  char* end = nullptr;
  unsigned long long v = std::strtoull(text, &end, 0);
  if (end == text || *end != '\0') return false;
  *out = static_cast<uint64_t>(v);
  return true;
}

int parse_args(int argc, char** argv, Options* o) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&](const char* what) -> const char* {
      if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", what); return nullptr; }
      return argv[++i];
    };
    if (a == "--help" || a == "-h") { usage(argv[0]); return 1; }
    else if (a == "--dry-run") o->dry_run = true;
    else if (a == "--user-internal") o->user_internal = true;
    else if (a == "--internal-noncache") o->internal_noncache = true;
    else if (a == "--sync-internal-fill") o->sync_internal_fill = true;
    else if (a == "--internal-fill") {
      const char* value = next("--internal-fill");
      if (!value || !parse_u32(value, &o->internal_fill) || o->internal_fill > 0xffff) {
        std::fprintf(stderr, "--internal-fill requires a uint16 value\n");
        return -1;
      }
    }
    else if (a == "--no-run") o->no_run = true;
    else if (a == "--internal-read-repeats") {
      const char* value = next("--internal-read-repeats");
      if (!value || !parse_u32(value, &o->internal_read_repeats) ||
          o->internal_read_repeats < 1 || o->internal_read_repeats > 3) {
        std::fprintf(stderr, "--internal-read-repeats requires 1..3\n");
        return -1;
      }
    }
    else if (a == "--internal-read") {
      const char* v = next("--internal-read");
      if (!v) return -1;
      if (std::strcmp(v, "sync") && std::strcmp(v, "none") && std::strcmp(v, "range-half")) {
        std::fprintf(stderr, "--internal-read must be sync, none or range-half\n");
        return -1;
      }
      o->internal_read = v;
    }
    else if (a == "--model") { const char* v = next("--model"); if (!v) return -1; o->model = v; }
    else if (a == "--weight") { const char* v = next("--weight"); if (!v) return -1; o->weight = v; }
    else if (a == "--inputs") { const char* v = next("--inputs"); if (!v) return -1; o->inputs = v; }
    else if (a == "--out-dir") { const char* v = next("--out-dir"); if (!v) return -1; o->out_dir = v; }
    else if (a == "--core-mask") { const char* v = next("--core-mask"); if (!v || !parse_u32(v, &o->core_mask)) { std::fprintf(stderr, "bad --core-mask\n"); return -1; } }
    else if (a == "--input-fill") { const char* v = next("--input-fill"); if (!v || !parse_u32(v, &o->input_fill)) { std::fprintf(stderr, "bad --input-fill\n"); return -1; } }
    else if (a == "--runs") { const char* v = next("--runs"); if (!v || !parse_u32(v, &o->runs) || o->runs == 0) { std::fprintf(stderr, "bad --runs\n"); return -1; } }
    else if (a == "--watch-us") { const char* v = next("--watch-us"); if (!v || !parse_u32(v, &o->watch_us)) { std::fprintf(stderr, "bad --watch-us\n"); return -1; } }
    else if (a == "--internal-size") { const char* v = next("--internal-size"); if (!v || !parse_u64(v, &o->internal_size)) { std::fprintf(stderr, "bad --internal-size\n"); return -1; } }
    else { std::fprintf(stderr, "unknown argument: %s\n", a.c_str()); usage(argv[0]); return -1; }
  }
  if (o->model.empty() || o->weight.empty() || o->inputs.empty() || o->out_dir.empty()) {
    std::fprintf(stderr, "--model/--weight/--inputs/--out-dir are required\n");
    return -1;
  }
  if (o->core_mask == 0) { std::fprintf(stderr, "--core-mask is required\n"); return -1; }
  if (o->internal_size != 0 && !o->user_internal) {
    std::fprintf(stderr, "--internal-size only applies with --user-internal\n");
    return -1;
  }
  if ((o->sync_internal_fill || o->internal_fill != 0x7fc0) && !o->user_internal) {
    std::fprintf(stderr, "internal prefill options require --user-internal\n");
    return -1;
  }
  if (o->internal_read_repeats > 1 && (!o->user_internal || o->internal_read != "sync")) {
    std::fprintf(stderr, "readback repetitions require --user-internal and sync reads\n");
    return -1;
  }
  return 0;
}

std::vector<std::string> split_list(const std::string& s) {
  std::vector<std::string> out;
  size_t start = 0;
  while (start <= s.size()) {
    size_t comma = s.find(',', start);
    std::string tok = s.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
    if (!tok.empty()) out.push_back(tok);
    if (comma == std::string::npos) break;
    start = comma + 1;
  }
  return out;
}

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream fh(path, std::ios::binary);
  if (!fh) throw std::runtime_error("cannot open " + path);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(fh), std::istreambuf_iterator<char>());
}

void write_file(const std::string& path, const void* data, size_t bytes) {
  std::ofstream fh(path, std::ios::binary);
  if (!fh) throw std::runtime_error("cannot write " + path);
  fh.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

void print_word_stats(const char* label, const void* data, size_t bytes, uint16_t sentinel) {
  const uint16_t* w = static_cast<const uint16_t*>(data);
  const size_t n = bytes / 2;
  size_t nonzero = 0, kept_sentinel = 0, nan_like = 0;
  for (size_t i = 0; i < n; ++i) {
    if (w[i] != 0) ++nonzero;
    if (w[i] == sentinel) ++kept_sentinel;
    if ((w[i] & 0x7c00u) == 0x7c00u && (w[i] & 0x03ffu) != 0) ++nan_like;
  }
  std::printf("{\"%s\": {\"bytes\": %zu, \"u16_words\": %zu, \"nonzero\": %zu, "
              "\"sentinel_kept\": %zu, \"nan_like\": %zu, \"head\": [",
              label, bytes, n, nonzero, kept_sentinel, nan_like);
  for (size_t i = 0; i < (n < 8 ? n : 8); ++i) std::printf("%s\"0x%04x\"", i ? ", " : "", w[i]);
  std::printf("]}}\n");
}

struct TensorSet {
  std::vector<rknn3_tensor_attr> attrs;
  std::vector<rknn3_tensor> tensors;
  std::vector<rknn3_tensor_mem*> mems;
};

void release_set(rknn3_context ctx, TensorSet* s) {
  for (auto* m : s->mems) if (m) rknn3_destroy_mem(ctx, m);
  s->mems.clear(); s->tensors.clear(); s->attrs.clear();
}

int alloc_set(rknn3_context ctx, rknn3_query_cmd cmd, uint32_t count, uint16_t fill,
              TensorSet* s, const char* label) {
  s->attrs.resize(count);
  s->tensors.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    std::memset(&s->attrs[i], 0, sizeof(s->attrs[i]));
    s->attrs[i].index = i;
    int ret = rknn3_query(ctx, cmd, &s->attrs[i], sizeof(s->attrs[i]));
    if (ret != RKNN3_SUCCESS) { std::fprintf(stderr, "query %s attr %u: %d\n", label, i, ret); return ret; }
    s->tensors[i].attr = &s->attrs[i];
    s->tensors[i].mem = rknn3_create_mem(ctx, s->attrs[i].aligned_size, s->attrs[i].core_id,
                                         RKNN3_FLAG_MEMORY_CACHEABLE);
    if (s->tensors[i].mem == nullptr) { std::fprintf(stderr, "create_mem %s %u failed\n", label, i); return RKNN3_ERR_OUT_OF_MEMORY; }
    s->mems.push_back(s->tensors[i].mem);
    std::printf("{\"tensor\": {\"kind\": \"%s\", \"index\": %u, \"n_dims\": %u, \"shape\": [", label, i,
                s->attrs[i].n_dims);
    for (uint32_t d = 0; d < s->attrs[i].n_dims && d < RKNN3_MAX_DIMS; ++d)
      std::printf("%s%u", d ? ", " : "", s->attrs[i].shape[d]);
    std::printf("], \"dtype\": %d, \"layout\": %d, \"aligned_size\": %llu, \"n_elems\": %u, \"core_id\": %d}}\n",
                static_cast<int>(s->attrs[i].dtype), static_cast<int>(s->attrs[i].layout),
                static_cast<unsigned long long>(s->attrs[i].aligned_size), s->attrs[i].n_elems,
                s->attrs[i].core_id);
    uint16_t* w = static_cast<uint16_t*>(s->tensors[i].mem->virt_addr);
    const size_t n = static_cast<size_t>(s->tensors[i].mem->size) / 2;
    for (size_t k = 0; k < n; ++k) w[k] = fill;
  }
  return RKNN3_SUCCESS;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);  // a crash must not swallow the step trace
  Options o;
  const int parsed = parse_args(argc, argv, &o);
  if (parsed == 1) return 0;
  if (parsed != 0) { usage(argv[0]); return 2; }

  if (o.dry_run) {
    std::printf(
        "{\n \"dry_run\": true,\n \"api\": \"rknn3_set_internal_mem\",\n"
        " \"model\": \"%s\",\n \"weight\": \"%s\",\n \"inputs\": \"%s\",\n \"out_dir\": \"%s\",\n"
        " \"core_mask\": \"0x%x\",\n \"user_internal\": %s,\n \"internal_size\": %llu,\n"
        " \"internal_flags\": \"%s\",\n \"runs\": %u,\n \"watch_us\": %u,\n \"no_run\": %s,\n"
        " \"internal_fill\": \"0x%04x\",\n \"sync_internal_fill\": %s,\n"
        " \"internal_read_repeats\": %u,\n"
        " \"plan\": [\"init\", \"load_model\", \"model_init(user_mem_internal=%d)\","
        " \"query CORE_NUMBER (4 bytes)\", \"query ALLOCATION_INFO (core_num structs)\","
        " \"create_mem(internal)+set_internal_mem if user_internal\","
        " \"query IN_OUT_NUM+attrs\", \"fill+sync inputs\", \"run\","
        " \"sync+dump outputs and internal\", \"destroy\"],\n"
        " \"note\": \"normal fused execution is preserved; dry-run touches no device\"\n}\n",
        o.model.c_str(), o.weight.c_str(), o.inputs.c_str(), o.out_dir.c_str(), o.core_mask,
        o.user_internal ? "true" : "false", static_cast<unsigned long long>(o.internal_size),
        o.internal_noncache ? "non-cacheable" : "cacheable", o.runs, o.watch_us,
        o.no_run ? "true" : "false", o.internal_fill,
        o.sync_internal_fill ? "true" : "false", o.internal_read_repeats, o.user_internal ? 1 : 0);
    return 0;
  }

  fs::create_directories(o.out_dir);
  const std::vector<std::string> input_paths = split_list(o.inputs);

  rknn3_context ctx = 0;
  TensorSet inputs, outputs;
  std::vector<rknn3_tensor_mem*> internal;
  int ret = RKNN3_SUCCESS;

  auto fail = [](const char* what, int code) {
    std::fprintf(stderr, "%s failed: %d\n", what, code);
    return code;
  };
  auto cleanup = [&]() {
    release_set(ctx, &inputs);
    release_set(ctx, &outputs);
    for (auto* m : internal) if (m) rknn3_destroy_mem(ctx, m);
    if (ctx) rknn3_destroy(ctx);
  };

  std::printf("{\"step\": \"init\"}\n");
  ret = rknn3_init(&ctx, nullptr);
  if (ret != RKNN3_SUCCESS) return fail("rknn3_init", ret);

  std::printf("{\"step\": \"load_model\"}\n");
  ret = rknn3_load_model_from_path(ctx, o.model.c_str(), o.weight.c_str());
  if (ret != RKNN3_SUCCESS) { cleanup(); return fail("load_model", ret); }

  rknn3_sdk_version ver{};
  if (rknn3_query(ctx, RKNN3_QUERY_SDK_VERSION, &ver, sizeof(ver)) == RKNN3_SUCCESS)
    std::printf("{\"sdk\": {\"api\": \"%s\", \"drv\": \"%s\"}}\n",
                std::string(ver.api_version).c_str(), std::string(ver.drv_version).c_str());

  rknn3_config config;
  std::memset(&config, 0, sizeof(config));
  config.run_core_mask = o.core_mask;
  config.run_timeout = 0;
  config.user_mem_internal = o.user_internal ? 1 : 0;
  std::printf("{\"step\": \"model_init\", \"user_mem_internal\": %d, \"core_mask\": \"0x%x\"}\n",
              config.user_mem_internal, o.core_mask);
  ret = rknn3_model_init(ctx, &config);
  if (ret != RKNN3_SUCCESS) { cleanup(); return fail("model_init", ret); }

  std::printf("{\"step\": \"query_core_number\"}\n");
  uint32_t n_core = 0;
  ret = rknn3_query(ctx, RKNN3_QUERY_CORE_NUMBER, &n_core, sizeof(n_core));
  if (ret != RKNN3_SUCCESS) { cleanup(); return fail("query CORE_NUMBER", ret); }
  if (n_core == 0 || n_core > 32) { cleanup(); return fail("query CORE_NUMBER(range)", -1); }
  std::printf("{\"core_number\": %u}\n", n_core);

  std::printf("{\"step\": \"query_allocation_info\"}\n");
  std::vector<rknn3_allocation_info> alloc(n_core);
  std::memset(alloc.data(), 0, alloc.size() * sizeof(alloc[0]));
  ret = rknn3_query(ctx, RKNN3_QUERY_ALLOCATION_INFO, alloc.data(), sizeof(alloc[0]) * n_core);
  if (ret != RKNN3_SUCCESS) { cleanup(); return fail("query ALLOCATION_INFO", ret); }
  for (uint32_t i = 0; i < n_core; ++i) {
    const auto& a = alloc[i];
    std::printf("{\"allocation\": {\"core_id\": %d, \"command\": {\"size\": %llu, \"phys\": \"0x%llx\", \"fd\": %d},"
                " \"weight\": {\"size\": %llu}, \"internal\": {\"size\": %llu, \"phys\": \"0x%llx\", \"virt\": \"%p\", \"fd\": %d},"
                " \"kvcache\": {\"size\": %llu}}}\n",
                a.core_id, static_cast<unsigned long long>(a.command_mem.size),
                static_cast<unsigned long long>(a.command_mem.phys_addr), a.command_mem.fd,
                static_cast<unsigned long long>(a.weight_mem.size),
                static_cast<unsigned long long>(a.internal_mem.size),
                static_cast<unsigned long long>(a.internal_mem.phys_addr), a.internal_mem.virt_addr,
                a.internal_mem.fd, static_cast<unsigned long long>(a.kvcache_mem.size));
  }

  if (o.user_internal) {
    std::printf("{\"step\": \"create_internal_mem\"}\n");
    const auto flags = o.internal_noncache ? RKNN3_FLAG_MEMORY_NON_CACHEABLE
                                           : RKNN3_FLAG_MEMORY_CACHEABLE;
    for (uint32_t i = 0; i < n_core; ++i) {
      uint64_t size = o.internal_size != 0 ? o.internal_size : alloc[i].internal_mem.size;
      if (size == 0) {
        std::printf("{\"note\": \"no internal size for core %d\", \"core_id\": %d}\n", i, alloc[i].core_id);
        continue;
      }
      rknn3_tensor_mem* m = rknn3_create_mem(ctx, size, alloc[i].core_id, flags);
      if (m == nullptr) { cleanup(); return fail("create_mem(internal)", RKNN3_ERR_OUT_OF_MEMORY); }
      uint16_t* w = static_cast<uint16_t*>(m->virt_addr);
      for (size_t index = 0; index < size / 2; ++index) w[index] = static_cast<uint16_t>(o.internal_fill);
      internal.push_back(m);
      std::printf("{\"internal_mem\": {\"core_id\": %d, \"size\": %llu, \"virt\": \"%p\", \"phys\": \"0x%llx\","
                  " \"fd\": %d, \"prefill\": \"0x%04x\"}}\n",
                  m->core_id, static_cast<unsigned long long>(m->size), m->virt_addr,
                  static_cast<unsigned long long>(m->phys_addr), m->fd, o.internal_fill);
    }
    if (internal.empty()) { cleanup(); return fail("internal mem allocation", -1); }
    ret = rknn3_set_internal_mem(ctx, internal.data(), static_cast<uint32_t>(internal.size()));
    std::printf("{\"step\": \"set_internal_mem\", \"ret\": %d, \"n_core\": %zu}\n", ret, internal.size());
    if (ret != RKNN3_SUCCESS) { cleanup(); return fail("set_internal_mem", ret); }
    if (o.sync_internal_fill) {
      for (auto* memory : internal) {
        ret = rknn3_mem_sync(ctx, memory, RKNN3_MEMORY_SYNC_TO_DEVICE);
        std::printf("{\"internal_prefill_sync\": {\"core_id\": %d, \"ret\": %d, \"bytes\": %llu}}\n",
                    memory->core_id, ret, static_cast<unsigned long long>(memory->size));
        if (ret != RKNN3_SUCCESS) { cleanup(); return fail("mem_sync(internal prefill)", ret); }
      }
    }
  }

  std::printf("{\"step\": \"query_in_out_num\"}\n");
  rknn3_input_output_num io{};
  ret = rknn3_query(ctx, RKNN3_QUERY_IN_OUT_NUM, &io, sizeof(io));
  if (ret != RKNN3_SUCCESS) { cleanup(); return fail("query IN_OUT_NUM", ret); }
  if (io.n_input != input_paths.size()) {
    std::fprintf(stderr, "model declares %u inputs, --inputs lists %zu\n", io.n_input, input_paths.size());
    cleanup();
    return 3;
  }

  std::printf("{\"step\": \"alloc_tensors\"}\n");
  ret = alloc_set(ctx, RKNN3_QUERY_INPUT_ATTR, io.n_input, static_cast<uint16_t>(o.input_fill), &inputs, "input");
  if (ret == RKNN3_SUCCESS)
    ret = alloc_set(ctx, RKNN3_QUERY_OUTPUT_ATTR, io.n_output, static_cast<uint16_t>(o.input_fill), &outputs, "output");
  if (ret != RKNN3_SUCCESS) { cleanup(); return fail("alloc tensors", ret); }

  for (size_t i = 0; i < input_paths.size(); ++i) {
    const auto payload = read_file(input_paths[i]);
    const uint64_t cap = inputs.attrs[i].aligned_size;
    if (payload.size() > cap) {
      std::fprintf(stderr, "input %zu has %zu bytes > aligned_size %llu\n", i, payload.size(),
                   static_cast<unsigned long long>(cap));
      cleanup();
      return 3;
    }
    std::memcpy(inputs.mems[i]->virt_addr, payload.data(), payload.size());
    std::printf("{\"input\": {\"index\": %zu, \"bytes\": %zu, \"aligned_size\": %llu}}\n", i,
                payload.size(), static_cast<unsigned long long>(cap));
    ret = rknn3_mem_sync(ctx, inputs.mems[i], RKNN3_MEMORY_SYNC_TO_DEVICE);
    if (ret != RKNN3_SUCCESS) { cleanup(); return fail("mem_sync(input)", ret); }
  }

  int exit_code = 0;
  for (uint32_t run = 0; run < o.runs && exit_code == 0; ++run) {
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> samples{0}, changes{0};
    std::thread watcher;
    // Four 64-byte windows spread over the arena: a single head window can miss
    // writes that land elsewhere, and one window cannot distinguish a stale
    // cached view from an untouched region.
    constexpr size_t kWindow = 64;
    constexpr size_t kWindows = 4;
    std::array<size_t, kWindows> offs{};
    const rknn3_tensor_mem* watch_mem = internal.empty() ? nullptr : internal.front();
    if (o.watch_us > 0 && watch_mem != nullptr) {
      const size_t size = static_cast<size_t>(watch_mem->size);
      std::array<std::array<uint8_t, kWindow>, kWindows> last{};
      for (size_t w = 0; w < kWindows; ++w) {
        offs[w] = (size / kWindows) * w;
        if (offs[w] + kWindow > size) offs[w] = size > kWindow ? size - kWindow : 0;
        std::memcpy(last[w].data(), static_cast<const uint8_t*>(watch_mem->virt_addr) + offs[w], kWindow);
      }
      watcher = std::thread([&]() {
        std::array<std::array<uint8_t, kWindow>, kWindows> now{};
        while (!stop.load(std::memory_order_relaxed)) {
          for (size_t w = 0; w < kWindows; ++w) {
            const uint8_t* src = static_cast<const uint8_t*>(watch_mem->virt_addr) + offs[w];
            std::memcpy(now[w].data(), src, kWindow);
            ++samples;
            if (std::memcmp(now[w].data(), last[w].data(), kWindow) != 0) { ++changes; last[w] = now[w]; }
          }
          if (o.watch_us > 1) std::this_thread::sleep_for(std::chrono::microseconds(o.watch_us));
        }
      });
    }

    std::printf("{\"step\": \"%s\", \"index\": %u}\n", o.no_run ? "no_run" : "run", run);
    const auto t0 = std::chrono::steady_clock::now();
    if (!o.no_run)
      ret = rknn3_run(ctx, inputs.tensors.data(), io.n_input, outputs.tensors.data(), io.n_output);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    stop.store(true);
    if (watcher.joinable()) watcher.join();
    std::printf("{\"run\": {\"index\": %u, \"no_run\": %s, \"ret\": %d, \"ms\": %.3f, \"watch\": {\"samples\": %llu,"
                " \"head_changes\": %llu}}}\n",
                run, o.no_run ? "true" : "false", ret, ms, static_cast<unsigned long long>(samples.load()),
                static_cast<unsigned long long>(changes.load()));
    if (ret != RKNN3_SUCCESS) { exit_code = ret; break; }

    for (size_t i = 0; i < outputs.mems.size(); ++i) {
      ret = rknn3_mem_sync(ctx, outputs.mems[i], RKNN3_MEMORY_SYNC_FROM_DEVICE);
      if (ret != RKNN3_SUCCESS) { exit_code = ret; break; }
      char name[96];
      std::snprintf(name, sizeof(name), "run%u-output%zu.bin", run, i);
      write_file((fs::path(o.out_dir) / name).string(), outputs.mems[i]->virt_addr,
                 static_cast<size_t>(outputs.mems[i]->size));
      std::printf("{\"output\": {\"run\": %u, \"index\": %zu, \"file\": \"%s\", \"bytes\": %llu,"
                  " \"aligned_size\": %llu}}\n",
                  run, i, name, static_cast<unsigned long long>(outputs.mems[i]->size),
                  static_cast<unsigned long long>(outputs.attrs[i].aligned_size));
      print_word_stats("output_stats", outputs.mems[i]->virt_addr,
                       static_cast<size_t>(outputs.mems[i]->size), static_cast<uint16_t>(o.input_fill));
    }
    if (exit_code != 0) break;

    for (size_t i = 0; i < internal.size(); ++i) {
      for (uint32_t read_index = 0; read_index < o.internal_read_repeats; ++read_index) {
        const uint64_t total = internal[i]->size;
        if (o.internal_read == "sync") {
          ret = rknn3_mem_sync(ctx, internal[i], RKNN3_MEMORY_SYNC_FROM_DEVICE);
        } else if (o.internal_read == "range-half") {
          ret = rknn3_mem_sync_range(ctx, internal[i], RKNN3_MEMORY_SYNC_FROM_DEVICE,
                                     total / 2, total - total / 2);
        } else {
          ret = RKNN3_SUCCESS;  // deliberately no sync: a mapped view must already show data
        }
        std::printf("{\"internal_read\": {\"mode\": \"%s\", \"ret\": %d, \"bytes\": %llu}}\n",
                    o.internal_read.c_str(), ret, static_cast<unsigned long long>(total));
        if (ret != RKNN3_SUCCESS) { exit_code = ret; break; }
        char name[96];
        std::snprintf(name, sizeof(name), "run%u-internal-core%d.bin", run, internal[i]->core_id);
        if (read_index > 0)
          std::snprintf(name, sizeof(name), "run%u-internal-core%d-read%u.bin", run, internal[i]->core_id, read_index);
        write_file((fs::path(o.out_dir) / name).string(), internal[i]->virt_addr,
                   static_cast<size_t>(internal[i]->size));
        std::printf("{\"internal_dump\": {\"run\": %u, \"read_index\": %u, \"core_id\": %d, \"file\": \"%s\", \"bytes\": %llu}}\n",
                    run, read_index, internal[i]->core_id, name,
                    static_cast<unsigned long long>(internal[i]->size));
        print_word_stats("internal_stats", internal[i]->virt_addr,
                         static_cast<size_t>(internal[i]->size), static_cast<uint16_t>(o.internal_fill));
        const uint8_t* raw = static_cast<const uint8_t*>(internal[i]->virt_addr);
        const size_t half = static_cast<size_t>(internal[i]->size) / 2;
        print_word_stats("internal_stats_lower_half", raw, half, static_cast<uint16_t>(o.internal_fill));
        print_word_stats("internal_stats_upper_half", raw + half,
                         static_cast<size_t>(internal[i]->size) - half, static_cast<uint16_t>(o.internal_fill));
      }
      if (exit_code != 0) break;
    }
  }

  cleanup();
  std::printf("{\"done\": true, \"exit\": %d}\n", exit_code);
  return exit_code;
}
