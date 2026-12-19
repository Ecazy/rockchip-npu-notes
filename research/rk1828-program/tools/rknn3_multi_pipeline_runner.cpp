// Native client for 1/2 independent fixed E43 pipelines; one global run.
#include "rknn3_api.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
constexpr size_t kCapacity = 9216;
constexpr size_t kLogical = 8960;


static std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("cannot read input " + path);
  const auto size = file.tellg();
  if (size != static_cast<std::streamoff>(kCapacity))
    throw std::runtime_error("native input must contain exactly 9216 bytes");
  std::vector<uint8_t> data(kCapacity);
  file.seekg(0);
  if (!file.read(reinterpret_cast<char*>(data.data()), data.size()))
    throw std::runtime_error("short input file");
  return data;
}

static void write_file(const fs::path& path, const void* data, size_t size) {
  std::ofstream file(path, std::ios::binary);
  if (!file.write(static_cast<const char*>(data), size))
    throw std::runtime_error("cannot write output " + path.string());
}

struct Holder {
  std::vector<rknn3_tensor_attr> attrs;
  std::vector<rknn3_tensor> tensors;
};

static void check(int code, const char* operation) {
  if (code != RKNN3_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(code));
  }
}

static void allocate(rknn3_context context, Holder& holder, uint32_t count, bool input, uint32_t stages) {
  const size_t output_capacity = (8960 * stages + 64 + 511) / 512 * 512;
  holder.attrs.resize(count);
  holder.tensors.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    auto& attr = holder.attrs[i];
    std::memset(&attr, 0, sizeof(attr));
    attr.index = i;
    check(rknn3_query(context, input ? RKNN3_QUERY_INPUT_ATTR : RKNN3_QUERY_OUTPUT_ATTR,
                      &attr, sizeof(attr)), "query tensor attr");
    if (attr.dtype != RKNN3_TENSOR_FLOAT16 || attr.aligned_size > (input ? kCapacity : output_capacity))
      throw std::runtime_error("unsupported native dtype/capacity");
    const uint32_t expected_input[] = {1, 1, 20, 14, 16};
    const uint32_t expected_output[] = {1, 16 * stages, 20, 14};
    const uint32_t* shape = input ? expected_input : expected_output;
    const uint32_t dims = input ? 5 : 4;
    const auto layout = input ? RKNN3_TENSOR_NC1HWC2 : RKNN3_TENSOR_NCHW;
    if (attr.layout != layout || attr.n_dims != dims ||
        !std::equal(shape, shape + dims, attr.shape))
      throw std::runtime_error("unsupported native layout/shape");
    auto& tensor = holder.tensors[i];
    tensor.attr = &attr;
    tensor.mem = rknn3_create_mem(context, input ? kCapacity : output_capacity, attr.core_id, RKNN3_FLAG_MEMORY_CACHEABLE);
    if (!tensor.mem || !tensor.mem->virt_addr || tensor.mem->size < (input ? kCapacity : output_capacity))
      throw std::runtime_error("create_mem failed or returned undersized memory");
    if (input) std::memset(tensor.mem->virt_addr, 0, tensor.mem->size);
    else {
      auto* data = static_cast<uint16_t*>(tensor.mem->virt_addr);
      std::fill(data, data + tensor.mem->size / sizeof(uint16_t), uint16_t{0x7e00});
    }
    std::printf("native %s[%u]: dtype=%d layout=%d core=%d aligned=%llu allocated=%llu\n",
                input ? "input" : "output", i, int(attr.dtype), int(attr.layout), attr.core_id,
                static_cast<unsigned long long>(attr.aligned_size),
                static_cast<unsigned long long>(tensor.mem->size));
  }
}

int main(int argc, char** argv) {
  std::string model_path, weight_path, inputs_arg, output_dir;
  uint32_t core_mask = 0;
  uint32_t stages = 0;
  bool dry_run = false;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string key = argv[i];
      if (key == "--dry-run") { dry_run = true; continue; }
      if (i + 1 >= argc) throw std::runtime_error("missing option value");
      const std::string value = argv[++i];
      if (key == "--model") model_path = value;
      else if (key == "--weight") weight_path = value;
      else if (key == "--inputs") inputs_arg = value;
      else if (key == "--out-dir") output_dir = value;
      else if (key == "--stages") {
        size_t used = 0;
        const auto parsed = std::stoul(value, &used, 0);
        if (used != value.size() || parsed < 1 || parsed > 8)
          throw std::runtime_error("stages must be 1..8");
        stages = static_cast<uint32_t>(parsed);
      }
      else if (key == "--core-mask") {
        size_t used = 0;
        const auto parsed = std::stoul(value, &used, 0);
        if (used != value.size() || parsed == 0 || parsed > UINT32_MAX)
          throw std::runtime_error("invalid core mask");
        core_mask = static_cast<uint32_t>(parsed);
      } else throw std::runtime_error("unknown option " + key);
    }
    if (model_path.empty() || weight_path.empty() || inputs_arg.empty() ||
        output_dir.empty() || core_mask == 0 || stages == 0)
      throw std::runtime_error("model/weight/inputs/out-dir/core-mask required");
    std::vector<std::vector<uint8_t>> data;
    for (size_t pos = 0; pos <= inputs_arg.size();) {
      const auto end = inputs_arg.find('#', pos);
      data.push_back(read_file(inputs_arg.substr(pos, end == std::string::npos ? end : end - pos)));
      if (end == std::string::npos) break;
      pos = end + 1;
    }
    if (data.size() < 1 || data.size() > 2) throw std::runtime_error("requires one or two native inputs");
    if (dry_run) {
      std::printf("DRY_RUN stages=%u input_capacity=%zu output_capacity=%u; no RKNN3 calls\n",
                  stages, kCapacity, (8960 * stages + 64 + 511) / 512 * 512);
      return 0;
    }
    rknn3_context context = 0;
    Holder inputs, outputs;
    bool invoked = false;
    bool run_ok = false;
    try {
      check(rknn3_init(&context, nullptr), "init");
      check(rknn3_load_model_from_path(context, model_path.c_str(), weight_path.c_str()), "load");
      rknn3_config config{};
      config.run_core_mask = core_mask;
      check(rknn3_model_init(context, &config), "model_init");
      rknn3_input_output_num counts{};
      check(rknn3_query(context, RKNN3_QUERY_IN_OUT_NUM, &counts, sizeof(counts)), "query counts");
      if (counts.n_input != data.size() || counts.n_output != data.size())
        throw std::runtime_error("unexpected model I/O counts");
      allocate(context, inputs, counts.n_input, true, stages);
      allocate(context, outputs, counts.n_output, false, stages);
      for (size_t i = 0; i < data.size(); ++i) {
        std::memcpy(inputs.tensors[i].mem->virt_addr, data[i].data(), data[i].size());
        check(rknn3_mem_sync(context, inputs.tensors[i].mem, RKNN3_MEMORY_SYNC_TO_DEVICE), "input sync");
      }
      for (auto& tensor : outputs.tensors)
        check(rknn3_mem_sync(context, tensor.mem, RKNN3_MEMORY_SYNC_TO_DEVICE), "poison sync");
      std::fflush(stdout);
      invoked = true;
      const auto start = std::chrono::steady_clock::now();
      const int ret = rknn3_run(context, inputs.tensors.data(), counts.n_input,
                                 outputs.tensors.data(), counts.n_output);
      const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now() - start).count();
      std::printf("API_RUN_RET=%d ELAPSED_US=%lld\n", ret, static_cast<long long>(elapsed));
      std::fflush(stdout);
      check(ret, "run");
      run_ok = true;
      fs::create_directories(output_dir);
      std::ofstream meta(fs::path(output_dir) / "native.json");
      meta << "{\"api_run_ret\":0,\"elapsed_us\":" << elapsed
           << ",\"input_logical_bytes\":" << kLogical << ",\"stages\":" << stages << ",\"output_logical_bytes\":" << (8960 * stages) << ",\"inputs\":[";
      for (size_t i = 0; i < inputs.tensors.size(); ++i) {
        auto* mem = inputs.tensors[i].mem;
        check(rknn3_mem_sync(context, mem, RKNN3_MEMORY_SYNC_FROM_DEVICE), "input readback");
        write_file(fs::path(output_dir) / ("input-after-" + std::to_string(i) + ".bin"), mem->virt_addr, mem->size);
        if (i) meta << ',';
        meta << "{\"size\":" << mem->size << ",\"core_id\":" << inputs.attrs[i].core_id << '}';
      }
      meta << "],\"outputs\":[";
      for (size_t i = 0; i < outputs.tensors.size(); ++i) {
        auto* mem = outputs.tensors[i].mem;
        check(rknn3_mem_sync(context, mem, RKNN3_MEMORY_SYNC_FROM_DEVICE), "output readback");
        write_file(fs::path(output_dir) / ("output-" + std::to_string(i) + ".bin"), mem->virt_addr, mem->size);
        if (i) meta << ',';
        meta << "{\"size\":" << mem->size << ",\"core_id\":" << outputs.attrs[i].core_id << '}';
      }
      meta << "]}\n";
      meta.close();
      for (auto& tensor : outputs.tensors) rknn3_destroy_mem(context, tensor.mem);
      for (auto& tensor : inputs.tensors) rknn3_destroy_mem(context, tensor.mem);
      rknn3_destroy(context);
      return 0;
    } catch (...) {
      // Never infer DMA quiescence from a failed run or explicitly free its buffers.
      if (!invoked || run_ok) {
        for (auto& tensor : outputs.tensors) if (tensor.mem) rknn3_destroy_mem(context, tensor.mem);
        for (auto& tensor : inputs.tensors) if (tensor.mem) rknn3_destroy_mem(context, tensor.mem);
        if (context) rknn3_destroy(context);
      }
      throw;
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "native_io: %s\n", error.what());
    return 5;
  }
}
