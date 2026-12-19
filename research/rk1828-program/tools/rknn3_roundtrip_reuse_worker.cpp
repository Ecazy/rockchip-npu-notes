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
#include <iostream>
#include <sstream>
#include <unistd.h>

namespace fs = std::filesystem;
constexpr size_t kCapacity = 9216;
constexpr size_t kLogical = 8960;
constexpr size_t kRootOutputCapacity = 18432;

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

static void allocate(rknn3_context context, Holder& holder, uint32_t count, bool input) {
  holder.attrs.resize(count);
  holder.tensors.resize(count);
  for (uint32_t i = 0; i < count; ++i) {
    auto& attr = holder.attrs[i];
    std::memset(&attr, 0, sizeof(attr));
    attr.index = i;
    check(rknn3_query(context, input ? RKNN3_QUERY_INPUT_ATTR : RKNN3_QUERY_OUTPUT_ATTR,
                      &attr, sizeof(attr)), "query tensor attr");
    if (attr.dtype != RKNN3_TENSOR_FLOAT16)
      throw std::runtime_error("unsupported native dtype");
    size_t capacity = kCapacity;
    if (input) {
      const uint32_t shape[] = {1, 1, 20, 14, 16};
      if (attr.layout != RKNN3_TENSOR_NC1HWC2 || attr.n_dims != 5 ||
          !std::equal(shape, shape + 5, attr.shape))
        throw std::runtime_error("unsupported input shape/layout");
    } else {
      if (attr.layout != RKNN3_TENSOR_NCHW || attr.n_dims != 4 ||
          attr.shape[0] != 1 || (attr.shape[1] != 16 && attr.shape[1] != 32) ||
          attr.shape[2] != 20 || attr.shape[3] != 14)
        throw std::runtime_error("unsupported output shape/layout");
      capacity = attr.shape[1] == 32 ? kRootOutputCapacity : kCapacity;
    }
    if (attr.aligned_size > capacity)
      throw std::runtime_error("tensor capacity too small");
    auto& tensor = holder.tensors[i];
    tensor.attr = &attr;
    tensor.mem = rknn3_create_mem(context, capacity, attr.core_id, RKNN3_FLAG_MEMORY_CACHEABLE);
    if (!tensor.mem || !tensor.mem->virt_addr || tensor.mem->size < (capacity))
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

struct Job { std::vector<uint8_t> input[2]; };

static std::vector<Job> load_jobs(const std::string& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot read job list");
  std::vector<Job> jobs;
  std::string line;
  while (std::getline(file, line)) {
    const auto tab = line.find('\t');
    if (tab == std::string::npos || line.find('\t', tab + 1) != std::string::npos)
      throw std::runtime_error("job line must have exactly two tab-separated input paths");
    jobs.push_back({{read_file(line.substr(0, tab)), read_file(line.substr(tab + 1))}});
  }
  if (jobs.empty() || jobs.size() > 64) throw std::runtime_error("job count outside 1..64");
  return jobs;
}

static std::string identity(rknn3_context context, const Holder& inputs, const Holder& outputs) {
  std::ostringstream stream;
  stream << "\"pid\":" << getpid() << ",\"context\":" << context
         << ",\"init_count\":1,\"model_load_count\":1,\"tensor_alloc_count\":4,\"bindings\":[";
  bool first = true;
  for (const Holder* holder : {&inputs, &outputs}) {
    for (const auto& tensor : holder->tensors) {
      const auto* mem = tensor.mem;
      if (!first) stream << ',';
      first = false;
      stream << "{\"mem_object\":" << reinterpret_cast<uintptr_t>(mem)
             << ",\"virt\":" << reinterpret_cast<uintptr_t>(mem->virt_addr)
             << ",\"phys\":" << mem->phys_addr << ",\"buffer_id\":" << mem->buffer_id
             << ",\"fd\":" << mem->fd << ",\"size\":" << mem->size << ",\"core_id\":" << mem->core_id << '}';
    }
  }
  stream << ']';
  return stream.str();
}

static void event(const std::string& json) {
  std::cout << "\nRK1828_REUSE_EVENT " << json << std::endl;
}

int main(int argc, char** argv) {
  try {
    std::string model, weight, job_list, output_dir;
    uint32_t mask = 0;
    bool dry_run = false;
    for (int i = 1; i < argc; ++i) {
      const std::string key = argv[i];
      if (key == "--dry-run") { dry_run = true; continue; }
      if (i + 1 >= argc) throw std::runtime_error("missing option value");
      const std::string value = argv[++i];
      if (key == "--model") model = value;
      else if (key == "--weight") weight = value;
      else if (key == "--job-list") job_list = value;
      else if (key == "--out-dir") output_dir = value;
      else if (key == "--core-mask") {
        size_t used = 0;
        const auto parsed = std::stoul(value, &used, 0);
        if (used != value.size() || parsed != 3) throw std::runtime_error("requires core mask 3");
        mask = static_cast<uint32_t>(parsed);
      } else throw std::runtime_error("unknown option");
    }
    if (model.empty() || weight.empty() || job_list.empty() || output_dir.empty() || mask != 3)
      throw std::runtime_error("model/weight/job-list/out-dir/core-mask required");
    const auto jobs = load_jobs(job_list);
    if (dry_run) {
      std::printf("DRY_RUN reuse_jobs=%zu; no RKNN3 calls\n", jobs.size());
      return 0;
    }
    rknn3_context context = 0;
    Holder inputs, outputs;
    check(rknn3_init(&context, nullptr), "init");
    check(rknn3_load_model_from_path(context, model.c_str(), weight.c_str()), "load");
    rknn3_config config{};config.run_core_mask = mask;
    check(rknn3_model_init(context, &config), "model_init");
    rknn3_input_output_num counts{};
    check(rknn3_query(context, RKNN3_QUERY_IN_OUT_NUM, &counts, sizeof(counts)), "counts");
    if (counts.n_input != 2 || counts.n_output != 2) throw std::runtime_error("requires two inputs and outputs");
    allocate(context, inputs, 2, true);allocate(context, outputs, 2, false);
    if (outputs.attrs[0].shape[1] != 32 || outputs.attrs[1].shape[1] != 16)
      throw std::runtime_error("requires roundtrip output channels 32/16");
    const auto initial_identity = identity(context, inputs, outputs);
    event("{\"event\":\"READY\",\"jobs\":" + std::to_string(jobs.size()) + ',' + initial_identity + '}');
    size_t next = 0;
    std::string command;
    while (std::getline(std::cin, command)) {
      if (command == "CLOSE") {
        // Explicitly requested only after the parent has a successful post-run health.
        for (auto& tensor : outputs.tensors) rknn3_destroy_mem(context, tensor.mem);
        for (auto& tensor : inputs.tensors) rknn3_destroy_mem(context, tensor.mem);
        rknn3_destroy(context);
        event("{\"event\":\"CLOSED\",\"run_call_count\":" + std::to_string(next) + '}');
        return 0;
      }
      if (command != "RUN " + std::to_string(next) || next >= jobs.size())
        throw std::runtime_error("nonsequential or duplicate RUN command");
      for (size_t i = 0; i < 2; ++i) {
        std::memcpy(inputs.tensors[i].mem->virt_addr, jobs[next].input[i].data(), kCapacity);
        check(rknn3_mem_sync(context, inputs.tensors[i].mem, RKNN3_MEMORY_SYNC_TO_DEVICE), "input sync");
        auto* data = static_cast<uint16_t*>(outputs.tensors[i].mem->virt_addr);
        std::fill(data, data + outputs.tensors[i].mem->size / 2, uint16_t{0x7e00});
        check(rknn3_mem_sync(context, outputs.tensors[i].mem, RKNN3_MEMORY_SYNC_TO_DEVICE), "poison sync");
      }
      const auto start = std::chrono::steady_clock::now();
      const int ret = rknn3_run(context, inputs.tensors.data(), 2, outputs.tensors.data(), 2);
      const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count();
      std::printf("API_RUN_RET=%d JOB=%zu\n", ret, next);std::fflush(stdout);
      check(ret, "run");
      const fs::path folder = fs::path(output_dir) / std::to_string(next);
      if (fs::exists(folder)) throw std::runtime_error("refuse to overwrite job output");
      fs::create_directories(folder);
      std::ofstream meta(folder / "native.json");
      meta << "{\"api_run_ret\":0,\"elapsed_us\":" << elapsed << ",\"job_index\":" << next
           << ",\"run_call_count\":" << next + 1 << ',' << identity(context, inputs, outputs) << ",\"inputs\":[";
      for (size_t i = 0; i < 2; ++i) {
        auto* mem = inputs.tensors[i].mem;
        check(rknn3_mem_sync(context, mem, RKNN3_MEMORY_SYNC_FROM_DEVICE), "input readback");
        write_file(folder / ("input-after-" + std::to_string(i) + ".bin"), mem->virt_addr, mem->size);
        if (i) meta << ',';
        meta << "{\"size\":" << mem->size << ",\"core_id\":" << inputs.attrs[i].core_id << '}';
      }
      meta << "],\"outputs\":[";
      for (size_t i = 0; i < 2; ++i) {
        auto* mem = outputs.tensors[i].mem;
        check(rknn3_mem_sync(context, mem, RKNN3_MEMORY_SYNC_FROM_DEVICE), "output readback");
        write_file(folder / ("output-" + std::to_string(i) + ".bin"), mem->virt_addr, mem->size);
        if (i) meta << ',';
        meta << "{\"size\":" << mem->size << ",\"core_id\":" << outputs.attrs[i].core_id << '}';
      }
      meta << "]}\n";
      meta.close();
      if (identity(context, inputs, outputs) != initial_identity) throw std::runtime_error("tensor identity changed");
      event("{\"event\":\"DONE\",\"job_index\":" + std::to_string(next) + ",\"run_call_count\":" + std::to_string(next + 1) + ',' + initial_identity + '}');
      ++next;
    }
    // Parent lost health or disappeared: do not issue cleanup calls on EOF.
    std::_Exit(0);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "reuse_worker: %s\n", error.what());std::fflush(stderr);
    // A failed run does not prove DMA quiescence. No explicit device cleanup here.
    std::_Exit(5);
  }
}
