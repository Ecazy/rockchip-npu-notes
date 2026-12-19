// Geometry-independent native runner for RKNN3 (RK1828).
//
// Every tensor fact - dtype, layout, shape, aligned_size, core_id - is read back
// from rknn3_query() at run time. No capacity, shape or stage multiple is
// compiled in, so the same binary serves a fixed E43 pipeline and a 1x1 GEMM.
//
// Bytes cross the boundary verbatim: the i-th file of --inputs is memcpy'd into
// the i-th input tensor, and every input tail and every output is pre-filled
// with --input-fill, so a partially written output cannot be mistaken for a
// real value. Readback writes the full aligned_size of each tensor.
//
// --dry-run is host-only by construction. rknn3_init / load_model_from_path /
// model_init program the NPU (rknn3_model_init performs MSG_MODEL_SETUP and NPU
// initialization), so a dry run must not call any rknn3_* entry point at all.
// It therefore prints the attribute *plan* - which query, which index, which
// five fields - instead of attribute values, and exits 0 without touching the
// device.
#include "rknn3_api.h"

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

namespace {

struct Options {
  std::string model_path;
  std::string weight_path;
  std::string inputs_arg;
  std::string out_dir;
  uint32_t core_mask = 0;
  uint32_t stages = 1;  // Recorded only: stages never size a buffer here.
  int input_fill = 0;
  bool dry_run = false;
};

struct Holder {
  std::vector<rknn3_tensor_attr> attrs;
  std::vector<rknn3_tensor> tensors;
};

std::string json_escape(const std::string& text) {
  std::string out;
  out.reserve(text.size() + 2);
  for (const char c : text) {
    if (c == '"' || c == '\\') out.push_back('\\');
    out.push_back(c);
  }
  return out;
}

// The runtime fills name[RKNN3_MAX_NAME_LEN]; a full-width name may carry no
// terminator, so never read past the field.
std::string name_text(const char* buf, size_t capacity) {
  size_t length = 0;
  while (length < capacity && buf[length] != '\0') ++length;
  return std::string(buf, length);
}

std::string shape_text(const rknn3_tensor_attr& attr) {
  std::string out;
  for (uint32_t d = 0; d < attr.n_dims; ++d) {
    if (d) out.push_back(',');
    out += std::to_string(attr.shape[d]);
  }
  return out;
}

uint64_t file_size(const std::string& path) {
  std::error_code ec;
  const auto size = fs::file_size(path, ec);
  if (ec) throw std::runtime_error("cannot stat " + path + ": " + ec.message());
  return static_cast<uint64_t>(size);
}

std::vector<uint8_t> read_file(const std::string& path) {
  const uint64_t size = file_size(path);
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot read input " + path);
  std::vector<uint8_t> data(static_cast<size_t>(size));
  if (!data.empty() && !file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size())))
    throw std::runtime_error("short read on " + path);
  return data;
}

void write_file(const fs::path& path, const void* data, uint64_t size) {
  std::ofstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot write " + path.string());
  if (size && !file.write(static_cast<const char*>(data), static_cast<std::streamsize>(size)))
    throw std::runtime_error("short write on " + path.string());
  file.close();
  if (!file) throw std::runtime_error("cannot flush " + path.string());
}

uint64_t parse_number(const std::string& text, const char* what) {
  size_t used = 0;
  unsigned long long value = 0;
  try {
    value = std::stoull(text, &used, 0);
  } catch (const std::exception&) {
    throw std::runtime_error(std::string("invalid ") + what + " value: " + text);
  }
  if (used != text.size()) throw std::runtime_error(std::string("invalid ") + what + " value: " + text);
  return static_cast<uint64_t>(value);
}

void check(int code, const char* operation) {
  if (code != RKNN3_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(code));
  }
}

// '#' separates native input files; every token must be a non-empty path so a
// stray separator can never silently bind a zero-length tensor.
std::vector<std::string> split_inputs(const std::string& arg) {
  std::vector<std::string> paths;
  size_t pos = 0;
  while (true) {
    const size_t end = arg.find('#', pos);
    const std::string token = arg.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
    if (token.empty()) throw std::runtime_error("--inputs contains an empty file token: " + arg);
    paths.push_back(token);
    if (end == std::string::npos) break;
    pos = end + 1;
  }
  return paths;
}

void parse_options(int argc, char** argv, Options& opt) {
  for (int i = 1; i < argc; ++i) {
    const std::string key = argv[i];
    if (key == "--dry-run") {
      opt.dry_run = true;
      continue;
    }
    if (i + 1 >= argc) throw std::runtime_error("missing value for " + key);
    const std::string value = argv[++i];
    if (key == "--model") {
      opt.model_path = value;
    } else if (key == "--weight") {
      opt.weight_path = value;
    } else if (key == "--inputs") {
      opt.inputs_arg = value;
    } else if (key == "--out-dir") {
      opt.out_dir = value;
    } else if (key == "--core-mask") {
      const uint64_t parsed = parse_number(value, "core mask");
      if (parsed == 0 || parsed > UINT32_MAX) throw std::runtime_error("invalid core mask: " + value);
      opt.core_mask = static_cast<uint32_t>(parsed);
    } else if (key == "--stages") {
      const uint64_t parsed = parse_number(value, "stages");
      if (parsed < 1 || parsed > 8) throw std::runtime_error("stages must be 1..8");
      opt.stages = static_cast<uint32_t>(parsed);
    } else if (key == "--input-fill") {
      const uint64_t parsed = parse_number(value, "input fill");
      if (parsed > 0xFF) throw std::runtime_error("input fill must be a single byte: " + value);
      opt.input_fill = static_cast<int>(parsed);
    } else {
      throw std::runtime_error("unknown option " + key);
    }
  }
  if (opt.model_path.empty() || opt.weight_path.empty() || opt.inputs_arg.empty() || opt.out_dir.empty())
    throw std::runtime_error("--model/--weight/--inputs/--out-dir are required");
  if (opt.core_mask == 0) throw std::runtime_error("--core-mask is required");
}

// Prints what the real run will query. Deliberately value-free: obtaining the
// values requires a live NPU, which --dry-run must not touch.
int print_dry_run(const Options& opt, const std::vector<std::string>& paths) {
  std::printf("DRY_RUN model=%s model_bytes=%llu weight=%s weight_bytes=%llu core_mask=0x%x stages=%u input_fill=0x%02x\n",
              opt.model_path.c_str(), static_cast<unsigned long long>(file_size(opt.model_path)),
              opt.weight_path.c_str(), static_cast<unsigned long long>(file_size(opt.weight_path)),
              opt.core_mask, opt.stages, static_cast<unsigned int>(opt.input_fill));
  std::printf("DRY_RUN api_calls=0 reason=load_and_model_init_program_the_npu\n");
  for (size_t i = 0; i < paths.size(); ++i) {
    std::printf("ATTR input[%zu] dtype=deferred layout=deferred shape=deferred aligned_size=deferred core_id=deferred "
                "query=rknn3_query(RKNN3_QUERY_INPUT_ATTR,index=%zu) file=%s file_bytes=%llu\n",
                i, i, paths[i].c_str(), static_cast<unsigned long long>(file_size(paths[i])));
  }
  std::printf("ATTR output[*] dtype=deferred layout=deferred shape=deferred aligned_size=deferred core_id=deferred "
              "query=rknn3_query(RKNN3_QUERY_OUTPUT_ATTR,index=i) for i in [0,n_output) with "
              "n_output=rknn3_query(RKNN3_QUERY_IN_OUT_NUM).n_output\n");
  std::printf("DRY_RUN out_dir=%s would_write=input-after-<i>.bin,output-<i>.bin,native.json\n", opt.out_dir.c_str());
  return 0;
}

// Allocates one buffer per tensor, sized by the queried attribute and bound to
// the core the model asked for. Nothing here assumes a dtype, a rank or a size.
void bind_tensors(rknn3_context context, Holder& holder, uint32_t count, bool input, int fill) {
  holder.attrs.assign(count, rknn3_tensor_attr{});
  holder.tensors.assign(count, rknn3_tensor{});
  for (uint32_t i = 0; i < count; ++i) {
    auto& attr = holder.attrs[i];
    std::memset(&attr, 0, sizeof(attr));
    attr.index = i;
    check(rknn3_query(context, input ? RKNN3_QUERY_INPUT_ATTR : RKNN3_QUERY_OUTPUT_ATTR, &attr, sizeof(attr)),
          "query tensor attr");
    if (attr.n_dims == 0 || attr.n_dims > RKNN3_MAX_DIMS)
      throw std::runtime_error("unusable n_dims on tensor " + std::to_string(i));
    if (attr.aligned_size == 0) throw std::runtime_error("zero aligned_size on tensor " + std::to_string(i));
    rknn3_tensor_mem* mem = rknn3_create_mem(context, attr.aligned_size, attr.core_id, RKNN3_FLAG_MEMORY_CACHEABLE);
    if (mem == nullptr || mem->virt_addr == nullptr)
      throw std::runtime_error("create_mem failed for tensor " + std::to_string(i));
    if (mem->size < attr.aligned_size)
      throw std::runtime_error("create_mem returned undersized memory for tensor " + std::to_string(i));
    holder.tensors[i].attr = &attr;
    holder.tensors[i].mem = mem;
    std::memset(mem->virt_addr, fill, static_cast<size_t>(attr.aligned_size));
    std::printf("native %s[%u]: dtype=%d layout=%d n_dims=%u shape=[%s] aligned=%llu core=%d mem_size=%llu\n",
                input ? "input" : "output", i, static_cast<int>(attr.dtype), static_cast<int>(attr.layout), attr.n_dims,
                shape_text(attr).c_str(), static_cast<unsigned long long>(attr.aligned_size),
                static_cast<int>(attr.core_id), static_cast<unsigned long long>(mem->size));
  }
}

// The queried attribute as JSON object members (no braces), so a caller can
// append its own bookkeeping fields to the same object.
std::string attr_fields(const rknn3_tensor_attr& attr, const rknn3_tensor_mem& mem) {
  std::string out = "\"name\":\"" + json_escape(name_text(attr.name, sizeof(attr.name))) + "\"";
  out += ",\"dtype\":" + std::to_string(static_cast<int>(attr.dtype));
  out += ",\"layout\":" + std::to_string(static_cast<int>(attr.layout));
  out += ",\"n_dims\":" + std::to_string(attr.n_dims);
  out += ",\"shape\":[";
  for (uint32_t d = 0; d < attr.n_dims; ++d) {
    if (d) out.push_back(',');
    out += std::to_string(attr.shape[d]);
  }
  out += "]";
  out += ",\"aligned_size\":" + std::to_string(attr.aligned_size);
  out += ",\"core_id\":" + std::to_string(static_cast<int>(attr.core_id));
  out += ",\"mem_size\":" + std::to_string(mem.size);
  return out;
}

int run_model(const Options& opt, const std::vector<std::string>& paths, const std::vector<std::vector<uint8_t>>& bytes) {
  rknn3_context context = 0;
  Holder inputs;
  Holder outputs;
  bool invoked = false;
  bool run_ok = false;
  try {
    check(rknn3_init(&context, nullptr), "init");
    check(rknn3_load_model_from_path(context, opt.model_path.c_str(), opt.weight_path.c_str()), "load");
    rknn3_config config{};
    config.run_core_mask = opt.core_mask;
    check(rknn3_model_init(context, &config), "model_init");
    rknn3_input_output_num counts{};
    check(rknn3_query(context, RKNN3_QUERY_IN_OUT_NUM, &counts, sizeof(counts)), "query in/out num");
    std::printf("MODEL_IO n_input=%u n_output=%u core_mask=0x%x stages=%u input_fill=0x%02x\n", counts.n_input,
                counts.n_output, opt.core_mask, opt.stages, static_cast<unsigned int>(opt.input_fill));
    if (counts.n_input != paths.size())
      throw std::runtime_error("model declares " + std::to_string(counts.n_input) + " inputs but --inputs lists " +
                               std::to_string(paths.size()));
    bind_tensors(context, inputs, counts.n_input, true, opt.input_fill);
    bind_tensors(context, outputs, counts.n_output, false, opt.input_fill);
    for (size_t i = 0; i < paths.size(); ++i) {
      const auto& data = bytes[i];
      const uint64_t aligned = inputs.attrs[i].aligned_size;
      if (data.size() > aligned)
        throw std::runtime_error("input file " + paths[i] + " has " + std::to_string(data.size()) +
                                 " bytes, larger than aligned_size " + std::to_string(aligned));
      if (!data.empty())
        std::memcpy(inputs.tensors[i].mem->virt_addr, data.data(), data.size());
      check(rknn3_mem_sync(context, inputs.tensors[i].mem, RKNN3_MEMORY_SYNC_TO_DEVICE), "input sync");
    }
    for (auto& tensor : outputs.tensors)
      check(rknn3_mem_sync(context, tensor.mem, RKNN3_MEMORY_SYNC_TO_DEVICE), "output sync");
    std::fflush(stdout);
    invoked = true;
    const auto start = std::chrono::steady_clock::now();
    const int ret = rknn3_run(context, inputs.tensors.data(), counts.n_input, outputs.tensors.data(), counts.n_output);
    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                             std::chrono::steady_clock::now() - start)
                             .count();
    std::printf("API_RUN_RET=%d ELAPSED_US=%lld\n", ret, static_cast<long long>(elapsed));
    std::fflush(stdout);
    check(ret, "run");
    run_ok = true;
    fs::create_directories(opt.out_dir);
    std::string meta = "{\"runner\":\"rknn3_generic_runner\",\"model\":\"" + json_escape(opt.model_path) +
                       "\",\"weight\":\"" + json_escape(opt.weight_path) +
                       "\",\"core_mask\":" + std::to_string(opt.core_mask) +
                       ",\"stages\":" + std::to_string(opt.stages) +
                       ",\"input_fill\":" + std::to_string(opt.input_fill) +
                       ",\"api_run_ret\":" + std::to_string(ret) +
                       ",\"elapsed_us\":" + std::to_string(static_cast<long long>(elapsed)) +
                       ",\"n_input\":" + std::to_string(counts.n_input) +
                       ",\"n_output\":" + std::to_string(counts.n_output) + ",\"inputs\":[";
    for (size_t i = 0; i < inputs.tensors.size(); ++i) {
      rknn3_tensor_mem* mem = inputs.tensors[i].mem;
      check(rknn3_mem_sync(context, mem, RKNN3_MEMORY_SYNC_FROM_DEVICE), "input readback");
      const std::string name = "input-after-" + std::to_string(i) + ".bin";
      write_file(fs::path(opt.out_dir) / name, mem->virt_addr, inputs.attrs[i].aligned_size);
      if (i) meta.push_back(',');
      meta += "{\"index\":" + std::to_string(i) + "," + attr_fields(inputs.attrs[i], *mem) +
              ",\"source\":\"" + json_escape(paths[i]) + "\",\"source_bytes\":" + std::to_string(bytes[i].size()) +
              ",\"file\":\"" + name + "\"}";
    }
    meta += "],\"outputs\":[";
    for (size_t i = 0; i < outputs.tensors.size(); ++i) {
      rknn3_tensor_mem* mem = outputs.tensors[i].mem;
      check(rknn3_mem_sync(context, mem, RKNN3_MEMORY_SYNC_FROM_DEVICE), "output readback");
      const std::string name = "output-" + std::to_string(i) + ".bin";
      write_file(fs::path(opt.out_dir) / name, mem->virt_addr, outputs.attrs[i].aligned_size);
      if (i) meta.push_back(',');
      meta += "{\"index\":" + std::to_string(i) + "," + attr_fields(outputs.attrs[i], *mem) +
              ",\"file\":\"" + name + "\"}";
    }
    meta += "]}\n";
    write_file(fs::path(opt.out_dir) / "native.json", meta.data(), meta.size());
    for (auto& tensor : outputs.tensors) rknn3_destroy_mem(context, tensor.mem);
    for (auto& tensor : inputs.tensors) rknn3_destroy_mem(context, tensor.mem);
    rknn3_destroy(context);
    return 0;
  } catch (...) {
    // Never infer DMA quiescence from a failed run or explicitly free its buffers:
    // only a path that provably never submitted work (or one that completed) may
    // release memory the device could still be reading.
    if (!invoked || run_ok) {
      for (auto& tensor : outputs.tensors)
        if (tensor.mem) rknn3_destroy_mem(context, tensor.mem);
      for (auto& tensor : inputs.tensors)
        if (tensor.mem) rknn3_destroy_mem(context, tensor.mem);
      if (context) rknn3_destroy(context);
    }
    throw;
  }
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  try {
    parse_options(argc, argv, opt);
    const std::vector<std::string> paths = split_inputs(opt.inputs_arg);
    if (opt.dry_run) return print_dry_run(opt, paths);
    std::vector<std::vector<uint8_t>> bytes;
    for (const auto& path : paths) bytes.push_back(read_file(path));
    return run_model(opt, paths, bytes);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "generic_runner: %s\n", error.what());
    return 5;
  }
}
