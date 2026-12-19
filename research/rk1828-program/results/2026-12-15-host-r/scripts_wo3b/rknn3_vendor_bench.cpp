// Stage F1/F2 apple-to-apple vendor runtime timing harness using identical phase boundaries
// to `rk1828_host_client.py::execute_inference_session`:
//   connect_ms, load_ms, alloc_io_ms, set_input_ms, run_ms, readback_ms,
//   submit_to_output_ms ("从提交到输出可读"), release_ms, total_ms.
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
using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void check(int rc, const char* op) {
  if (rc != RKNN3_SUCCESS) {
    throw std::runtime_error(std::string(op) + " failed rc=" + std::to_string(rc));
  }
}

std::vector<std::string> split_hash(const std::string& arg) {
  std::vector<std::string> out;
  size_t pos = 0;
  while (true) {
    size_t end = arg.find('#', pos);
    std::string tok = arg.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
    if (tok.empty()) throw std::runtime_error("empty token in --inputs");
    out.push_back(tok);
    if (end == std::string::npos) break;
    pos = end + 1;
  }
  return out;
}

std::vector<uint8_t> read_bin(const std::string& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + p);
  auto sz = f.tellg();
  f.seekg(0);
  std::vector<uint8_t> b(static_cast<size_t>(sz));
  if (sz > 0 && !f.read(reinterpret_cast<char*>(b.data()), sz))
    throw std::runtime_error("short read " + p);
  return b;
}

uint64_t fnv1a64_custom(const uint8_t* data, size_t len) {
  uint64_t h = 0x14650FB0739D0383ULL;
  for (size_t i = 0; i < len; ++i) {
    h = (h ^ data[i]) * 0x100000001B3ULL;
  }
  return h;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path, weight_path, inputs_arg, out_json;
  uint32_t core_mask = 0x1;
  int input_fill = 0;
  int runs = 1;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (i + 1 >= argc) return 2;
    std::string v = argv[++i];
    if (k == "--model") model_path = v;
    else if (k == "--weight") weight_path = v;
    else if (k == "--inputs") inputs_arg = v;
    else if (k == "--out-json") out_json = v;
    else if (k == "--core-mask") core_mask = static_cast<uint32_t>(std::stoul(v, nullptr, 0));
    else if (k == "--input-fill") input_fill = static_cast<int>(std::stoul(v, nullptr, 0) & 0xFF);
    else if (k == "--runs") runs = std::stoi(v);
    else return 2;
  }
  if (model_path.empty() || weight_path.empty() || inputs_arg.empty() || out_json.empty() || runs < 1)
    return 2;

  auto in_paths = split_hash(inputs_arg);
  std::vector<std::vector<uint8_t>> in_files;
  for (const auto& p : in_paths) in_files.push_back(read_bin(p));

  auto t_total0 = Clock::now();
  rknn3_context ctx = 0;

  auto t_conn0 = Clock::now();
  check(rknn3_init(&ctx, nullptr), "rknn3_init");
  double connect_ms = ms_since(t_conn0, Clock::now());

  auto t_load0 = Clock::now();
  check(rknn3_load_model_from_path(ctx, model_path.c_str(), weight_path.c_str()), "load_model");
  rknn3_config cfg{};
  cfg.run_core_mask = core_mask;
  check(rknn3_model_init(ctx, &cfg), "model_init");
  double load_ms = ms_since(t_load0, Clock::now());

  auto t_io0 = Clock::now();
  rknn3_input_output_num counts{};
  check(rknn3_query(ctx, RKNN3_QUERY_IN_OUT_NUM, &counts, sizeof(counts)), "query_num");
  if (counts.n_input != in_files.size()) throw std::runtime_error("n_input mismatch");

  std::vector<rknn3_tensor_attr> in_attrs(counts.n_input), out_attrs(counts.n_output);
  std::vector<rknn3_tensor> in_t(counts.n_input), out_t(counts.n_output);
  for (uint32_t i = 0; i < counts.n_input; ++i) {
    std::memset(&in_attrs[i], 0, sizeof(rknn3_tensor_attr));
    in_attrs[i].index = i;
    check(rknn3_query(ctx, RKNN3_QUERY_INPUT_ATTR, &in_attrs[i], sizeof(rknn3_tensor_attr)), "in_attr");
    in_t[i].attr = &in_attrs[i];
    in_t[i].mem = rknn3_create_mem(ctx, in_attrs[i].aligned_size, in_attrs[i].core_id, RKNN3_FLAG_MEMORY_CACHEABLE);
    if (!in_t[i].mem || !in_t[i].mem->virt_addr) throw std::runtime_error("in create_mem");
  }
  for (uint32_t j = 0; j < counts.n_output; ++j) {
    std::memset(&out_attrs[j], 0, sizeof(rknn3_tensor_attr));
    out_attrs[j].index = j;
    check(rknn3_query(ctx, RKNN3_QUERY_OUTPUT_ATTR, &out_attrs[j], sizeof(rknn3_tensor_attr)), "out_attr");
    out_t[j].attr = &out_attrs[j];
    out_t[j].mem = rknn3_create_mem(ctx, out_attrs[j].aligned_size, out_attrs[j].core_id, RKNN3_FLAG_MEMORY_CACHEABLE);
    if (!out_t[j].mem || !out_t[j].mem->virt_addr) throw std::runtime_error("out create_mem");
    if (input_fill != 0) {
      std::memset(out_t[j].mem->virt_addr, input_fill, static_cast<size_t>(out_attrs[j].aligned_size));
      check(rknn3_mem_sync(ctx, out_t[j].mem, RKNN3_MEMORY_SYNC_TO_DEVICE), "out fill sync");
    }
  }
  double alloc_io_ms = ms_since(t_io0, Clock::now());

  std::vector<std::vector<uint8_t>> host_out(counts.n_output);
  for (uint32_t j = 0; j < counts.n_output; ++j)
    host_out[j].resize(static_cast<size_t>(out_attrs[j].aligned_size));

  std::vector<double> set_in_list, run_list, rb_list, sub_out_list;
  for (int r = 0; r < runs; ++r) {
    auto t_sub0 = Clock::now();
    for (uint32_t i = 0; i < counts.n_input; ++i) {
      std::memset(in_t[i].mem->virt_addr, input_fill, static_cast<size_t>(in_attrs[i].aligned_size));
      std::memcpy(in_t[i].mem->virt_addr, in_files[i].data(), in_files[i].size());
      check(rknn3_mem_sync(ctx, in_t[i].mem, RKNN3_MEMORY_SYNC_TO_DEVICE), "in_sync");
    }
    auto t_r0 = Clock::now();
    check(rknn3_run(ctx, in_t.data(), counts.n_input, out_t.data(), counts.n_output), "rknn3_run");
    auto t_r1 = Clock::now();
    for (uint32_t j = 0; j < counts.n_output; ++j) {
      check(rknn3_mem_sync(ctx, out_t[j].mem, RKNN3_MEMORY_SYNC_FROM_DEVICE), "out_sync");
      std::memcpy(host_out[j].data(), out_t[j].mem->virt_addr, host_out[j].size());
    }
    auto t_r2 = Clock::now();
    set_in_list.push_back(ms_since(t_sub0, t_r0));
    run_list.push_back(ms_since(t_r0, t_r1));
    rb_list.push_back(ms_since(t_r1, t_r2));
    sub_out_list.push_back(ms_since(t_sub0, t_r2));
  }

  auto t_rel0 = Clock::now();
  for (uint32_t j = 0; j < counts.n_output; ++j) rknn3_destroy_mem(ctx, out_t[j].mem);
  for (uint32_t i = 0; i < counts.n_input; ++i) rknn3_destroy_mem(ctx, in_t[i].mem);
  check(rknn3_destroy(ctx), "rknn3_destroy");
  double release_ms = ms_since(t_rel0, Clock::now());
  double total_ms = ms_since(t_total0, Clock::now());

  char fnv_hex[32];
  std::snprintf(fnv_hex, sizeof(fnv_hex), "0x%016llx",
                static_cast<unsigned long long>(fnv1a64_custom(host_out[0].data(), host_out[0].size())));

  std::ofstream jf(out_json);
  jf << "{\n"
     << "  \"connect_ms\": " << connect_ms << ",\n"
     << "  \"load_ms\": " << load_ms << ",\n"
     << "  \"alloc_io_ms\": " << alloc_io_ms << ",\n"
     << "  \"set_input_ms\": " << set_in_list.back() << ",\n"
     << "  \"run_ms\": " << run_list.back() << ",\n"
     << "  \"readback_ms\": " << rb_list.back() << ",\n"
     << "  \"submit_to_output_ms\": " << sub_out_list.back() << ",\n"
     << "  \"release_ms\": " << release_ms << ",\n"
     << "  \"total_ms\": " << total_ms << ",\n"
     << "  \"output0_fnv1a64\": \"" << fnv_hex << "\",\n"
     << "  \"submit_to_output_latencies_ms\": [";
  for (size_t k = 0; k < sub_out_list.size(); ++k) {
    if (k) jf << ", ";
    jf << sub_out_list[k];
  }
  jf << "]\n}\n";
  return 0;
}
