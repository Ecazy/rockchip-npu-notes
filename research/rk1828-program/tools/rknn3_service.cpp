// Long-lived RKNN3 task service / daemon (RK1828).
//
// Why: rknn3_init costs ~820 ms and the one-shot runner pays it per invocation,
// which dominated a 225-submission layer run (C-316).  Here the runtime context, the
// loaded model, the model_init device state and the tensor memory are created once and
// reused for every task; only the data path (memcpy, mem_sync, rknn3_run, readback) is
// per task.  This file extends that service with an AF_UNIX daemon mode so one process
// can span experiments (2026-12-03-daemon-design/DESIGN.md D1-D5).
//
// Two transports, one line protocol (TAB separated, one reply line per command):
//   --stdio  (default, positional core mask is still accepted)   stdin/stdout
//   --socket <path>                                              AF_UNIX SOCK_STREAM
//
// Protocol v1:
//   HELLO <ver> <flags>                    -> OK <ver> <caps>          (mandatory on a socket)
//   LOAD <model> <weight>                  -> OK <n_in> <n_out> <in0> <out0> <key> <state>
//   LOAD <model> <weight> <expect_key>      -> same; ERR KEY_MISMATCH <key> if it differs
//   LOAD <slot> <model> <weight>            -> legacy form (a slot token that is not a path)
//   RUN  <tag> <outdir> <in0>[#<in1>...]    -> OK <tag> <elapsed_us> <total_us>  (legacy: default slot)
//   RUN  <key|slot> <tag> <outdir> <inputs> -> same
//   RUN  ...  [CONST=<i>[,<i>...]] [SRC=<i>:<slot>#<out>[,<i>:<slot>#<out>...]]
//                                          trailing key= tokens, in any order and any number
//   PIN/DROP <key>, STATUS, QUIESCE, QUIT
//
// SRC (P4, default off -- nothing changes unless a caller sends it): consumer input <i> is taken
// from the device buffer that <slot>'s output <out> already occupies, so that input costs no host
// read, no memcpy and no TO_DEVICE sync.  The inputs list keeps its arity; the path of a bound
// input is ignored.  Whether the runtime accepts a buffer a context did not allocate itself is
// the open question this field exists to answer -- see RKNN3_SRC_BIND below.
//   on failure: ERR <message>   (the service keeps running unless the device latched FAILED)
//
// Slot key = sha256(model.rknn)[:16] + sha256(model.weight)[:16] + hex(core_mask).
// The key is CONTENT, never a path: a resident process that keyed on paths would hand the
// caller the old context after a model is rebuilt in place (DESIGN.md D3, C-317 ACK_FAIL).
// A context is never reused for a second model; eviction is destroy + reload.
//
// Device ownership is the repository convention ROOT/.rk1828-device.lock with
// flock(LOCK_EX) (tools/rk1828_dual_host_runner.py:57), acquired on the first resident
// context and released when the slot table returns to zero -- "daemon alive" and "device
// owned" are different facts (AGENTS.md:71: process exit / fd close does not stop DMA).
// The process singleton is a second, separate flock (--daemon-lock); bind() atomicity
// alone would leave the window between a dead socket file and a live owner.
//
// Health is deliberately NOT part of the task path: it runs only at the two zero-slot
// boundaries (before the first LOAD, after the last destroy), checks a frozen oracle
// (0x15ad8318e64ce586), and a mismatch latches FAILED: every device call is then refused
// and nothing is destroyed (DESIGN.md D4/D5, AGENTS.md:69).
// Every RUN still enforces its own contract: API return code, output memory integrity and
// the exact number of bytes written back.
#include "rknn3_api.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;

namespace {

constexpr const char* kProtocolVersion = "1";
constexpr uint64_t kDefaultWatchdogMs = 2000;   // max(50 x 12 ms/任务 baseline, 2 s) -- DESIGN.md D5

// --------------------------------------------------------------------------- SHA-256
class Sha256 {
 public:
  void update(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total_ += len;
    while (len > 0) {
      const size_t take = std::min(len, size_t(64) - buflen_);
      std::memcpy(buf_ + buflen_, p, take);
      buflen_ += take;
      p += take;
      len -= take;
      if (buflen_ == 64) { transform(buf_); buflen_ = 0; }
    }
  }

  std::string hex() {
    const uint64_t bits = total_ * 8;
    uint8_t tail[72];
    size_t n = 0;
    tail[n++] = 0x80;
    while ((buflen_ + n) % 64 != 56) tail[n++] = 0;
    for (int i = 7; i >= 0; --i) tail[n++] = static_cast<uint8_t>((bits >> (8 * i)) & 0xff);
    update(tail, n);
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 8; ++i) {
      char b[9];
      std::snprintf(b, sizeof b, "%08x", h_[i]);
      out += b;
    }
    return out;
  }

 private:
  static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

  void transform(const uint8_t* c) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
        0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
        0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
        0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
        0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t(c[4 * i]) << 24) | (uint32_t(c[4 * i + 1]) << 16) |
             (uint32_t(c[4 * i + 2]) << 8) | uint32_t(c[4 * i + 3]);
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], cc = h_[2], d = h_[3];
    uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ (~e & g);
      const uint32_t t1 = h + S1 + ch + K[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
      const uint32_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1; d = cc; cc = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += cc; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
  }

  uint32_t h_[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint64_t total_ = 0;
  uint8_t buf_[64] = {0};
  size_t buflen_ = 0;
};

std::string sha256_hex_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  Sha256 h;
  std::vector<char> chunk(1 << 16);
  while (f) {
    f.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
    const std::streamsize got = f.gcount();
    if (got > 0) h.update(chunk.data(), static_cast<size_t>(got));
  }
  return h.hex();
}

// --------------------------------------------------------------------------- misc helpers
struct Options {
  bool socket_mode = false;
  bool offline = false;          // --offline-test: protocol/slot-table tests, no device call
  uint32_t core_mask = 0x1;
  int max_slots = 32;
  // --free-after-run: destroy the tensor memory right after each RUN instead of at QUIT.
  // Reason (C-324): with four contexts each having run tasks, QUIT's rknn3_mem_destroy ack
  // timed out (EVENT_MEM_DESTROY_SUCC/FAIL), then EVENT_UNLOAD timed out and the device was
  // left unusable -- while all 20 submissions had returned normally.  Spreading the destroy
  // over the session is the single variable this flag isolates.
  bool free_after_run = false;
  // --destroy-gap-ms: pace the rknn3_destroy_mem calls during teardown.  C-324's K=4 failure was
  // EVENT_MEM_DESTROY_SUCC(16)/FAIL(17) timing out after twelve destroy_mem calls were fired
  // back to back with no pause, so the hypothesis is transport saturation, not context count.
  // 40 ms is the default: four contexts x three tensors = 12 calls, so a QUIT costs <= ~0.5 s
  // in the worst case, which is cheap insurance against a 30 s teardown hang.
  int destroy_gap_ms = 40;
  // DEFAULT: exit without destroying contexts.  Evidence (C-325/326):
  //   * the K=4 session was killed at QUIT (exit -9, not one destroy finished) and the next
  //     health check PASSED -- process exit does not leave the device bad;
  //   * the destroy path itself does: one container's output memory hit a single 180 s
  //     rknn3_mem_destroy ack timeout (rc=-7) while the other 11 destroys took 0.4-5.1 ms;
  //   * with the flag on: QUIT returns "OK no-destroy" in 0.0 s, zero DESTROY lines, zero
  //     stderr events, and a fresh session on the same device then init/LOAD/ran/destroyed
  //     normally -- the runtime reclaims the abandoned contexts.
  // Scope: within one process lifetime.  Repeatedly abandoning contexts across MANY sessions is
  // not verified (a session opened right after an abandoned one ran 32-54 ms per task instead of
  // ~1 ms, i.e. the device was briefly degraded).
  // --destroy-on-quit restores the old behaviour for comparison.
  bool no_destroy_on_quit = true;
  uint64_t watchdog_ms = kDefaultWatchdogMs;
  std::string socket_path;
  std::string log_path;
  std::string logdir;
  std::string daemon_lock;
  std::string device_lock;
  std::string health_exe = "rknn3_model_test";
  std::string health_model, health_weight, health_input;
  std::string oracle = "0x15ad8318e64ce586";
};

struct Log {
  std::ofstream f;
  void open(const std::string& p) {
    if (p.empty()) return;
    const fs::path parent = fs::path(p).parent_path();
    if (!parent.empty()) fs::create_directories(parent);
    f.open(p, std::ios::app);
  }
  static std::string stamp() {
    char b[64];
    const double now = std::chrono::duration<double>(
                           std::chrono::system_clock::now().time_since_epoch()).count();
    std::snprintf(b, sizeof b, "t=%.6f", now);
    return b;
  }
  void line(const std::string& s) {
    if (!f.is_open()) return;
    f << s << " " << stamp() << "\n";
    f.flush();
  }
};

std::string core_mask_hex(uint32_t m) {
  char b[16];
  std::snprintf(b, sizeof b, "%x", m);
  return b;
}

std::string slot_key(std::string model, std::string weight, uint32_t core_mask) {
  // Content key: model bytes + weight bytes + core mask.  Never a path (DESIGN.md D3).
  return sha256_hex_file(model).substr(0, 16) + sha256_hex_file(weight).substr(0, 16) +
         core_mask_hex(core_mask);
}

std::vector<uint8_t> read_file(const std::string& path) {
  // ONE seek, ONE allocation, ONE read.  The old form (istreambuf_iterator into a vector) cost
  // 11.1 ms for 2 x 860 KB -- measured with the phase timers, and the single largest waste in a
  // submission (README: marshalling audit).
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + path);
  const std::streamoff n = f.tellg();
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> bytes(static_cast<size_t>(n < 0 ? 0 : n));
  if (!bytes.empty() && !f.read(reinterpret_cast<char*>(bytes.data()), n))
    throw std::runtime_error("short read from " + path);
  return bytes;
}

void write_file(const fs::path& path, const void* data, uint64_t size) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot create " + path.string());
  f.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
  if (!f) throw std::runtime_error("short write to " + path.string());
}

void write_all(int fd, const std::string& text) {
  size_t off = 0;
  while (off < text.size()) {
    const ssize_t n = ::write(fd, text.data() + off, text.size() - off);
    if (n <= 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("write failed");
    }
    off += static_cast<size_t>(n);
  }
}

std::vector<std::string> split(const std::string& text, char sep) {
  std::vector<std::string> parts;
  std::string cur;
  for (char c : text) {
    if (c == sep) { parts.push_back(cur); cur.clear(); } else { cur.push_back(c); }
  }
  parts.push_back(cur);
  return parts;
}

bool is_regular_file(const std::string& p) {
  std::error_code ec;
  return fs::is_regular_file(p, ec);
}

class LineReader {
 public:
  explicit LineReader(int fd) : fd_(fd) {}
  bool next(std::string* out) {
    for (;;) {
      const size_t pos = buf_.find('\n');
      if (pos != std::string::npos) {
        *out = buf_.substr(0, pos);
        buf_.erase(0, pos + 1);
        if (!out->empty() && out->back() == '\r') out->pop_back();
        return true;
      }
      char chunk[4096];
      const ssize_t n = ::read(fd_, chunk, sizeof chunk);
      if (n == 0) return false;
      if (n < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      buf_.append(chunk, static_cast<size_t>(n));
      if (buf_.size() > (1u << 22)) throw std::runtime_error("command line too long");
    }
  }

 private:
  int fd_;
  std::string buf_;
};

// --------------------------------------------------------------------------- device
struct Session {
  rknn3_context ctx = 0;
  bool ready = false;
  bool quarantined = false;
  bool pinned = false;
  uint64_t last_use = 0;
  uint32_t n_in = 0, n_out = 0;
  bool mem_released = false;      // --free-after-run released the tensors; rebind before reuse
  std::string key, model_path, weight_path;
  std::vector<rknn3_tensor_attr> in_attr, out_attr;
  std::vector<rknn3_tensor> in_ten, out_ten;
};

// ---- P4: device-resident inputs (opt-in per RUN, SRC=..., default off) -----------------------
// What the header supports (read from rknn3_api.h, not guessed):
//   * rknn3_tensor is {rknn3_tensor_mem* mem, rknn3_tensor_attr* attr} and rknn3_run() is given a
//     context plus those arrays; nothing in the header requires mem to have been created by THAT
//     context (rknn3_api.h:529, :1357);
//   * rknn3_tensor_mem exposes fd / phys_addr / offset / size (rknn3_api.h:427), i.e. the identity
//     of the buffer is visible to us;
//   * rknn3_create_mem_from_fd(ctx, fd, virt, size, offset) is the DOCUMENTED way to turn an fd
//     into a tensor_mem in a context (rknn3_api.h:1369).
// Two bindings are therefore available, selected by RKNN3_SRC_BIND:
//   share (default): put the producer's tensor_mem* straight into the consumer's in_ten[i] -- no
//     API call at all, so nothing can fail structurally;
//   fd: rknn3_create_mem_from_fd(consumer_ctx, prod->fd, ...) -- exercises the documented import
//     contract, at the price of one create/destroy pair per submission.
// NEITHER is verified on the device: whether the runtime resolves a foreign buffer_id, and whether
// the producer's layout is the consumer's input layout (C-407 says it is not, today) are exactly
// the questions a device run answers.  Offline this path is exercised in --offline-test only.
struct SrcBind {
  uint32_t in_idx = 0;
  Session* prod = nullptr;
  uint32_t out_idx = 0;
};

static bool src_bind_fd() {
  static const bool fd = [] {
    const char* m = std::getenv("RKNN3_SRC_BIND");
    return m != nullptr && std::string(m) == "fd";
  }();
  return fd;
}

void check(int code, const char* what) {
  if (code != 0) throw std::runtime_error(std::string(what) + " failed with code " + std::to_string(code));
}

void bind_tensors(rknn3_context ctx, uint32_t count, bool input,
                  std::vector<rknn3_tensor_attr>& attrs, std::vector<rknn3_tensor>& tens) {
  attrs.assign(count, rknn3_tensor_attr{});
  tens.assign(count, rknn3_tensor{});
  for (uint32_t i = 0; i < count; ++i) {
    auto& a = attrs[i];
    std::memset(&a, 0, sizeof(a));
    a.index = i;
    check(rknn3_query(ctx, input ? RKNN3_QUERY_INPUT_ATTR : RKNN3_QUERY_OUTPUT_ATTR, &a, sizeof(a)),
          "query attr");
    if (a.n_dims == 0 || a.n_dims > RKNN3_MAX_DIMS) throw std::runtime_error("bad n_dims");
    if (a.aligned_size == 0) throw std::runtime_error("zero aligned_size");
    rknn3_tensor_mem* mem = rknn3_create_mem(ctx, a.aligned_size, a.core_id, RKNN3_FLAG_MEMORY_CACHEABLE);
    if (mem == nullptr || mem->virt_addr == nullptr) throw std::runtime_error("create_mem failed");
    if (mem->size < a.aligned_size) throw std::runtime_error("undersized memory");
    std::memset(mem->virt_addr, 0, static_cast<size_t>(a.aligned_size));
    tens[i].attr = &attrs[i];
    tens[i].mem = mem;
  }
}

void do_load(Session& s, const std::string& model, const std::string& weight, uint32_t core_mask) {
  check(rknn3_init(&s.ctx, nullptr), "init");
  check(rknn3_load_model_from_path(s.ctx, model.c_str(), weight.c_str()), "load");
  rknn3_config cfg{};
  cfg.run_core_mask = core_mask;
  check(rknn3_model_init(s.ctx, &cfg), "model_init");
  rknn3_input_output_num n{};
  check(rknn3_query(s.ctx, RKNN3_QUERY_IN_OUT_NUM, &n, sizeof(n)), "query counts");
  s.n_in = n.n_input;
  s.n_out = n.n_output;
  bind_tensors(s.ctx, s.n_in, true, s.in_attr, s.in_ten);
  bind_tensors(s.ctx, s.n_out, false, s.out_attr, s.out_ten);
  s.ready = true;
}

// Phase timers for the marshalling audit (2026-12-05).  Reported as extra tokens on the RUN
// reply so a client can see where a submission's wall time goes; the first three reply tokens
// keep their old meaning, so existing clients are unaffected.
struct RunPhases {
  long long read = 0, copy = 0, sync_in = 0, sync_out = 0, write = 0;
};
static RunPhases g_phases;

// ---- F2e: input-sync de-duplication (opt-in, RKNN3_DEDUP_INPUT_SYNC=1) ----------------
// The layer re-sends a few tensors unchanged (the attention mask nine times, the rope tables
// twice each).  Each re-send costs a full TO_DEVICE sync (~2.9 ms at 576 wide).  The buffer is
// ours, nothing else writes it, and bind_tensors() memset it once -- so if the payload is
// byte-identical to what this buffer already holds, the memcpy+sync is a no-op we can skip.
// Keyed by (buffer address, input index): one buffer per slot, and slots differ per container.
static bool g_dedup_in = std::getenv("RKNN3_DEDUP_INPUT_SYNC") != nullptr;
static std::map<std::pair<uintptr_t, uint32_t>, uint64_t> g_synced;
// MEMCMP MODE (measured necessity, 2026-12-05): the FNV-1a pass over the payload was billed 4.9 ms
// per 645 KB while the sync it avoided cost 3.2 ms -- the de-dup lost more than it saved.  The
// shadow copy below remembers the bytes we last handed the device, so the test becomes a memcmp
// (exact, no collisions, ~10x cheaper).  13 MB resident for the whole layer.
static std::map<std::pair<uintptr_t, uint32_t>, std::vector<uint8_t>> g_shadow;
static bool g_dedup_memcmp = std::getenv("RKNN3_DEDUP_HASH") == nullptr;
static uint64_t g_dedup_hits = 0;
// Bytes whose TO_DEVICE sync was skipped because the buffer already held them.  Reported on the
// RUN reply (extra trailing tokens: existing clients index only rep[2]/rep[3]).
static uint64_t g_dedup_bytes = 0;
// Per-input detail, so a dedup A/B is read off the log instead of inferred: one PHASE_IN line per
// input tensor names the slot, index, payload bytes, the FNV-1a content signature and the sync cost.
static bool g_in_log = std::getenv("RKNN3_LOG_INPUTS") != nullptr;
// One ATTR line per tensor on LOAD: logical vs aligned bytes.  That difference is the whole of what
// an output-sync range change could still save, so it is measured once per slot, not inferred.
static bool g_attr_log = std::getenv("RKNN3_LOG_ATTRS") != nullptr;
// do_run() is a free function, so the per-input detail it collects is carried to the caller in a
// string and logged by the Daemon (which owns the Log).  Empty unless RKNN3_LOG_INPUTS is set.
static std::string g_in_detail;

// ---- P1-3: host-declared constant inputs (opt-in per RUN, no content hashing) --------------
// The layer knows which inputs it writes exactly once (the attention mask, the rope tables).  A
// RUN may name them:  RUN <key> <tag> <outdir> <inputs> CONST=0,3
// For a named input the service skips read+copy+sync when the file's (size, mtime) is unchanged
// since the last sync into that same buffer -- so the guard costs two stat() calls, not a hash
// over the payload (the F2e hash cost measured in C-406 is exactly what this avoids).
static std::set<uint32_t> g_const_idx;
static std::map<std::pair<uintptr_t, uint32_t>, std::pair<uint64_t, int64_t>> g_const_sig;
static uint64_t g_const_hits = 0;
static uint64_t g_const_bytes = 0;
// P1: producer output read-back trimming.  A submit whose output is consumed straight from the
// device (SRC= downstream) does not need it copied to the host at all: skip the FROM_DEVICE sync
// and the file write.  Opt-in per RUN (NORD=1); off by default so every existing caller is
// byte-identical.
static bool g_nord = false;
static uint64_t g_nord_bytes = 0;

static uint64_t fnv1a(const uint8_t* p, size_t n) {
  uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
  return h;
}

static inline long long us_since(const std::chrono::steady_clock::time_point& t) {
  return std::chrono::duration_cast<std::chrono::microseconds>(
             std::chrono::steady_clock::now() - t).count();
}

// Bytes a client actually reads out of a tensor: n_elems * element size (aligned_size rounds the
// channel count up to the DPU block, which nobody reads).
static uint64_t tensor_logical_bytes(const rknn3_tensor_attr& a) {
  uint64_t es = 2;
  switch (a.dtype) {
    case RKNN3_TENSOR_FLOAT32: case RKNN3_TENSOR_INT32: es = 4; break;
    case RKNN3_TENSOR_INT8: case RKNN3_TENSOR_UINT8: es = 1; break;
    default: es = 2; break;
  }
  return static_cast<uint64_t>(a.n_elems) * es;
}

void do_run(Session& s, const std::string& tag, const fs::path& outdir, const std::vector<std::string>& inputs,
            const std::vector<SrcBind>& src, uint64_t* elapsed_us, uint64_t* total_us) {
  g_phases = RunPhases();
  g_in_detail.clear();
  if (!s.ready) throw std::runtime_error("no model loaded");
  if (inputs.size() != s.n_in) throw std::runtime_error("input count mismatch");
  // Consumer input -> index in `src` (-1: the ordinary file-fed path, unchanged byte for byte).
  std::vector<int> src_of(s.n_in, -1);
  for (size_t k = 0; k < src.size(); ++k) src_of[src[k].in_idx] = static_cast<int>(k);
  // s.in_ten belongs to the slot, not to this submission: a bound input is swapped in for the
  // duration of the call and put back on EVERY path, including a throw out of rknn3_run().
  std::vector<rknn3_tensor_mem*> own(src.size(), nullptr);
  std::vector<rknn3_tensor_mem*> imported(src.size(), nullptr);
  struct Restore {
    Session& s;
    const std::vector<SrcBind>& src;
    std::vector<rknn3_tensor_mem*>& own;
    std::vector<rknn3_tensor_mem*>& imported;
    ~Restore() {
      for (size_t k = 0; k < src.size(); ++k) {
        if (own[k] == nullptr) continue;
        s.in_ten[src[k].in_idx].mem = own[k];
        if (imported[k] != nullptr) rknn3_destroy_mem(s.ctx, imported[k]);
      }
    }
  } restore{s, src, own, imported};
  const auto t0 = std::chrono::steady_clock::now();
  for (size_t k = 0; k < src.size(); ++k) {
    rknn3_tensor_mem* pm = src[k].prod->out_ten[src[k].out_idx].mem;
    if (pm == nullptr) throw std::runtime_error("src producer buffer missing");
    rknn3_tensor_mem* bind = pm;
    if (src_bind_fd()) {
      bind = rknn3_create_mem_from_fd(s.ctx, pm->fd, pm->virt_addr, pm->size, pm->offset);
      if (bind == nullptr) throw std::runtime_error("src import from fd failed");
      imported[k] = bind;
    }
    own[k] = s.in_ten[src[k].in_idx].mem;
    s.in_ten[src[k].in_idx].mem = bind;
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (src_of[i] >= 0) {                 // device-resident: nothing to read, copy or sync
      if (g_in_log)
        g_in_detail += " in" + std::to_string(i) + "=src(" + src[src_of[i]].prod->key + "#" +
                       std::to_string(src[src_of[i]].out_idx) + "/" +
                       (src_bind_fd() ? "fd" : "share") + ")";
      continue;
    }
    const std::pair<uintptr_t, uint32_t> ckey(
        reinterpret_cast<uintptr_t>(s.in_ten[i].mem->virt_addr), i);
    const bool declared_const = g_const_idx.count(static_cast<uint32_t>(i)) > 0;
    std::pair<uint64_t, int64_t> csig(0, 0);
    if (declared_const) {
      try {
        csig = {static_cast<uint64_t>(fs::file_size(inputs[i])),
                static_cast<int64_t>(fs::last_write_time(inputs[i]).time_since_epoch().count())};
      } catch (...) { csig = {0, 0}; }
      auto cit = g_const_sig.find(ckey);
      if (csig.first && cit != g_const_sig.end() && cit->second == csig) {
        ++g_const_hits;                    // same file, same buffer: nothing to read or sync
        g_const_bytes += csig.first;
        continue;
      }
    }
    auto tp = std::chrono::steady_clock::now();
    auto bytes = read_file(inputs[i]);
    g_phases.read += us_since(tp);
    tp = std::chrono::steady_clock::now();
    // Our packers append a 256-byte diagnostic tail, so a logical payload may be
    // followed by trailer bytes.  Copy at most aligned_size and never read past it;
    // anything shorter is zero-filled from the bind_tensors() memset.
    const uint64_t n = std::min<uint64_t>(bytes.size(), s.in_attr[i].aligned_size);
    if (bytes.size() > s.in_attr[i].aligned_size)
      std::fprintf(stderr, "note: input %zu truncated %llu -> %llu bytes\n", i,
                   static_cast<unsigned long long>(bytes.size()),
                   static_cast<unsigned long long>(s.in_attr[i].aligned_size));
    const std::pair<uintptr_t, uint32_t> key(
        reinterpret_cast<uintptr_t>(s.in_ten[i].mem->virt_addr), i);
    uint64_t sig = 0;
    bool dup = false;
    if (g_dedup_in && n > 256) {
      if (g_dedup_memcmp) {
        auto it = g_shadow.find(key);
        dup = it != g_shadow.end() && it->second.size() == n &&
              std::memcmp(it->second.data(), bytes.data(), static_cast<size_t>(n)) == 0;
      } else {
        sig = fnv1a(bytes.data(), static_cast<size_t>(n));
        dup = g_synced.count(key) && g_synced[key] == sig;
      }
    }
    if (dup) {
      ++g_dedup_hits;                      // buffer already holds these exact bytes
      g_dedup_bytes += n;
    } else {
      std::memcpy(s.in_ten[i].mem->virt_addr, bytes.data(), static_cast<size_t>(n));
      if (g_dedup_in) {
        if (g_dedup_memcmp) {
          auto& sh = g_shadow[key];
          sh.assign(bytes.begin(), bytes.begin() + static_cast<size_t>(n));
        } else {
          g_synced[key] = sig;
        }
      }
      if (declared_const && csig.first) g_const_sig[ckey] = csig;
    }
    g_phases.copy += us_since(tp);
    tp = std::chrono::steady_clock::now();
    // Sync only the bytes we actually filled.  In the layer the payload is already
    // tensor-sized, so this is a semantic no-op there (measured: no gain); it matters when a
    // caller sends a short file.
    if (!dup) {
      check(rknn3_mem_sync_range(s.ctx, s.in_ten[i].mem, RKNN3_MEMORY_SYNC_TO_DEVICE, 0, n),
            "input sync");
    }
    const long long in_us = us_since(tp);
    g_phases.sync_in += in_us;
    if (g_in_log)
      g_in_detail += " in" + std::to_string(i) + "=" + std::to_string(n) + "/" +
                     std::to_string(sig) + (dup ? "/dup" : "") + "/" + std::to_string(in_us) + "us" +
                     "(" + inputs[i] + ")";
  }
  // NO output pre-sync.  The host never writes an output buffer -- bind_tensors() memsets it once
  // -- so the only writer is the device, and a TO_DEVICE sync can only invalidate host cache for
  // bytes nobody produced.  It used to cost one full sync per submission (measured ~4 ms at
  // 1536 wide; the 135-submission layer therefore burned ~0.5 s on it).
  const auto r0 = std::chrono::steady_clock::now();
  check(rknn3_run(s.ctx, s.in_ten.data(), s.n_in, s.out_ten.data(), s.n_out), "run");
  const auto r1 = std::chrono::steady_clock::now();
  *elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(r1 - r0).count();
  if (!g_nord) fs::create_directories(outdir);
  for (uint32_t i = 0; i < s.n_out && !g_nord; ++i) {
    auto* mem = s.out_ten[i].mem;
    if (mem->size < s.out_attr[i].aligned_size) throw std::runtime_error("output memory shrank");
    // Sync and write only the LOGICAL bytes -- exactly what every client reads
    // (np.frombuffer(path.read_bytes()[:oc*280*2]); e2e_full_layer.py:66 and the client's
    // oc*280*2 slice).  For our containers aligned_size == logical except nk0-2 (280 channels,
    // +2.9%), so the size saving is ~0; the point is that the file length now equals the payload
    // length instead of carrying aligned padding that nobody reads.
    const uint64_t logical = tensor_logical_bytes(s.out_attr[i]);
    auto tp = std::chrono::steady_clock::now();
    check(rknn3_mem_sync_range(s.ctx, mem, RKNN3_MEMORY_SYNC_FROM_DEVICE, 0, logical),
          "output sync back");
    g_phases.sync_out += us_since(tp);
    tp = std::chrono::steady_clock::now();
    const auto p = outdir / (tag + "-output-" + std::to_string(i) + ".bin");
    write_file(p, mem->virt_addr, logical);
    g_phases.write += us_since(tp);
    if (static_cast<uint64_t>(fs::file_size(p)) != logical)
      throw std::runtime_error("output size mismatch on " + p.string());
  }
  if (g_nord) {
    // Nothing was synced back; count what the skip saved so an A/B is read off the log.
    for (uint32_t i = 0; i < s.n_out; ++i) g_nord_bytes += tensor_logical_bytes(s.out_attr[i]);
  }
  *total_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
}

// Offline mode ("--offline-test"): no API call at all.  A fake single-input session keeps the
// protocol, slot table, LRU/capacity and client paths testable without a device; the banner
// and every log line say so.  It exists only because DESIGN.md A7 asks for device-free
// negative tests, and inventing a device call for them would be worse.
void fake_load(Session& s) {
  s.n_in = 1;
  s.n_out = 1;
  s.ready = true;
}

void fake_run(const Session& s, const std::string& tag, const fs::path& outdir, uint64_t* elapsed_us,
              uint64_t* total_us) {
  const auto t0 = std::chrono::steady_clock::now();
  if (s.n_out == 0) throw std::runtime_error("no model loaded");
  fs::create_directories(outdir);
  std::vector<uint8_t> zeros(322560, 0);
  for (uint32_t i = 0; i < s.n_out; ++i) {
    const auto p = outdir / (tag + "-output-" + std::to_string(i) + ".bin");
    write_file(p, zeros.data(), zeros.size());
  }
  *elapsed_us = 1;
  *total_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
}

// Release just the tensor memory, keeping the context (and its model_init) alive.  Pair with
// do_bind_mem below; this is what --free-after-run and UNLOAD use to spread the destroy cost.
void do_release_mem(Session& s) {
  if (!s.ctx) return;
  for (auto& t : s.in_ten) if (t.mem) { rknn3_destroy_mem(s.ctx, t.mem); t.mem = nullptr; }
  for (auto& t : s.out_ten) if (t.mem) { rknn3_destroy_mem(s.ctx, t.mem); t.mem = nullptr; }
  s.mem_released = true;
}

void do_bind_mem(Session& s) {
  if (!s.ctx) throw std::runtime_error("bind without context");
  bind_tensors(s.ctx, s.n_in, true, s.in_attr, s.in_ten);
  bind_tensors(s.ctx, s.n_out, false, s.out_attr, s.out_ten);
  s.mem_released = false;
}

// One paced destroy_mem, timed and logged.  Returns the API code so the caller can report it.
// The gap exists because twelve consecutive destroy_mem calls with no pause is exactly the shape
// that timed out (C-324); serialising them and leaving a breath between them is the single
// variable of the next device run.
int destroy_mem_paced(rknn3_context ctx, rknn3_tensor_mem*& mem, const char* kind, int idx,
                      int gap_ms, Log* log, const std::string& tag) {
  if (!mem) return 0;
  const auto t0 = std::chrono::steady_clock::now();
  const int rc = rknn3_destroy_mem(ctx, mem);
  const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                      std::chrono::steady_clock::now() - t0).count();
  // On FAILURE keep the pointer: clearing it silently forgets a context that the runtime still
  // owns, and the rc was previously only logged (the caller summed it but kept destroying).
  if (rc == 0) mem = nullptr;
  if (log) {
    log->line("DESTROY " + tag + " " + kind + "[" + std::to_string(idx) + "] rc=" +
              std::to_string(rc) + " us=" + std::to_string(us) +
              (rc == 0 ? std::string() : std::string(" FAILED")));
  }
  if (gap_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(gap_ms));
  return rc;
}

// Destroy one session: tensors paced, then the context.  Strictly serial -- every destroy_mem
// completes (or reports) before the next call, and one context finishes before the next starts.
int do_quit(Session& s, int gap_ms = 0, Log* log = nullptr, const std::string& tag = "") {
  int bad = 0;
  if (s.ctx) {
    int i = 0;
    // STOP at the first failure: continuing to destroy after an ack timeout piles more 180 s
    // waits onto a device that is already wedged (C-324 recorded exactly that shape).
    for (auto& t : s.in_ten) {
      if (destroy_mem_paced(s.ctx, t.mem, "in", i++, gap_ms, log, tag) != 0) { bad = 1; break; }
    }
    if (!bad) {
      i = 0;
      for (auto& t : s.out_ten) {
        if (destroy_mem_paced(s.ctx, t.mem, "out", i++, gap_ms, log, tag) != 0) { bad = 1; break; }
      }
    }
    if (bad && log) log->line("DESTROY " + tag + " ABORTED after a failed destroy; remaining "
                              "tensors and the context are left to the runtime");
    // A failed tensor destroy must NOT be followed by rknn3_destroy(ctx): that call is exactly
    // what waits out the 180 s ack timeout in the historical logs, and it turns one bad session
    // into an unusable device (C-324/C-341).  Leave the context to the runtime and report it.
    if (bad) {
      if (log) log->line("DESTROY " + tag + " context rc=SKIPPED (a tensor destroy already failed)");
    } else {
      const auto t0 = std::chrono::steady_clock::now();
      const int rc = rknn3_destroy(s.ctx);
      const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                          std::chrono::steady_clock::now() - t0).count();
      if (log) {
        log->line("DESTROY " + tag + " context rc=" + std::to_string(rc) + " us=" +
                  std::to_string(us) + (rc == 0 ? std::string() : std::string(" FAILED")));
      }
      if (rc != 0) bad += 1;
      if (rc == 0) s.ctx = 0;    // keep the handle on failure: it is still the runtime's
    }
  }
  s.ready = false;
  s.mem_released = false;
  return bad;
}

// --------------------------------------------------------------------------- daemon
enum class State { STARTING, SERVING, FAILED };

const char* state_name(State s) {
  switch (s) {
    case State::STARTING: return "STARTING";
    case State::SERVING: return "SERVING";
    default: return "FAILED";
  }
}

class Daemon {
 public:
  explicit Daemon(Options opt) : opt_(std::move(opt)) {
    log_.open(opt_.log_path);
    if (!opt_.logdir.empty()) fs::create_directories(opt_.logdir);
  }

  ~Daemon() { release_lock(); }

  void banner() const {
    // stdio keeps the historical first line so old wrappers can still read it.
    if (!opt_.socket_mode)
      std::printf("READY core_mask=0x%x%s\n", opt_.core_mask, opt_.offline ? " offline-test" : "");
    else
      std::printf("READY socket=%s core_mask=0x%x max_slots=%d%s\n", opt_.socket_path.c_str(),
                  opt_.core_mask, opt_.max_slots, opt_.offline ? " offline-test" : "");
    std::fflush(stdout);
  }

  bool failed() const { return failed_.load(); }
  bool device_lock_held() const { return lock_fd_ >= 0; }
  void mark_serving() { if (!failed_.load()) state_ = State::SERVING; }

  // Returns the single reply line (without newline).  *quit is set when the caller must exit.
  std::string handle(const std::string& line, bool* quit) {
    if (line.empty()) return std::string();
    auto f = split(line, '\t');
    try {
      if (f[0] == "HELLO") return cmd_hello(f);
      if (f[0] == "LOAD") return cmd_load(f);
      if (f[0] == "RUN") return cmd_run(f);
      if (f[0] == "UNLOAD") return cmd_unload(f);
      if (f[0] == "DUMP_ALLOC") return cmd_dump_alloc(f);
      if (f[0] == "STATUS") return cmd_status();
      if (f[0] == "DEDUP") return cmd_dedup(f);   // runtime toggle for the F2e input-sync dedup
      if (f[0] == "PIN" || f[0] == "DROP") return cmd_pin(f[0] == "PIN", f);
      if (f[0] == "QUIESCE") return cmd_quiesce();
      if (f[0] == "DETACH") return "OK detached";   // this connection only; the daemon lives on
      if (f[0] == "QUIT") { *quit = true; return cmd_quit(); }
      return "ERR UNKNOWN_COMMAND " + f[0];
    } catch (const std::exception& e) {
      return std::string("ERR ") + e.what();
    }
  }

  void on_exit() {
    // Never destroy after a failure: a failed context makes rknn3_destroy_mem wait out its ack
    // timeout (180 s) per tensor, and that is what turned one bad session into an unusable device
    // (C-324).  failed_ is set on every error path, so this guard covers all of them.
    if (failed_.load()) {
      log_.line("EXIT failed=1 -> skipping destroy_all (leave contexts to the runtime)");
    } else {
      destroy_all();
    }
    if (device_owned_ && !failed_.load()) health_once("exit");
    release_lock();
    if (!opt_.socket_path.empty()) ::unlink(opt_.socket_path.c_str());
  }

  int exit_code() const { return failed_.load() ? 3 : 0; }

 private:
  std::string cmd_hello(const std::vector<std::string>& f) {
    const std::string ver = f.size() > 1 ? f[1] : "";
    if (ver != kProtocolVersion) return "ERR BAD_VERSION " + std::string(kProtocolVersion);
    hello_ok_ = true;
    log_.line("HELLO ver=" + ver + (f.size() > 2 ? " flags=" + f[2] : std::string()));
    return std::string("OK ") + kProtocolVersion + " v1+slots+pin+content-key";
  }

  std::string cmd_status() {
    std::string s = std::string("OK state=") + (failed_.load() ? "FAILED" : state_name(state_)) +
                    " slots=" + std::to_string(slots_.size()) +
                    " max_slots=" + std::to_string(opt_.max_slots) +
                    " lock=" + (device_lock_held() ? "held" : "free") +
                    " health=" + std::to_string(health_runs_) +
                    " loads=" + std::to_string(loads_) + " runs=" + std::to_string(runs_) +
                    " failed=" + (failed_.load() ? "1" : "0") +
                    " quarantined=" + std::to_string(count_quarantined()) +
                    " offline=" + (opt_.offline ? "1" : "0") +
                    " core_mask=0x" + core_mask_hex(opt_.core_mask) +
                    " dedup=" + (g_dedup_in ? "1" : "0") +
                    " dedup_mode=" + (g_dedup_memcmp ? "memcmp" : "hash") +
                    " dedup_hits=" + std::to_string(g_dedup_hits) +
                    " dedup_bytes=" + std::to_string(g_dedup_bytes);
    return s;
  }

  // DEDUP [0|1]: flip the input-sync de-duplication for the CURRENT process.  An A/B inside one
  // window needs both arms on the same containers and the same buffers, which a start-time env var
  // cannot give (a restart re-creates every context).  No reply token changes shape.
  std::string cmd_dedup(const std::vector<std::string>& f) {
    if (f.size() > 1) g_dedup_in = (f[1] != "0");
    if (f.size() > 2) g_dedup_memcmp = (f[2] != "hash");
    g_synced.clear();                       // the tables describe buffers, and the caller just
    g_shadow.clear();                       // changed the rules
    return std::string("OK dedup=") + (g_dedup_in ? "1" : "0") +
           " mode=" + (g_dedup_memcmp ? "memcmp" : "hash") +
           " hits=" + std::to_string(g_dedup_hits) + " bytes=" + std::to_string(g_dedup_bytes);
  }

  std::string cmd_pin(bool pin, const std::vector<std::string>& f) {
    if (f.size() < 2) return std::string("ERR ") + (pin ? "PIN" : "DROP") + " needs <key>";
    const std::string key = resolve(f[1]);
    auto it = slots_.find(key);
    if (it == slots_.end()) return "ERR UNKNOWN_SLOT " + f[1];
    it->second->pinned = pin;
    return std::string("OK ") + (pin ? "pinned " : "unpinned ") + key;
  }

  std::string cmd_load(const std::vector<std::string>& f) {
    if (failed_.load()) return "ERR FAILED latched; no device calls (reset the device and re-check)";
    // Three accepted shapes (see the file header).  A 4-token LOAD is disambiguated by which
    // token is an existing regular file, so the historical "path acts as the slot name" form
    // keeps working unchanged (old clients pass the model directory as token 1).
    std::string model, weight, token, expect;
    if (f.size() == 3) {
      model = f[1];
      weight = f[2];
    } else if (f.size() >= 4 && is_regular_file(f[1])) {
      model = f[1];
      weight = f[2];
      if (f.size() > 3) expect = f[3];
    } else if (f.size() >= 4 && is_regular_file(f[2])) {
      token = f[1];
      model = f[2];
      weight = f[3];
      if (f.size() > 4) expect = f[4];
    } else if (f.size() >= 3) {
      model = f[1];
      weight = f[2];
      if (f.size() > 3) expect = f[3];
    } else {
      return "ERR LOAD needs <model> <weight>";
    }
    if (!is_regular_file(model)) return "ERR LOAD_FAILED missing " + model;
    if (!is_regular_file(weight)) return "ERR LOAD_FAILED missing " + weight;
    const std::string key = slot_key(model, weight, opt_.core_mask);
    if (!expect.empty() && expect != key) return "ERR KEY_MISMATCH " + key;
    if (!token.empty()) alias_[token] = key;
    alias_[model] = key;

    auto it = slots_.find(key);
    if (it != slots_.end()) {
      last_use_ += 1;
      it->second->last_use = last_use_;
      const std::string rep = describe(*it->second, "cached");
      log_.line("LOAD key=" + key + " model=" + model + " -> OK cached");
      return rep;
    }
    if (!ensure_device()) return "ERR DEVICE_BUSY another process holds the device lock";
    if (!ensure_health()) return "ERR FAILED health baseline";
    if (static_cast<int>(slots_.size()) >= opt_.max_slots) {
      const std::string victim = pick_victim();
      if (victim.empty())
        return "ERR CAPACITY " + std::to_string(opt_.max_slots) + " slots, all pinned/in-flight";
      log_.line("EVICT key=" + victim + " -> destroy");
      destroy_slot(victim);
    }
    auto session = std::make_unique<Session>();
    session->key = key;
    session->model_path = model;
    session->weight_path = weight;
    try {
      if (opt_.offline) {
        fake_load(*session);
      } else {
        do_load(*session, model, weight, opt_.core_mask);
      }
    } catch (const std::exception& e) {
      if (!opt_.offline) do_quit(*session, opt_.destroy_gap_ms, &log_, "slot=evict");
      log_.line("LOAD key=" + key + " model=" + model + " -> FAIL " + e.what());
      if (++load_failures_ >= 2) {
        failed_.store(true);
        log_.line("FAILED latched after two consecutive LOAD failures");
      }
      return std::string("ERR LOAD_FAILED ") + e.what();
    }
    load_failures_ = 0;
    loads_ += 1;
    last_use_ += 1;
    session->last_use = last_use_;
    default_key_ = key;   // legacy 4-token RUN has no slot token
    state_ = State::SERVING;
    const std::string rep = describe(*session, "loaded");
    // The runtime's own view of every tensor: n_elems is what a client can read (logical), and
    // aligned_size is what bind_tensors allocated.  Their difference is the only output bytes a
    // sync could still avoid, so record it once per slot instead of guessing it from the container.
    // Invalidate ONLY the buffers this load re-created.  A global clear was measured to throw away
    // the table on every one of the layer's 20 loads, which cut 8 expected mask hits to 3.
    for (uint32_t i = 0; i < session->in_ten.size(); ++i) {
      if (!session->in_ten[i].mem) continue;
      const std::pair<uintptr_t, uint32_t> k(
          reinterpret_cast<uintptr_t>(session->in_ten[i].mem->virt_addr), i);
      g_synced.erase(k);
      g_shadow.erase(k);
    }
    if (g_attr_log) {
      for (uint32_t i = 0; i < session->n_in && i < session->in_attr.size(); ++i)
        log_.line("ATTR key=" + key + " in[" + std::to_string(i) + "] n_elems=" +
                  std::to_string(session->in_attr[i].n_elems) + " aligned=" +
                  std::to_string(session->in_attr[i].aligned_size) + " dtype=" +
                  std::to_string(static_cast<int>(session->in_attr[i].dtype)));
      for (uint32_t i = 0; i < session->n_out && i < session->out_attr.size(); ++i)
        log_.line("ATTR key=" + key + " out[" + std::to_string(i) + "] n_elems=" +
                  std::to_string(session->out_attr[i].n_elems) + " aligned=" +
                  std::to_string(session->out_attr[i].aligned_size) + " dtype=" +
                  std::to_string(static_cast<int>(session->out_attr[i].dtype)) +
                  " logical=" + std::to_string(tensor_logical_bytes(session->out_attr[i])));
    }
    slots_.emplace(key, std::move(session));   // NOT before this line: it nulls 'session'
    log_.line("LOAD key=" + key + " model=" + model + " -> OK loaded");
    return rep;
  }

  // SRC=<in>:<slot>#<out>[,...] -> bindings.  Split at the FIRST ':' and the LAST '#', so a
  // model path used as a slot token survives (cmd_load also indexes slots by model path).  Every
  // check a caller can fail lives here: cmd_run turns the returned ERR line into the reply and
  // the slot stays usable, which a throw out of do_run would not (it quarantines the context).
  std::string parse_src(const std::string& spec, const std::string& cons_key, Session& cons,
                        std::vector<SrcBind>& out) {
    size_t pos = 0;
    std::set<uint32_t> seen;
    while (pos <= spec.size()) {
      size_t comma = spec.find(',', pos);
      if (comma == std::string::npos) comma = spec.size();
      const std::string ent = spec.substr(pos, comma - pos);
      pos = comma + 1;
      if (ent.empty()) continue;
      const size_t c = ent.find(':');
      const size_t h = ent.rfind('#');
      if (c == std::string::npos || h == std::string::npos || h < c + 2)
        return "ERR SRC_SYNTAX " + ent;
      uint32_t in_idx = 0, out_idx = 0;
      std::string token;
      try {
        in_idx = static_cast<uint32_t>(std::stoul(ent.substr(0, c)));
        token = ent.substr(c + 1, h - c - 1);
        out_idx = static_cast<uint32_t>(std::stoul(ent.substr(h + 1)));
      } catch (const std::exception&) {
        return "ERR SRC_SYNTAX " + ent;
      }
      if (in_idx >= cons.n_in) return "ERR SRC_BAD_INPUT " + std::to_string(in_idx);
      if (!seen.insert(in_idx).second) return "ERR SRC_DUPLICATE " + std::to_string(in_idx);
      const std::string pk = resolve(token);
      auto pit = slots_.find(pk);
      if (pit == slots_.end()) return "ERR SRC_UNKNOWN_SLOT " + token;
      Session& prod = *pit->second;
      if (prod.key == cons_key) return "ERR SRC_SELF " + pk;
      if (prod.quarantined) return "ERR SRC_PRODUCER_QUARANTINED " + pk;
      if (prod.mem_released) return "ERR SRC_NO_MEM " + pk;
      if (out_idx >= prod.n_out) return "ERR SRC_BAD_OUTPUT " + std::to_string(out_idx);
      // Buffer contract, checkable only where the tensors exist (--offline-test fabricates a
      // session without attributes or buffers), so it is keyed on the attribute tables.
      if (cons.in_attr.size() > in_idx && prod.out_attr.size() > out_idx) {
        const rknn3_tensor_mem* pm =
            prod.out_ten.size() > out_idx ? prod.out_ten[out_idx].mem : nullptr;
        if (pm == nullptr) return "ERR SRC_NO_MEM " + pk;
        const uint64_t need = cons.in_attr[in_idx].aligned_size;
        if (pm->size < need)
          return "ERR SRC_SIZE in" + std::to_string(in_idx) + " need=" + std::to_string(need) +
                 " have=" + std::to_string(pm->size);
        if (src_bind_fd() && pm->fd < 0) return "ERR SRC_NO_FD " + pk;
      }
      SrcBind b;
      b.in_idx = in_idx;
      b.prod = &prod;
      b.out_idx = out_idx;
      out.push_back(b);
    }
    return std::string();
  }

  std::string cmd_run(const std::vector<std::string>& f) {
    if (failed_.load()) return "ERR FAILED latched; no device calls (reset the device and re-check)";
    std::string token, tag, outdir, inputs;
    if (f.size() == 4) {
      // Legacy 4-token form: RUN <tag> <outdir> <inputs> -- default slot.
      token = default_key_;
      tag = f[1];
      outdir = f[2];
      inputs = f[3];
      if (token.empty() && slots_.size() == 1) token = slots_.begin()->first;
    } else if (f.size() >= 5) {
      token = f[1];
      tag = f[2];
      outdir = f[3];
      inputs = f[4];
    } else {
      return "ERR RUN needs <tag> <outdir> <inputs> or <slot> <tag> <outdir> <inputs>";
    }
    g_const_idx.clear();
    g_nord = false;
    std::string src_spec;
    // Trailing key=value tokens, in any order and any number.  Protocol v1 accepted exactly one,
    // CONST=, in token 5; that form still works unchanged.  An unknown token is refused rather
    // than ignored, because a silently dropped SRC would submit the task from a stale file.
    for (size_t ti = 5; ti < f.size(); ++ti) {
      if (f[ti].rfind("CONST=", 0) == 0) {
        // Host-declared constant inputs (P1-3): skip read+copy+sync when the file is unchanged.
        std::string list = f[ti].substr(6), tok;
        size_t pos = 0;
        while (pos <= list.size()) {
          size_t comma = list.find(',', pos);
          if (comma == std::string::npos) comma = list.size();
          tok = list.substr(pos, comma - pos);
          if (!tok.empty()) g_const_idx.insert(static_cast<uint32_t>(std::stoul(tok)));
          pos = comma + 1;
        }
      } else if (f[ti].rfind("SRC=", 0) == 0) {
        if (!src_spec.empty()) return "ERR SRC_FIELD_TWICE";
        src_spec = f[ti].substr(4);
      } else if (f[ti] == "NORD=1") {
        g_nord = true;
      } else {
        return "ERR BAD_TOKEN " + f[ti];
      }
    }
    const std::string key = resolve(token);
    auto it = slots_.find(key);
    if (it == slots_.end()) return "ERR UNKNOWN_SLOT " + token;
    if (it->second->quarantined) return "ERR SLOT_QUARANTINED " + key;
    // P4: resolve SRC against the live slot table BEFORE the task, so a caller mistake is one
    // ERR line and not a quarantined context (an exception out of do_run quarantines the slot,
    // and two of those latch the device FAILED).
    std::vector<SrcBind> src;
    if (!src_spec.empty()) {
      const std::string bad = parse_src(src_spec, key, *it->second, src);
      if (!bad.empty()) return bad;
      std::string detail;
      for (size_t k = 0; k < src.size(); ++k)
        detail += " in" + std::to_string(src[k].in_idx) + "<-" + src[k].prod->key + "#" +
                  std::to_string(src[k].out_idx);
      log_.line("SRC tag=" + tag + " key=" + key + " n=" + std::to_string(src.size()) + detail +
                " bind=" + (opt_.offline ? "offline" : (src_bind_fd() ? "fd" : "share")));
    }

    std::atomic<bool> done{false};
    std::atomic<bool> expired{false};
    // Completion must wake the watchdog IMMEDIATELY.  Polling with sleep_for(20ms) made
    // watchdog.join() wait out the rest of the current poll interval on EVERY submission:
    // measured 15 ms/submit of wall time that neither the device (0.8 ms) nor the service's own
    // total_us (7.2 ms) accounted for, i.e. ~1.9 s per 128-submission layer (C-368).
    std::mutex wd_m;
    std::condition_variable wd_cv;
    std::thread watchdog([&]() {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(opt_.watchdog_ms);
      std::unique_lock<std::mutex> lk(wd_m);
      while (!done.load()) {
        // The 20 ms tick is kept for the TIMEOUT decision only; the wait itself ends as soon as
        // the task finishes and the main thread notifies.
        wd_cv.wait_for(lk, std::chrono::milliseconds(20));
        if (done.load()) break;
        if (std::chrono::steady_clock::now() > deadline) {
          expired.store(true);
          failed_.store(true);
          log_.line("WATCHDOG timeout ms=" + std::to_string(opt_.watchdog_ms) + " tag=" + tag +
                    " -> FAILED latched, no destroy");
          return;
        }
      }
    });

    uint64_t el = 0, tot = 0;
    std::string err;
    try {
      // --free-after-run: rebuild the tensor memory before reuse.  Guarded by the explicit
      // flag and by !offline, because the offline protocol tests have no context at all.
      if (!opt_.offline && it->second->mem_released) do_bind_mem(*it->second);
      if (opt_.offline) {
        fake_run(*it->second, tag, outdir, &el, &tot);
      } else {
        do_run(*it->second, tag, fs::path(outdir), split(inputs, '#'), src, &el, &tot);
      }
    } catch (const std::exception& e) {
      err = e.what();
    }
    done.store(true);
    { std::lock_guard<std::mutex> lk(wd_m); }
    wd_cv.notify_all();
    watchdog.join();
    if (!err.empty()) {
      // DESIGN.md D5: quarantine this slot only; a second distinct failure latches FAILED.
      it->second->quarantined = true;
      log_.line("RUN tag=" + tag + " key=" + key + " -> FAIL " + err + " (slot QUARANTINED)");
      if (count_quarantined() >= 2) {
        failed_.store(true);
        log_.line("FAILED latched after two quarantined slots");
      }
      return "ERR RUN_FAILED " + err;
    }
    if (opt_.free_after_run && !opt_.offline) {
      try {
        do_release_mem(*it->second);
        log_.line("RUN tag=" + tag + " key=" + key + " -> mem released (--free-after-run)");
      } catch (const std::exception& e) {
        log_.line("RUN tag=" + tag + " -> mem release failed: " + e.what());
      }
    }
    // The watchdog only latches a flag while the SDK call holds the command thread, so the reply
    // must be re-checked here: answering OK after a timeout was a false success (C-345).
    if (expired.load()) {
      log_.line("RUN tag=" + tag + " key=" + key + " -> ERR WATCHDOG (expired during the task)");
      return "ERR WATCHDOG task exceeded " + std::to_string(opt_.watchdog_ms) +
             " ms, device latched FAILED";
    }
    runs_ += 1;
    last_use_ += 1;
    it->second->last_use = last_use_;
    log_.line("RUN tag=" + tag + " key=" + key + " -> OK elapsed_us=" + std::to_string(el) +
              " total_us=" + std::to_string(tot) + " read_us=" + std::to_string(g_phases.read) +
              " const_hits=" + std::to_string(g_const_hits) + " const_bytes=" +
              std::to_string(g_const_bytes) + " copy_us=" + std::to_string(g_phases.copy) + " syncin_us=" +
              std::to_string(g_phases.sync_in) + " syncout_us=" + std::to_string(g_phases.sync_out) +
              " write_us=" + std::to_string(g_phases.write) +
              (g_nord ? " nord=1 nord_bytes=" + std::to_string(g_nord_bytes) : std::string()) +
              g_in_detail);
    // Trailing tokens only: rep[2]/rep[3] keep their meaning (elapsed_us/total_us).
    // The SRC token appears ONLY when the caller sent SRC=, so a pre-P4 reply is byte-identical.
    return "OK " + tag + " " + std::to_string(el) + " " + std::to_string(tot) +
           " dedup_hits=" + std::to_string(g_dedup_hits) +
           " dedup_bytes=" + std::to_string(g_dedup_bytes) +
           (src.empty() ? std::string() : " src=" + std::to_string(src.size())) +
           (g_nord ? " nord=1 nord_bytes=" + std::to_string(g_nord_bytes) : std::string());
  }

  // DUMP_ALLOC <slot|key> <path>: write the runtime's own allocation report to a file.
  // Read-only: two rknn3_query calls, no task, no device state change.  This is the host-visible
  // substitute for the exec_params block (the SDK has no getter for that: it lives in device
  // memory), and it is what tells us whether the runtime lays out a 1536-wide tensor differently
  // from a 576-wide one (README 39.4).
  std::string cmd_dump_alloc(const std::vector<std::string>& f) {
    if (f.size() < 3) return "ERR DUMP_ALLOC needs <slot> <path>";
    const std::string key = resolve(f[1]);
    auto it = slots_.find(key);
    if (it == slots_.end()) return "ERR UNKNOWN_SLOT " + f[1];
    Session& s = *it->second;
    std::vector<uint8_t> buf(1024, 0);
    const int rc_alloc = rknn3_query(s.ctx, RKNN3_QUERY_ALLOCATION_INFO, buf.data(), buf.size());
    std::vector<uint8_t> buf2(1024, 0);
    const int rc_mem = rknn3_query(s.ctx, RKNN3_QUERY_DEVICE_MEM_INFO, buf2.data(), buf2.size());
    std::ofstream out(f[2], std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&rc_alloc), sizeof(rc_alloc));
    out.write(reinterpret_cast<const char*>(&rc_mem), sizeof(rc_mem));
    out.write(reinterpret_cast<const char*>(buf.data()), buf.size());
    out.write(reinterpret_cast<const char*>(buf2.data()), buf2.size());
    out.close();
    log_.line("DUMP_ALLOC " + f[1] + " -> " + f[2] + " rc_alloc=" + std::to_string(rc_alloc) +
              " rc_mem=" + std::to_string(rc_mem));
    return "OK dumped " + f[2] + " rc_alloc=" + std::to_string(rc_alloc) +
           " rc_mem=" + std::to_string(rc_mem);
  }

  // UNLOAD <slot|key>: destroy this slot's memory and context now.  Idempotent -- an unknown
  // slot replies OK (the caller's intent, "it is gone", already holds).
  std::string cmd_unload(const std::vector<std::string>& f) {
    if (f.size() < 2) return "ERR UNLOAD needs <slot>";
    const std::string key = resolve(f[1]);
    auto it = slots_.find(key);
    if (it == slots_.end()) return "OK unloaded " + f[1] + " (absent)";
    // A failed destroy must NOT be reported as "unloaded": erase only on success, otherwise keep
    // the slot, mark it quarantined and propagate.  Erasing it would hide a context the runtime
    // still owns, and the next LOAD of the same key would silently reuse it (C-345).
    if (!opt_.offline) {
      const int bad = do_quit(*it->second, opt_.destroy_gap_ms, &log_, "slot=" + f[1]);
      if (bad) {
        it->second->quarantined = true;
        failed_.store(true);
        log_.line("UNLOAD " + f[1] + " -> FAIL destroy rc=" + std::to_string(bad) +
                  " (slot KEPT + QUARANTINED, slots=" + std::to_string(slots_.size()) + ")");
        return "ERR UNLOAD_FAILED destroy failed, slot kept and quarantined " + f[1];
      }
    }
    slots_.erase(it);
    log_.line("UNLOAD " + f[1] + " -> OK destroyed, slots=" + std::to_string(slots_.size()));
    return "OK unloaded " + f[1];
  }

  std::string cmd_quiesce() {
    const size_t n = slots_.size();
    destroy_all();
    if (device_owned_) {
      if (!failed_.load()) health_once("quiesce");
      release_lock();
      device_owned_ = false;
    }
    log_.line("QUIESCE -> OK slots_destroyed=" + std::to_string(n));
    return "OK quiesced slots_destroyed=" + std::to_string(n) + " lock=" + (device_lock_held() ? "held" : "free");
  }

  std::string cmd_quit() {
    if (failed_.load()) {
      // DESIGN.md D5: no destroy, no health after FAILED -- destroy is itself a device call.
      log_.line("QUIT -> OK failed-noop (no destroy, no health; power-cycle and re-baseline)");
      return "OK failed-noop";
    }
    const size_t n = slots_.size();
    if (opt_.no_destroy_on_quit) {
      log_.line("QUIT -> OK no-destroy (contexts left to the runtime, slots=" +
                std::to_string(n) + ")");
      slots_.clear();
      alias_.clear();
      return "OK";      // the protocol contract stays exactly "OK"; the no-destroy detail is
                        // in the log line above, so old clients keep working unchanged
    }
    destroy_all();
    if (device_owned_) {
      health_once("exit");
      release_lock();
      device_owned_ = false;
    }
    log_.line("QUIT -> OK slots_destroyed=" + std::to_string(n) + " lock=" +
              (device_lock_held() ? "held" : "free"));
    return "OK";
  }

  // ---- slots -----------------------------------------------------------------
  std::string resolve(const std::string& token) {
    auto a = alias_.find(token);
    if (a != alias_.end()) return a->second;
    return token;
  }

  std::string describe(const Session& s, const char* state) {
    return "OK " + std::to_string(s.n_in) + " " + std::to_string(s.n_out) + " " +
           std::to_string(s.in_attr.empty() ? 0 : s.in_attr[0].aligned_size) + " " +
           std::to_string(s.out_attr.empty() ? 0 : s.out_attr[0].aligned_size) + " " + s.key + " " + state;
  }

  int count_quarantined() const {
    int n = 0;
    for (const auto& kv : slots_) if (kv.second->quarantined) ++n;
    return n;
  }

  std::string pick_victim(const std::string& keep = "") const {
    std::string victim;
    uint64_t best = UINT64_MAX;
    for (const auto& kv : slots_) {
      if (kv.first == keep || kv.second->pinned) continue;
      if (kv.second->last_use < best) { best = kv.second->last_use; victim = kv.first; }
    }
    return victim;
  }

  void destroy_slot(const std::string& key) {
    auto it = slots_.find(key);
    if (it == slots_.end()) return;
    // paced + logged: the gap and the per-call timing are what the next device run reads out
    if (!opt_.offline) do_quit(*it->second, opt_.destroy_gap_ms, &log_, "slot=" + key);
    slots_.erase(it);
    for (auto a = alias_.begin(); a != alias_.end();) {
      if (a->second == key) a = alias_.erase(a); else ++a;
    }
    if (default_key_ == key) default_key_.clear();
  }

  void destroy_all() {
    std::vector<std::string> keys;
    for (const auto& kv : slots_) keys.push_back(kv.first);
    for (const auto& k : keys) destroy_slot(k);
    slots_.clear();
    alias_.clear();
    default_key_.clear();
  }

  // ---- device ownership ------------------------------------------------------
  bool ensure_device() {
    if (device_owned_) return true;
    if (opt_.device_lock.empty()) { device_owned_ = true; return true; }
    const int fd = ::open(opt_.device_lock.c_str(), O_RDWR | O_CREAT, 0644);
    if (fd < 0) { log_.line("LOCK open failed " + opt_.device_lock); return false; }
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
      ::close(fd);
      log_.line("LOCK device busy " + opt_.device_lock);
      return false;
    }
    lock_fd_ = fd;
    device_owned_ = true;
    log_.line("LOCK device acquired " + opt_.device_lock);
    return true;
  }

  void release_lock() {
    if (lock_fd_ < 0) return;
    ::flock(lock_fd_, LOCK_UN);
    ::close(lock_fd_);
    lock_fd_ = -1;
    log_.line("LOCK device released");
  }

  // ---- health (zero-slot boundary only) --------------------------------------
  bool ensure_health() {
    if (health_runs_ > 0) return true;
    return health_once("first-load");
  }

  bool health_once(const std::string& stage) {
    health_runs_ += 1;
    if (opt_.offline) {
      log_.line("health baseline stage=" + stage + " skipped (offline-test)");
      return true;
    }
    if (opt_.health_model.empty() || opt_.health_weight.empty() || opt_.health_input.empty()) {
      // The historical stdio path never had health assets and never will: refusing here would
      // break every pre-daemon script, so this is "health not configured" and is logged as such.
      // tools/rknn3_daemon.py always passes the frozen assets (rk1828_onboard.HEALTH_*).
      log_.line("health baseline stage=" + stage + " skipped (no --health-model/weight/input)");
      return true;
    }
    const std::string logfile = (opt_.logdir.empty() ? std::string("/tmp") : opt_.logdir) +
                               "/health-" + stage + ".log";
    std::string argv_text;
    std::vector<const char*> argv;
    argv.push_back(opt_.health_exe.c_str());
    argv.push_back(opt_.health_model.c_str());
    argv.push_back(opt_.health_weight.c_str());
    argv.push_back("0x1");
    argv.push_back(opt_.health_input.c_str());
    argv.push_back("");
    argv.push_back("0");
    argv.push_back("1");
    argv.push_back("0");
    argv.push_back("path");
    argv.push_back("none");
    argv.push_back("1");
    argv.push_back(nullptr);

    const pid_t pid = ::fork();
    if (pid == 0) {
      const int fd = ::open(logfile.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
      if (fd >= 0) { ::dup2(fd, STDOUT_FILENO); ::dup2(fd, STDERR_FILENO); ::close(fd); }
      const int devnull = ::open("/dev/null", O_RDONLY);
      if (devnull >= 0) { ::dup2(devnull, STDIN_FILENO); ::close(devnull); }
      ::execvp(argv[0], const_cast<char* const*>(argv.data()));
      _exit(127);
    }
    if (pid < 0) {
      log_.line("health baseline stage=" + stage + " -> FAIL fork");
      failed_.store(true);
      return false;
    }
    // Hard timeout: the baseline is the one device call that must never wedge the daemon.
    int status = 0;
    int exit_code = -1;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(90);
    for (;;) {
      const pid_t w = ::waitpid(pid, &status, WNOHANG);
      if (w == pid) {
        exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        break;
      }
      if (std::chrono::steady_clock::now() > deadline) {
        ::kill(pid, SIGKILL);
        ::waitpid(pid, &status, 0);
        log_.line("health baseline stage=" + stage + " -> FAIL timeout 90s (killed)");
        failed_.store(true);
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    std::string text;
    {
      std::ifstream f(logfile, std::ios::binary);
      if (f) text.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    std::string checksum;
    const std::string needle = "baseline checksum:";
    const size_t pos = text.find(needle);
    if (pos != std::string::npos) {
      size_t p = pos + needle.size();
      while (p < text.size() && (text[p] == ' ' || text[p] == '\t')) ++p;
      while (p < text.size() && (std::isxdigit(static_cast<unsigned char>(text[p])) || text[p] == 'x' ||
                                 text[p] == 'X')) {
        checksum.push_back(text[p]);
        ++p;
      }
    }
    const bool code_ok = exit_code == 0;
    const bool cs_ok = !checksum.empty() && checksum == opt_.oracle;
    const bool ok = code_ok && cs_ok;
    log_.line("health baseline stage=" + stage + " checksum=" + (checksum.empty() ? "none" : checksum) +
              " exit=" + std::to_string(exit_code) + " oracle=" + opt_.oracle + " -> " + (ok ? "OK" : "FAIL"));
    if (!ok) failed_.store(true);
    return ok;
  }

  Options opt_;
  Log log_;
  std::map<std::string, std::unique_ptr<Session>> slots_;
  std::map<std::string, std::string> alias_;
  std::string default_key_;
  State state_ = State::STARTING;
  std::atomic<bool> failed_{false};
  bool hello_ok_ = false;
  bool device_owned_ = false;
  int lock_fd_ = -1;
  int health_runs_ = 0;
  int load_failures_ = 0;
  uint64_t loads_ = 0, runs_ = 0, last_use_ = 0;

  friend int run_service(Options opt);
};

std::atomic<bool> g_stop{false};
void on_signal(int sig) {
  // DESIGN.md D1: shutdown is QUIT only.  A signal cannot destroy contexts safely
  // (AGENTS.md:71: process exit does not stop DMA), so it is refused loudly.
  const char* msg = "[rknn3_service] signal received; shutting down is QUIT only, ignored\n";
  const ssize_t ignored = ::write(STDERR_FILENO, msg, std::strlen(msg));
  (void)ignored;
  (void)sig;
  g_stop.store(false);
}

int take_daemon_lock(const std::string& path, std::string* why) {
  if (path.empty()) return -1;
  const fs::path parent = fs::path(path).parent_path();
  if (!parent.empty()) fs::create_directories(parent);
  const int fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0644);
  if (fd < 0) { *why = "cannot open " + path; return -2; }
  if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
    *why = "ERR ALREADY_RUNNING " + path;
    ::close(fd);
    return -2;
  }
  return fd;
}

// One client connection in socket mode: a byte buffer plus its handshake state.
struct Conn {
  int fd = -1;
  std::string buf;
  bool hello_ok = false;
};

// Drain whatever is readable on one connection and dispatch every complete line.
// Returns 1 when the caller must shut down, -1 when the connection is finished.
int pump_connection(Daemon& d, Conn& c) {
  char chunk[4096];
  const ssize_t n = ::read(c.fd, chunk, sizeof chunk);
  if (n == 0) return -1;
  if (n < 0) {
    if (errno == EINTR || errno == EAGAIN) return 0;
    return -1;
  }
  c.buf.append(chunk, static_cast<size_t>(n));
  if (c.buf.size() > (1u << 22)) return -1;
  for (;;) {
    const size_t pos = c.buf.find('\n');
    if (pos == std::string::npos) return 0;
    std::string line = c.buf.substr(0, pos);
    c.buf.erase(0, pos + 1);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    if (!c.hello_ok && line.rfind("HELLO", 0) != 0) {
      try {
        write_all(c.fd, std::string("ERR NO_HELLO protocol v") + kProtocolVersion + "\n");
      } catch (const std::exception&) {
      }
      return -1;
    }
    bool quit = false;
    const std::string rep = d.handle(line, &quit);
    if (line.rfind("HELLO", 0) == 0 && rep.rfind("OK", 0) == 0) c.hello_ok = true;
    if (!rep.empty()) {
      try {
        write_all(c.fd, rep + "\n");
      } catch (const std::exception&) {
        return -1;   // client vanished; the task already ran and its outputs are on disk
      }
    }
    if (quit) return 1;
    if (line == "DETACH") return -1;              // a client leaving must not stop the daemon
    if (rep.rfind("ERR BAD_VERSION", 0) == 0) return -1;
  }
}

// Several clients may be attached (an experiment plus a --status probe).  Device work stays
// strictly serial: one line is handled to completion before the next is read, so there is no
// concurrent API call anywhere (rknn3_api.h has no thread-safety clause, DESIGN.md R7).
int serve_socket(Daemon& d, int srv) {
  std::vector<Conn> conns;
  std::vector<pollfd> pfds;
  for (;;) {
    pfds.clear();
    pfds.push_back(pollfd{srv, static_cast<short>(POLLIN), 0});
    for (const auto& c : conns) pfds.push_back(pollfd{c.fd, static_cast<short>(POLLIN), 0});
    const int ready = ::poll(pfds.data(), pfds.size(), -1);
    if (ready < 0) {
      if (errno == EINTR) continue;
      break;
    }
    for (size_t i = pfds.size(); i-- > 1;) {
      if (!(pfds[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
      const size_t ci = i - 1;
      if (ci >= conns.size()) continue;
      const int r = pump_connection(d, conns[ci]);
      if (r == 1) {
        for (const auto& c : conns) ::close(c.fd);
        return 1;
      }
      if (r < 0) {
        ::close(conns[ci].fd);
        conns.erase(conns.begin() + static_cast<long>(ci));
      }
    }
    if (pfds[0].revents & POLLIN) {
      const int fd = ::accept(srv, nullptr, nullptr);
      if (fd >= 0) conns.push_back(Conn{fd, std::string(), false});
    }
  }
  for (const auto& c : conns) ::close(c.fd);
  return 0;
}

int serve_fd(Daemon& d, int in_fd, int out_fd, bool socket_mode, std::string* last_tag) {
  LineReader reader(in_fd);
  std::string line;
  bool hello_ok = false;
  while (reader.next(&line)) {
    if (line.empty()) continue;
    if (socket_mode && !hello_ok) {
      if (line.rfind("HELLO", 0) != 0) {
        write_all(out_fd, "ERR NO_HELLO protocol v" + std::string(kProtocolVersion) + "\n");
        return 0;
      }
    }
    bool quit = false;
    std::string rep = d.handle(line, &quit);
    if (rep.empty()) continue;
    if (line.rfind("HELLO", 0) == 0 && rep.rfind("OK", 0) == 0) hello_ok = true;
    try {
      write_all(out_fd, rep + "\n");
    } catch (const std::exception&) {
      // Client vanished: the task already ran and its outputs are on disk (D5 "ABANDONED").
      if (last_tag) *last_tag = "abandoned";
      std::fprintf(stderr, "[rknn3_service] client gone while replying\n");
      break;
    }
    if (quit) return 1;
    if (rep.rfind("ERR BAD_VERSION", 0) == 0) return 0;
  }
  return 0;
}

int run_service(Options opt) {
  Daemon daemon(std::move(opt));
  if (!daemon.opt_.socket_mode) {
    daemon.banner();
    daemon.mark_serving();
    std::string tag;
    const int r = serve_fd(daemon, STDIN_FILENO, STDOUT_FILENO, false, &tag);
    (void)r;
    daemon.on_exit();
    return daemon.exit_code();
  }

  // socket mode: bind first (atomic single-instance), then the process lock.
  std::string why;
  const int daemon_lock = take_daemon_lock(daemon.opt_.daemon_lock, &why);
  if (daemon_lock == -2) {
    std::fprintf(stderr, "%s\n", why.c_str());
    return 2;
  }
  int srv = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (srv < 0) { std::fprintf(stderr, "socket() failed\n"); return 2; }
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (daemon.opt_.socket_path.size() >= sizeof(addr.sun_path)) {
    std::fprintf(stderr, "socket path too long: %s\n", daemon.opt_.socket_path.c_str());
    return 2;
  }
  std::strncpy(addr.sun_path, daemon.opt_.socket_path.c_str(), sizeof(addr.sun_path) - 1);
  if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    if (errno == EADDRINUSE) {
      // The path exists.  It may be a live owner or a stale file left by a killed process
      // (QUIT is the only clean exit, so a crash or SIGKILL always leaves one behind).
      // Probe it: an answer means a real instance, a refused connect means stale -> replace.
      const int probe = ::socket(AF_UNIX, SOCK_STREAM, 0);
      bool live = false;
      if (probe >= 0) {
        live = ::connect(probe, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0;
        ::close(probe);
      }
      if (live) {
        std::fprintf(stderr, "ERR ALREADY_RUNNING bind %s\n", daemon.opt_.socket_path.c_str());
        return 2;
      }
      std::fprintf(stderr, "note: replacing stale socket %s\n", daemon.opt_.socket_path.c_str());
      ::unlink(daemon.opt_.socket_path.c_str());
      if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::fprintf(stderr, "bind failed after stale-socket removal: %s\n", std::strerror(errno));
        return 2;
      }
    } else {
      std::fprintf(stderr, "bind failed: %s\n", std::strerror(errno));
      return 2;
    }
  }
  ::chmod(daemon.opt_.socket_path.c_str(), 0600);
  if (::listen(srv, 8) != 0) { std::fprintf(stderr, "listen failed\n"); return 2; }
  daemon.banner();
  daemon.mark_serving();
  daemon.log_.line("READY socket=" + daemon.opt_.socket_path + " max_slots=" +
                   std::to_string(daemon.opt_.max_slots) + (daemon.opt_.offline ? " offline-test" : ""));

  serve_socket(daemon, srv);
  ::close(srv);
  daemon.on_exit();
  if (daemon_lock >= 0) { ::flock(daemon_lock, LOCK_UN); ::close(daemon_lock); }
  return daemon.exit_code();
}

}  // namespace

int main(int argc, char** argv) {
  ::signal(SIGPIPE, SIG_IGN);
  ::signal(SIGTERM, on_signal);
  ::signal(SIGINT, on_signal);
  Options opt;
  if (argc > 1 && argv[1][0] != '-') {
    // Historical invocation: rknn3_service [core_mask] on stdin/stdout.
    opt.core_mask = static_cast<uint32_t>(std::stoul(argv[1], nullptr, 0));
    return run_service(std::move(opt));
  }
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&](const char* what) -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", what); std::exit(2); }
      return argv[++i];
    };
    if (a == "--stdio") opt.socket_mode = false;
    else if (a == "--socket") { opt.socket_mode = true; opt.socket_path = next("--socket"); }
    else if (a == "--core-mask") opt.core_mask = static_cast<uint32_t>(std::stoul(next("--core-mask"), nullptr, 0));
    else if (a == "--max-slots") opt.max_slots = std::stoi(next("--max-slots"));
    else if (a == "--free-after-run") opt.free_after_run = true;
    else if (a == "--destroy-gap-ms") opt.destroy_gap_ms = std::stoi(next("--destroy-gap-ms"));
    else if (a == "--no-destroy-on-quit") opt.no_destroy_on_quit = true;
    else if (a == "--destroy-on-quit") opt.no_destroy_on_quit = false;
    else if (a == "--log") opt.log_path = next("--log");
    else if (a == "--logdir") opt.logdir = next("--logdir");
    else if (a == "--daemon-lock") opt.daemon_lock = next("--daemon-lock");
    else if (a == "--device-lock") opt.device_lock = next("--device-lock");
    else if (a == "--health-exe") opt.health_exe = next("--health-exe");
    else if (a == "--health-model") opt.health_model = next("--health-model");
    else if (a == "--health-weight") opt.health_weight = next("--health-weight");
    else if (a == "--health-input") opt.health_input = next("--health-input");
    else if (a == "--oracle") opt.oracle = next("--oracle");
    else if (a == "--watchdog-ms") opt.watchdog_ms = std::stoull(next("--watchdog-ms"));
    else if (a == "--offline-test") opt.offline = true;
    else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  return run_service(std::move(opt));
}
