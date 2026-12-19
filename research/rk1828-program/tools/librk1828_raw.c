/* SPDX-License-Identifier: MIT */
/*
 * Zero-dependency C shared library for RK1828 `.rknn`-free Raw Direct Control.
 * Speaks directly to `/dev/pcie-rkep-*` (Layer 1/2/3) + RAM-patched `RawNpuService`
 * (`0x7100..0x7107`) + direct `PCIE_EP_DMA_XFER_BLOCK` coherent eDMA transfers.
 */
#define _GNU_SOURCE

#include "rk1828_raw.h"

#include <errno.h>
#include <fcntl.h>
#include <linux/ioctl.h>
#include <linux/types.h>
#include <sched.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* Exact UAPI definitions from /usr/src/pcie-rkep-3.3.1/rk-pcie-ep.h */
struct rkep_dma_cache_cfg {
    __u64 addr;
    __u32 size;
};

struct rkep_dma_block {
    __u64 bus_paddr;
    __u64 local_paddr;
    __u32 size;
};

struct rkep_dma_block_req {
    __u16 vir_id;
    __u8  chn;
    __u8  wr;
    __u32 flag;
    struct rkep_dma_block block;
};

struct rkep_cont_buf_param {
    __u64 dma_addr;
    __u32 size;
};

#define RKEP_IOC_BASE                       'P'
#define RKEP_DMA_CACHE_INVALIDE             _IOW(RKEP_IOC_BASE, 0x01, struct rkep_dma_cache_cfg)
#define RKEP_DMA_CACHE_FLUSH                _IOW(RKEP_IOC_BASE, 0x02, struct rkep_dma_cache_cfg)
#define RKEP_SET_MMAP_RESOURCE              _IOW(RKEP_IOC_BASE, 0x06, int)
#define RKEP_REQUEST_VIRTUAL_ID             _IOR(RKEP_IOC_BASE, 0x10, int)
#define RKEP_RELEASE_VIRTUAL_ID             _IOW(RKEP_IOC_BASE, 0x11, int)
#define RKEP_RAISE_IRQ_USER                 _IOW(RKEP_IOC_BASE, 0x12, int)
#define RKEP_OBJ_INFO_SYNC                  _IOW(RKEP_IOC_BASE, 0x14, int)
#define RKEP_DMA_XFER_BLOCK                 _IOW(RKEP_IOC_BASE, 0x20, struct rkep_dma_block_req)
#define RKEP_CONTINUOUS_BUFFER_ALLOC        _IOWR(RKEP_IOC_BASE, 0x30, struct rkep_cont_buf_param)
#define RKEP_CONTINUOUS_BUFFER_FREE         _IOW(RKEP_IOC_BASE, 0x31, struct rkep_cont_buf_param)
#define RKEP_SET_MMAP_CONTINUOUS_BUFFER     _IOW(RKEP_IOC_BASE, 0x32, struct rkep_cont_buf_param)

#if defined(__has_include) && __has_include("/usr/src/pcie-rkep-3.3.1/rk-pcie-ep.h")
#include "/usr/src/pcie-rkep-3.3.1/rk-pcie-ep.h"
_Static_assert(RKEP_DMA_CACHE_INVALIDE == PCIE_DMA_CACHE_INVALIDE, "ioctl mismatch");
_Static_assert(RKEP_DMA_CACHE_FLUSH == PCIE_DMA_CACHE_FLUSH, "ioctl mismatch");
_Static_assert(RKEP_SET_MMAP_RESOURCE == PCIE_EP_SET_MMAP_RESOURCE, "ioctl mismatch");
_Static_assert(RKEP_REQUEST_VIRTUAL_ID == PCIE_EP_REQUEST_VIRTUAL_ID, "ioctl mismatch");
_Static_assert(RKEP_RELEASE_VIRTUAL_ID == PCIE_EP_RELEASE_VIRTUAL_ID, "ioctl mismatch");
_Static_assert(RKEP_RAISE_IRQ_USER == PCIE_EP_RAISE_IRQ_USER, "ioctl mismatch");
_Static_assert(RKEP_OBJ_INFO_SYNC == PCIE_EP_OBJ_INFO_SYNC, "ioctl mismatch");
_Static_assert(RKEP_DMA_XFER_BLOCK == PCIE_EP_DMA_XFER_BLOCK, "ioctl mismatch");
_Static_assert(RKEP_CONTINUOUS_BUFFER_ALLOC == PCIE_EP_CONTINUOUS_BUFFER_ALLOC, "ioctl mismatch");
_Static_assert(RKEP_CONTINUOUS_BUFFER_FREE == PCIE_EP_CONTINUOUS_BUFFER_FREE, "ioctl mismatch");
_Static_assert(RKEP_SET_MMAP_CONTINUOUS_BUFFER == PCIE_EP_SET_MMAP_RESOURCE_CONTINUOUS_BUFFER, "ioctl mismatch");
#endif

#define RKEP_MMAP_RES_BAR0                  1
#define RKEP_OBJ_INFO_MAGIC                 0x524B4550U
#define BAR0_MAP_BYTES                      0x400000UL
#define RING_SLOT_BYTES                     0x40000U
#define FIRST_SLICE_MAX                     (RING_SLOT_BYTES - 0x100U)
#define RAW_N_SEND                          1U
#define RAW_N_RECV                          7U
#define BULK_DMA_BUF_BYTES                  0x200000U   /* 2 MiB persistent coherent staging */

#define SEND_HDR_MAGIC                      0x000CAFFEU
#define SEND_REC_MAGIC                      0xBBB1BAACU
#define RPC_MAGIC                           0x05019D62U
#define RPC_VERSION                         0x01352891U

typedef struct {
    uint64_t dma_addr;
    uint32_t size;
    uint8_t *map;
} rkep_coh_buf_t;

struct rk1828_raw_ctx {
    int            fd;
    int            mutex_fd;
    int            vid;
    int            hold_on_unconfirmed_destroy;
    int            armed;
    int            task_created;
    int            destroy_confirmed;
    int            sent_any_rpc;
    volatile uint8_t *bar0;
    uint32_t       ring_base;
    uint32_t       msg_base;
    uint32_t       send_ring;
    uint32_t       recv_ring;
    uint64_t       send0_ep_phy;
    uint32_t       send_seq;
    uint32_t       recv_seq;
    uint32_t       session_id;
    uint64_t       host_msg_id;
    uint32_t       rpc_seq;
    int            rpc_tainted;
    int            mock_mode;
    rk1828_raw_mock_rpc_fn_t mock_fn;
    void          *mock_user;
    rkep_coh_buf_t send_slot;
    rkep_coh_buf_t recv_slots[RAW_N_RECV];
    rkep_coh_buf_t bulk_dma;
    char           last_err[512];
};

static uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void sleep_us(unsigned int us) {
    struct timespec ts;
    ts.tv_sec = us / 1000000U;
    ts.tv_nsec = (long)(us % 1000000U) * 1000L;
    nanosleep(&ts, NULL);
}

static void set_err(rk1828_raw_ctx_t *ctx, const char *fmt, ...) {
    if (!ctx) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(ctx->last_err, sizeof(ctx->last_err), fmt, ap);
    va_end(ap);
}

static inline uint8_t bar0_r8(const rk1828_raw_ctx_t *c, uint32_t off) {
    return c->bar0[off];
}
static inline void bar0_w8(rk1828_raw_ctx_t *c, uint32_t off, uint8_t v) {
    c->bar0[off] = v;
}
static inline uint32_t bar0_r32(const rk1828_raw_ctx_t *c, uint32_t off) {
    return *(const volatile uint32_t *)(c->bar0 + off);
}
static inline void bar0_w32(rk1828_raw_ctx_t *c, uint32_t off, uint32_t v) {
    *(volatile uint32_t *)(c->bar0 + off) = v;
}
static inline uint64_t bar0_r64(const rk1828_raw_ctx_t *c, uint32_t off) {
    uint32_t lo = bar0_r32(c, off);
    uint32_t hi = bar0_r32(c, off + 4U);
    return (uint64_t)lo | ((uint64_t)hi << 32);
}
static inline void bar0_w64(rk1828_raw_ctx_t *c, uint32_t off, uint64_t v) {
    bar0_w32(c, off, (uint32_t)v);
    bar0_w32(c, off + 4U, (uint32_t)(v >> 32));
}

static inline uint32_t le_r32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
static inline int32_t le_ri32(const uint8_t *p) {
    int32_t v;
    memcpy(&v, p, 4);
    return v;
}
static inline uint64_t le_r64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}
static inline void le_w32(uint8_t *p, uint32_t v) {
    memcpy(p, &v, 4);
}
static inline void le_w64(uint8_t *p, uint64_t v) {
    memcpy(p, &v, 8);
}

static int cfg_read_u32(rk1828_raw_ctx_t *ctx, off_t off, uint32_t *out) {
    uint32_t val = 0;
    ssize_t n = pread(ctx->fd, &val, 4, off);
    if (n != 4) {
        set_err(ctx, "PCI config pread(0x%lx) failed: n=%zd errno=%d", (long)off, n, errno);
        return -EIO;
    }
    *out = val;
    return 0;
}

static int cfg_write_u32(rk1828_raw_ctx_t *ctx, off_t off, uint32_t val) {
    ssize_t n = pwrite(ctx->fd, &val, 4, off);
    if (n != 4) {
        set_err(ctx, "PCI config pwrite(0x%lx) failed: n=%zd errno=%d", (long)off, n, errno);
        return -EIO;
    }
    return 0;
}

static int alloc_coherent(rk1828_raw_ctx_t *ctx, uint32_t size, rkep_coh_buf_t *out) {
    memset(out, 0, sizeof(*out));
    struct rkep_cont_buf_param p;
    memset(&p, 0, sizeof(p));
    p.size = size;
    if (ioctl(ctx->fd, RKEP_CONTINUOUS_BUFFER_ALLOC, &p) < 0 || p.dma_addr == 0) {
        set_err(ctx, "RKEP_CONTINUOUS_BUFFER_ALLOC(%u) failed: errno=%d", size, errno);
        return -ENOMEM;
    }
    struct rkep_cont_buf_param mp;
    memset(&mp, 0, sizeof(mp));
    mp.dma_addr = p.dma_addr;
    mp.size = size;
    if (ioctl(ctx->fd, RKEP_SET_MMAP_CONTINUOUS_BUFFER, &mp) < 0) {
        int e = errno;
        (void)ioctl(ctx->fd, RKEP_CONTINUOUS_BUFFER_FREE, &p);
        set_err(ctx, "RKEP_SET_MMAP_CONTINUOUS_BUFFER failed: errno=%d", e);
        return -EIO;
    }
    void *m = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, ctx->fd, 0);
    if (m == MAP_FAILED) {
        int e = errno;
        (void)ioctl(ctx->fd, RKEP_CONTINUOUS_BUFFER_FREE, &p);
        set_err(ctx, "mmap coherent(%u) failed: errno=%d", size, e);
        return -ENOMEM;
    }
    memset(m, 0, size < 512U ? size : 512U);
    out->dma_addr = p.dma_addr;
    out->size = size;
    out->map = (uint8_t *)m;
    return 0;
}

static void free_coherent(rk1828_raw_ctx_t *ctx, rkep_coh_buf_t *b) {
    if (!b || !b->dma_addr) return;
    if (b->map) {
        munmap(b->map, b->size);
        b->map = NULL;
    }
    struct rkep_cont_buf_param p;
    memset(&p, 0, sizeof(p));
    p.dma_addr = b->dma_addr;
    p.size = b->size;
    (void)ioctl(ctx->fd, RKEP_CONTINUOUS_BUFFER_FREE, &p);
    b->dma_addr = 0;
    b->size = 0;
}

static int is_ring_initialized(const rk1828_raw_ctx_t *ctx, uint32_t rbase) {
    uint32_t ns = bar0_r32(ctx, rbase + 0x08U);
    uint32_t nr = bar0_r32(ctx, rbase + 0x0CU);
    uint64_t ssz = bar0_r64(ctx, rbase + 0x10U);
    uint64_t rsz = bar0_r64(ctx, rbase + 0x18U);
    return (ns >= 1U && ns <= 7U && nr >= 1U && nr <= 7U &&
            ssz == RING_SLOT_BYTES && rsz == RING_SLOT_BYTES);
}

static int set_elbi_irq_flag(rk1828_raw_ctx_t *ctx) {
    uint32_t dummy = 0;
    if (cfg_read_u32(ctx, 0xE10, &dummy) < 0) return -EIO;
    uint64_t deadline = mono_ns() + 2000000000ULL;
    while (1) {
        uint32_t cur = 0;
        if (cfg_read_u32(ctx, 0xE10, &cur) < 0) return -EIO;
        if (cur == 0) {
            if (cfg_write_u32(ctx, 0xE10, (uint32_t)ctx->vid) < 0) return -EIO;
            uint32_t chk = 0;
            if (cfg_read_u32(ctx, 0xE10, &chk) < 0) return -EIO;
            if (chk == (uint32_t)ctx->vid) break;
        }
        if (mono_ns() >= deadline) {
            set_err(ctx, "ELBI 0xe10 lock timeout on vid=%d", ctx->vid);
            return -ETIMEDOUT;
        }
        sleep_us(200);
    }
    off_t reg = (off_t)(0xE20 + 4 * (ctx->vid >> 5));
    uint32_t bit = 1U << (ctx->vid & 31);
    uint32_t cur_flag = 0;
    while (1) {
        if (cfg_read_u32(ctx, reg, &cur_flag) < 0) return -EIO;
        if ((cur_flag & bit) == 0) break;
        if (mono_ns() >= deadline) {
            set_err(ctx, "ELBI 0x%lx bit busy timeout", (long)reg);
            return -ETIMEDOUT;
        }
        sleep_us(200);
    }
    return cfg_write_u32(ctx, reg, cur_flag | bit);
}

static int send_ctrl_msg(
    rk1828_raw_ctx_t *ctx,
    uint32_t mtype,
    const uint8_t *payload,
    uint32_t plen,
    int has_ack_wait,
    uint32_t ack_off,
    uint8_t ack_val
) {
    /* Hard Rule 5: forbid service_id=2, cmd=2 */
    if (mtype == 3U) {
        if (plen != 12U) {
            set_err(ctx, "invalid type=3 ctrl msg len=%u", plen);
            return -EINVAL;
        }
        uint32_t srv = le_r32(payload);
        uint32_t cmd = le_r32(payload + 4);
        if (srv == 2U && cmd == 2U) {
            set_err(ctx, "forbidden ctrl msg service_id=2 cmd=2 (Hard Rule 5)");
            return -EPERM;
        }
    } else if (mtype != 1U && mtype != 2U) {
        set_err(ctx, "invalid ctrl msg type=%u", mtype);
        return -EINVAL;
    }

    for (uint32_t i = 0; i < plen; i++) {
        bar0_w8(ctx, ctx->msg_base + 0x0DU + i, payload[i]);
    }
    bar0_w32(ctx, ctx->msg_base + 0x00U, mtype);
    bar0_w32(ctx, ctx->msg_base + 0x04U, (uint32_t)ctx->vid);
    bar0_w32(ctx, ctx->msg_base + 0x08U, plen);
    bar0_w8(ctx, ctx->msg_base + 0x0CU, 1U);

    int rc = set_elbi_irq_flag(ctx);
    if (rc < 0) return rc;

    int irq_idx = 0;
    if (ioctl(ctx->fd, RKEP_RAISE_IRQ_USER, &irq_idx) < 0) {
        set_err(ctx, "RKEP_RAISE_IRQ_USER(0) failed: errno=%d", errno);
        return -EIO;
    }

    off_t reg = (off_t)(0xE20 + 4 * (ctx->vid >> 5));
    uint32_t bit = 1U << (ctx->vid & 31);
    uint64_t deadline = mono_ns() + 3000000000ULL;
    while (mono_ns() < deadline) {
        uint32_t fl = 0;
        if (cfg_read_u32(ctx, reg, &fl) < 0) return -EIO;
        if (bar0_r8(ctx, ctx->msg_base + 0x0CU) == 0U &&
            (fl & bit) == 0U &&
            (!has_ack_wait || bar0_r8(ctx, ack_off) == ack_val)) {
            return 0;
        }
        sleep_us(200);
    }
    set_err(ctx, "ctrl msg type=%u ACK timeout on vid=%d", mtype, ctx->vid);
    return -ETIMEDOUT;
}

static int acquire_mutex(rk1828_raw_ctx_t *ctx, const char *mutex_path) {
    if (!mutex_path || !mutex_path[0]) return 0;
    int mfd = open(mutex_path, O_RDWR | O_CLOEXEC);
    if (mfd < 0 && errno == EACCES) {
        mfd = open(mutex_path, O_RDONLY | O_CLOEXEC);
    } else if (mfd < 0 && errno == ENOENT) {
        mfd = open(mutex_path, O_CREAT | O_RDWR | O_CLOEXEC, 0666);
        if (mfd >= 0) (void)fchmod(mfd, 0666);
    }
    if (mfd < 0) {
        set_err(ctx, "open mutex %s failed: errno=%d", mutex_path, errno);
        return -EIO;
    }
    if (flock(mfd, LOCK_EX | LOCK_NB) < 0) {
        int e = errno;
        close(mfd);
        set_err(ctx, "channel mutex %s already locked (errno=%d)", mutex_path, e);
        return -EBUSY;
    }
    ctx->mutex_fd = mfd;
    return 0;
}

static int send_one_chunk(rk1828_raw_ctx_t *ctx, const uint8_t *chunk, uint32_t sz, uint32_t timeout_ms) {
    if (sz == 0 || sz > RING_SLOT_BYTES) {
        set_err(ctx, "invalid SEND chunk size %u", sz);
        return -EINVAL;
    }
    memcpy(ctx->send_slot.map, chunk, sz);
    bar0_w8(ctx, ctx->send_ring + 0x38U, 2U);

    struct rkep_dma_block_req req;
    memset(&req, 0, sizeof(req));
    req.vir_id = 0;
    req.chn = 1;
    req.wr = 1;
    req.flag = 0;
    req.block.bus_paddr = ctx->send0_ep_phy;
    req.block.local_paddr = ctx->send_slot.dma_addr;
    req.block.size = sz;
    if (ioctl(ctx->fd, RKEP_DMA_XFER_BLOCK, &req) < 0) {
        set_err(ctx, "SEND RKEP_DMA_XFER_BLOCK failed: errno=%d", errno);
        return -EIO;
    }

    bar0_w32(ctx, ctx->send_ring + 0x28U, sz);
    bar0_w32(ctx, ctx->send_ring + 0x30U, ctx->send_seq);
    bar0_w8(ctx, ctx->send_ring + 0x38U, 1U);

    uint64_t t0 = mono_ns();
    uint64_t spin_until = t0 + 150000ULL; /* 150 us fast spin */
    uint64_t deadline = t0 + (uint64_t)timeout_ms * 1000000ULL;
    uint64_t next_rebind = t0 + 250000000ULL;
    int rebinds = 0;

    while (bar0_r8(ctx, ctx->send_ring + 0x38U) != 0U) {
        uint64_t now = mono_ns();
        if (ctx->send_seq == 0U && rebinds < 16 && now >= next_rebind) {
            rebinds++;
            next_rebind = now + 400000000ULL;
            uint8_t bind_pay[12];
            le_w32(bind_pay + 0, 2U);
            le_w32(bind_pay + 4, 1U);
            le_w32(bind_pay + 8, (uint32_t)ctx->vid);
            (void)send_ctrl_msg(ctx, 3U, bind_pay, 12U, 0, 0, 0);
            continue;
        }
        if (now >= deadline) {
            set_err(ctx, "send_slot[0] flag clear timeout at seq=%u", ctx->send_seq);
            return -ETIMEDOUT;
        }
        if (now < spin_until) sched_yield();
        else sleep_us(50);
    }
    ctx->send_seq++;
    return 0;
}

static int send_rpc_frame(rk1828_raw_ctx_t *ctx, const uint8_t *body, uint32_t total_len, uint32_t timeout_ms) {
    uint32_t first_slice = total_len < FIRST_SLICE_MAX ? total_len : FIRST_SLICE_MAX;
    uint8_t chunk[RING_SLOT_BYTES];
    memset(chunk, 0, 0x100U);
    memcpy(chunk + 0x00U, "SEND", 4);
    le_w32(chunk + 0x04U, ctx->session_id);
    le_w32(chunk + 0x08U, SEND_HDR_MAGIC);
    le_w32(chunk + 0x0CU, total_len);
    le_w32(chunk + 0x10U, 0U);
    le_w32(chunk + 0x14U, SEND_REC_MAGIC);
    le_w64(chunk + 0x18U, ctx->host_msg_id++);
    le_w32(chunk + 0x20U, 0U);
    le_w32(chunk + 0x24U, first_slice);
    if (first_slice > 0 && body) {
        memcpy(chunk + 0x100U, body, first_slice);
    }
    int rc = send_one_chunk(ctx, chunk, 0x100U + first_slice, timeout_ms);
    if (rc < 0) return rc;

    uint32_t pos = first_slice;
    while (pos < total_len) {
        uint32_t take = (total_len - pos) < RING_SLOT_BYTES ? (total_len - pos) : RING_SLOT_BYTES;
        rc = send_one_chunk(ctx, body + pos, take, timeout_ms);
        if (rc < 0) return rc;
        pos += take;
    }
    return 0;
}

static int recv_rpc_frame(
    rk1828_raw_ctx_t *ctx,
    uint8_t *out_body,
    uint32_t max_body_len,
    uint32_t *out_actual_len,
    uint32_t timeout_ms
) {
    uint64_t t0 = mono_ns();
    uint64_t spin_until = t0 + 250000ULL; /* 250 us low-latency spin */
    uint64_t deadline = t0 + (uint64_t)timeout_ms * 1000000ULL;

    uint8_t hdr_buf[0x100];
    int have_hdr = 0;
    uint32_t body_needed = 0;
    uint32_t assembled_hdr = 0;
    uint32_t assembled_body = 0;

    while (mono_ns() < deadline) {
        int progressed = 0;
        uint32_t want_seq = ctx->recv_seq;
        for (uint32_t sl = 0; sl < RAW_N_RECV; sl++) {
            uint32_t slot_off = ctx->recv_ring + sl * 0x40U;
            uint32_t flag_off = slot_off + 0x38U;
            if (bar0_r8(ctx, flag_off) == 1U && bar0_r32(ctx, slot_off + 0x30U) == want_seq) {
                uint32_t used_len = bar0_r32(ctx, slot_off + 0x10U);
                if (used_len == 0 || used_len > RING_SLOT_BYTES) {
                    set_err(ctx, "invalid recv used_len=%u on slot=%u", used_len, sl);
                    return -EPROTO;
                }
                const uint8_t *src = ctx->recv_slots[sl].map;
                uint32_t rem = used_len;
                uint32_t off = 0;
                if (!have_hdr) {
                    uint32_t htake = (0x100U - assembled_hdr) < rem ? (0x100U - assembled_hdr) : rem;
                    memcpy(hdr_buf + assembled_hdr, src, htake);
                    assembled_hdr += htake;
                    off += htake;
                    rem -= htake;
                    if (assembled_hdr == 0x100U) {
                        if (memcmp(hdr_buf, "SEND", 4) != 0 ||
                            le_r32(hdr_buf + 0x08U) != SEND_HDR_MAGIC ||
                            le_r32(hdr_buf + 0x14U) != SEND_REC_MAGIC) {
                            set_err(ctx, "invalid SEND reply header magics");
                            return -EPROTO;
                        }
                        body_needed = le_r32(hdr_buf + 0x0CU);
                        if (body_needed > max_body_len) {
                            set_err(ctx, "reply body %u exceeds buffer %u", body_needed, max_body_len);
                            return -EMSGSIZE;
                        }
                        have_hdr = 1;
                    }
                }
                if (have_hdr && rem > 0) {
                    uint32_t btake = (body_needed - assembled_body) < rem ? (body_needed - assembled_body) : rem;
                    if (btake > 0 && out_body) {
                        memcpy(out_body + assembled_body, src + off, btake);
                        assembled_body += btake;
                    }
                }
                memset(ctx->recv_slots[sl].map, 0, used_len < 512U ? used_len : 512U);
                bar0_w8(ctx, flag_off, 0U);
                ctx->recv_seq++;
                progressed = 1;
                if (have_hdr && assembled_body >= body_needed) {
                    if (out_actual_len) *out_actual_len = body_needed;
                    return 0;
                }
                break;
            }
        }
        if (!progressed) {
            if (mono_ns() < spin_until) sched_yield();
            else sleep_us(50);
        }
    }
    set_err(ctx, "timeout waiting for SEND reply (%u/%u B)", assembled_body, body_needed);
    return -ETIMEDOUT;
}

static int raw_rpc_call(
    rk1828_raw_ctx_t *ctx,
    uint32_t opcode,
    const uint8_t *payload,
    uint32_t payload_len,
    uint8_t *out_payload,
    uint32_t max_out_payload,
    uint32_t *out_actual_payload,
    uint32_t timeout_ms
) {
    if (!ctx || (!ctx->mock_mode && ctx->fd < 0)) return -EINVAL;
    if (ctx->rpc_tainted) {
        set_err(ctx, "RPC session tainted by prior timeout or sequence mismatch; close and reopen");
        return -EBADFD;
    }
    if (payload_len > 0x1400U) {
        set_err(ctx, "RPC payload %u exceeds raw control limit", payload_len);
        return -EINVAL;
    }
    uint32_t req_len = 0x80U + payload_len;
    uint32_t expected_seq = ++ctx->rpc_seq;
    uint8_t req_buf[0x1500];
    memset(req_buf, 0, 0x80U);
    le_w32(req_buf + 0x00U, RPC_MAGIC);
    le_w32(req_buf + 0x04U, RPC_VERSION);
    le_w64(req_buf + 0x08U, 0xFFFFFFFFFFFFFFFFULL);
    le_w32(req_buf + 0x24U, expected_seq);
    le_w32(req_buf + 0x30U, RPC_VERSION);
    le_w32(req_buf + 0x34U, opcode);
    le_w64(req_buf + 0x38U, req_len);
    if (payload_len > 0 && payload) {
        memcpy(req_buf + 0x80U, payload, payload_len);
    }

    uint8_t rep_buf[0x1800];
    uint32_t rep_len = 0;
    int rc = 0;
    if (ctx->mock_mode) {
        if (!ctx->mock_fn) return -EINVAL;
        ctx->sent_any_rpc = 1;
        rc = ctx->mock_fn(ctx->mock_user, req_buf, req_len, rep_buf, sizeof(rep_buf), &rep_len, timeout_ms);
        if (rc < 0) {
            ctx->rpc_tainted = 1;
            set_err(ctx, "mock RPC transport failed (op=0x%x seq=%u rc=%d)", opcode, expected_seq, rc);
            return rc;
        }
    } else {
        rc = send_rpc_frame(ctx, req_buf, req_len, 5000U);
        if (rc < 0) {
            ctx->rpc_tainted = 1;
            return rc;
        }
        ctx->sent_any_rpc = 1;
        rc = recv_rpc_frame(ctx, rep_buf, sizeof(rep_buf), &rep_len, timeout_ms);
        if (rc < 0) {
            ctx->rpc_tainted = 1;
            return rc;
        }
    }

    if (rep_len < 0x84U) {
        ctx->rpc_tainted = 1;
        set_err(ctx, "short RPC reply %u < 0x84 (op=0x%x seq=%u)", rep_len, opcode, expected_seq);
        return -EPROTO;
    }
    uint32_t got_magic = le_r32(rep_buf + 0x00U);
    uint32_t got_op    = le_r32(rep_buf + 0x34U);
    uint32_t got_seq   = le_r32(rep_buf + 0x24U);
    if (got_magic != RPC_MAGIC || got_op != opcode || got_seq != expected_seq) {
        ctx->rpc_tainted = 1;
        set_err(ctx, "RPC reply mismatch (magic=0x%x op=0x%x/0x%x seq=%u/%u)",
                got_magic, got_op, opcode, got_seq, expected_seq);
        return -EPROTO;
    }
    uint32_t pay_len = rep_len - 0x80U;
    if (pay_len >= 16U &&
        le_ri32(rep_buf + 0x80U) < 0 &&
        le_r32(rep_buf + 0x84U) == RK1828_RAW_BRIDGE_ERR_MAGIC0 &&
        le_r32(rep_buf + 0x88U) == RK1828_RAW_BRIDGE_ERR_MAGIC1) {
        int bridge_rc = (int)le_ri32(rep_buf + 0x80U);
        if (bridge_rc == RK1828_RAW_ERR_BRIDGE_TIMEOUT || bridge_rc == -ETIMEDOUT) {
            ctx->rpc_tainted = 1;
            set_err(ctx, "subsoc->node2 bridge timeout (op=0x%x seq=%u rc=%d); session tainted",
                    opcode, expected_seq, bridge_rc);
        } else {
            set_err(ctx, "subsoc bridge error (op=0x%x seq=%u rc=%d)",
                    opcode, expected_seq, bridge_rc);
        }
        return bridge_rc;
    }
    uint32_t copy_len = pay_len < max_out_payload ? pay_len : max_out_payload;
    if (copy_len > 0 && out_payload) {
        memcpy(out_payload, rep_buf + 0x80U, copy_len);
    }
    if (out_actual_payload) *out_actual_payload = pay_len;
    return 0;
}

uint32_t rk1828_raw_abi_version(void) {
    return RK1828_RAW_ABI_VERSION;
}

const char *rk1828_raw_last_error(const rk1828_raw_ctx_t *ctx) {
    return ctx ? ctx->last_err : "null context";
}

int rk1828_raw_virtual_id(const rk1828_raw_ctx_t *ctx) {
    return ctx ? ctx->vid : -1;
}

int rk1828_raw_is_tainted(const rk1828_raw_ctx_t *ctx) {
    return ctx ? ctx->rpc_tainted : 1;
}

uint32_t rk1828_raw_rpc_seq(const rk1828_raw_ctx_t *ctx) {
    return ctx ? ctx->rpc_seq : 0U;
}

int rk1828_raw_open_mock(
    rk1828_raw_mock_rpc_fn_t mock_fn,
    void *user_data,
    rk1828_raw_ctx_t **out_ctx
) {
    if (!out_ctx || !mock_fn) return -EINVAL;
    *out_ctx = NULL;
    rk1828_raw_ctx_t *ctx = (rk1828_raw_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return -ENOMEM;
    ctx->fd = -1;
    ctx->mutex_fd = -1;
    ctx->vid = 1;
    ctx->mock_mode = 1;
    ctx->mock_fn = mock_fn;
    ctx->mock_user = user_data;
    *out_ctx = ctx;
    return 0;
}

int rk1828_raw_read_err_event(rk1828_raw_ctx_t *ctx, uint8_t out_err32[32]) {
    if (!ctx || !ctx->bar0 || !out_err32) return -EINVAL;
    for (uint32_t i = 0; i < 8U; i++) {
        uint32_t w = bar0_r32(ctx, 0x5802CU + 4U * i);
        le_w32(out_err32 + 4U * i, w);
    }
    return 0;
}

int rk1828_raw_open(
    const char *dev_path,
    const char *mutex_path,
    int hold_on_unconfirmed_destroy,
    rk1828_raw_ctx_t **out_ctx,
    char *err_buf,
    size_t err_buf_sz
) {
    if (!out_ctx) return -EINVAL;
    *out_ctx = NULL;

    rk1828_raw_ctx_t *ctx = (rk1828_raw_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return -ENOMEM;
    ctx->fd = -1;
    ctx->mutex_fd = -1;
    ctx->vid = -1;
    ctx->hold_on_unconfirmed_destroy = hold_on_unconfirmed_destroy;
    {
        static volatile uint32_t g_raw_sid_seq = 0U;
        uint32_t seq = __atomic_add_fetch(&g_raw_sid_seq, 1U, __ATOMIC_RELAXED) & 0xFFU;
        uint32_t ms8 = (uint32_t)(mono_ns() / 1000000ULL) & 0xFFU;
        ctx->session_id = 0x10000000U | (((uint32_t)getpid() & 0xFFFU) << 16) | (ms8 << 8) | seq;
    }

    const char *eff_dev = (dev_path && dev_path[0]) ? dev_path : "/dev/pcie-rkep-0000:02:00.0";
    const char *eff_mtx = mutex_path ? mutex_path : "/tmp/rk1828-host-client.lock";

    int rc = acquire_mutex(ctx, eff_mtx);
    if (rc < 0) goto fail;

    ctx->fd = open(eff_dev, O_RDWR | O_CLOEXEC);
    if (ctx->fd < 0) {
        rc = -errno;
        set_err(ctx, "open(%s) failed: errno=%d", eff_dev, errno);
        goto fail;
    }

    int res_bar0 = RKEP_MMAP_RES_BAR0;
    if (ioctl(ctx->fd, RKEP_SET_MMAP_RESOURCE, &res_bar0) < 0) {
        rc = -errno;
        set_err(ctx, "RKEP_SET_MMAP_RESOURCE(BAR0) failed: errno=%d", errno);
        goto fail;
    }
    void *b0 = mmap(NULL, BAR0_MAP_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, ctx->fd, 0);
    if (b0 == MAP_FAILED) {
        rc = -errno;
        set_err(ctx, "mmap(BAR0) failed: errno=%d", errno);
        goto fail;
    }
    ctx->bar0 = (volatile uint8_t *)b0;

    int obj_off = 0x58000;
    if (ioctl(ctx->fd, RKEP_OBJ_INFO_SYNC, &obj_off) < 0) {
        rc = -errno;
        set_err(ctx, "RKEP_OBJ_INFO_SYNC(0x58000) failed: errno=%d", errno);
        goto fail;
    }

    uint32_t magic = bar0_r32(ctx, 0x58000U);
    if (magic != RKEP_OBJ_INFO_MAGIC) {
        rc = -ENODEV;
        set_err(ctx, "BAR0+0x58000 magic=0x%08x (expected 0x524b4550)", magic);
        goto fail;
    }

    int vid = -1;
    if (ioctl(ctx->fd, RKEP_REQUEST_VIRTUAL_ID, &vid) < 0 || vid <= 0 || vid > 7) {
        rc = -EBUSY;
        set_err(ctx, "RKEP_REQUEST_VIRTUAL_ID failed: vid=%d errno=%d", vid, errno);
        goto fail;
    }
    ctx->vid = vid;

    for (int ov = 2; ov <= 7; ov++) {
        if (ov == vid) continue;
        uint32_t obase = 0x59000U + (uint32_t)ov * 0x1000U;
        if (is_ring_initialized(ctx, obase) && bar0_r8(ctx, obase) == 1U) {
            rc = -EBUSY;
            set_err(ctx, "conflicting active BAR0 channel on vid=%d", ov);
            goto fail;
        }
    }

    ctx->ring_base = 0x59000U + (uint32_t)vid * 0x1000U;
    ctx->msg_base  = ctx->ring_base + 0x400U;
    ctx->send_ring = ctx->ring_base + 0x20U;
    ctx->recv_ring = ctx->ring_base + 0x20U + RAW_N_SEND * 0x40U;

    for (uint32_t i = 0; i < RAW_N_RECV; i++) {
        rc = alloc_coherent(ctx, RING_SLOT_BYTES, &ctx->recv_slots[i]);
        if (rc < 0) goto fail;
    }
    rc = alloc_coherent(ctx, RING_SLOT_BYTES, &ctx->send_slot);
    if (rc < 0) goto fail;
    rc = alloc_coherent(ctx, BULK_DMA_BUF_BYTES, &ctx->bulk_dma);
    if (rc < 0) goto fail;

    ctx->armed = 1;

    uint32_t zero_dw = (0x20U + (RAW_N_SEND + RAW_N_RECV) * 0x40U) / 4U;
    for (uint32_t i = 0; i < zero_dw; i++) bar0_w32(ctx, ctx->ring_base + 4U * i, 0U);
    for (uint32_t i = 0; i < 16U; i++) bar0_w32(ctx, ctx->msg_base + 4U * i, 0U);

    bar0_w8(ctx, ctx->ring_base + 0x00U, 1U);
    bar0_w32(ctx, ctx->ring_base + 0x08U, RAW_N_SEND);
    bar0_w32(ctx, ctx->ring_base + 0x0CU, RAW_N_RECV);
    bar0_w64(ctx, ctx->ring_base + 0x10U, RING_SLOT_BYTES);
    bar0_w64(ctx, ctx->ring_base + 0x18U, RING_SLOT_BYTES);
    bar0_w64(ctx, ctx->send_ring + 0x08U, ctx->send_slot.dma_addr);
    for (uint32_t i = 0; i < RAW_N_RECV; i++) {
        bar0_w64(ctx, ctx->recv_ring + i * 0x40U + 0x08U, ctx->recv_slots[i].dma_addr);
    }

    rc = send_ctrl_msg(ctx, 1U, NULL, 0U, 1, ctx->ring_base + 0x01U, 1U);
    if (rc < 0) goto fail;
    ctx->task_created = 1;

    ctx->send0_ep_phy = bar0_r64(ctx, ctx->send_ring + 0x20U);
    if (ctx->send0_ep_phy == 0) {
        rc = -EPROTO;
        set_err(ctx, "card task_create returned send_slot[0].ep_phy == 0");
        goto fail;
    }

    uint8_t bind_pay[12];
    le_w32(bind_pay + 0, 2U);
    le_w32(bind_pay + 4, 1U);
    le_w32(bind_pay + 8, (uint32_t)ctx->vid);
    rc = send_ctrl_msg(ctx, 3U, bind_pay, 12U, 0, 0, 0);
    if (rc < 0) goto fail;
    sleep_us(10000);

    *out_ctx = ctx;
    return 0;

fail:
    if (err_buf && err_buf_sz > 0) {
        snprintf(err_buf, err_buf_sz, "%s", ctx->last_err);
    }
    rk1828_raw_close(ctx);
    return rc;
}

void rk1828_raw_close(rk1828_raw_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->fd >= 0) {
        if (ctx->task_created && !ctx->destroy_confirmed && ctx->bar0 && ctx->vid > 0) {
            uint32_t other_vid = (ctx->vid != 1 && is_ring_initialized(ctx, 0x5A000U) && bar0_r8(ctx, 0x5A000U) == 1U) ? 1U : 0U;
            uint8_t park_pay[12];
            le_w32(park_pay + 0, 2U);
            le_w32(park_pay + 4, 1U);
            le_w32(park_pay + 8, other_vid);
            if (send_ctrl_msg(ctx, 3U, park_pay, 12U, 0, 0, 0) == 0) {
                sleep_us(20000);
                bar0_w8(ctx, ctx->ring_base + 0x01U, 1U);
                if (send_ctrl_msg(ctx, 2U, NULL, 0U, 1, ctx->ring_base + 0x01U, 0U) == 0) {
                    bar0_w8(ctx, ctx->ring_base + 0x00U, 0U);
                    ctx->destroy_confirmed = 1;
                }
            }
        }

        if (ctx->armed && ctx->task_created && !ctx->destroy_confirmed) {
            fprintf(stderr, "CRITICAL: RK1828 ring task_destroy barrier unconfirmed: %s\n", ctx->last_err);
            if (ctx->hold_on_unconfirmed_destroy) {
                fprintf(stderr, "HOLD: keeping coherent DMA buffers pinned (Hard Rule 2).\n");
                fflush(stderr);
                for (;;) pause();
            }
            return;
        }

        free_coherent(ctx, &ctx->bulk_dma);
        free_coherent(ctx, &ctx->send_slot);
        for (uint32_t i = 0; i < RAW_N_RECV; i++) {
            free_coherent(ctx, &ctx->recv_slots[i]);
        }
        if (ctx->vid > 0) {
            int v = ctx->vid;
            (void)ioctl(ctx->fd, RKEP_RELEASE_VIRTUAL_ID, &v);
            ctx->vid = -1;
        }
        if (ctx->bar0) {
            munmap((void *)ctx->bar0, BAR0_MAP_BYTES);
            ctx->bar0 = NULL;
        }
        close(ctx->fd);
        ctx->fd = -1;
    }
    if (ctx->mutex_fd >= 0) {
        (void)flock(ctx->mutex_fd, LOCK_UN);
        close(ctx->mutex_fd);
        ctx->mutex_fd = -1;
    }
    free(ctx);
}

int rk1828_raw_ping(rk1828_raw_ctx_t *ctx, rk1828_raw_info_t *out_info) {
    if (!ctx || !out_info) return -EINVAL;
    uint8_t pay[256];
    memset(pay, 0, sizeof(pay));
    uint32_t got = 0;
    int rc = raw_rpc_call(ctx, RK1828_RAW_OP_PING_INFO, NULL, 0U, pay, sizeof(pay), &got, 4500U);
    if (rc < 0) return rc;
    if (got < 192U) {
        set_err(ctx, "short RAW_PING_INFO payload: %u", got);
        return -EPROTO;
    }
    memset(out_info, 0, sizeof(*out_info));
    out_info->status            = le_ri32(pay + 0x00U);
    out_info->abi_version       = le_r32(pay + 0x04U);
    out_info->service_magic     = le_r32(pay + 0x08U);
    out_info->active_core_count = le_r32(pay + 0x0CU);
    out_info->card_rdtime_24m   = le_r64(pay + 0x10U);
    out_info->cbuf_paddr_base   = le_r64(pay + 0x18U);
    out_info->cbuf_total_bytes  = le_r64(pay + 0x20U);
    out_info->cbuf_used_bytes   = le_r64(pay + 0x28U);
    for (uint32_t b = 0; b < 8U; b++) {
        out_info->dram_total_bytes[b] = le_r64(pay + 0x30U + b * 16U);
        out_info->dram_used_bytes[b]  = le_r64(pay + 0x38U + b * 16U);
    }
    out_info->active_jobs       = le_r32(pay + 0xB0U);
    out_info->total_submits     = le_r32(pay + 0xB4U);
    out_info->total_core_resets = le_r32(pay + 0xB8U);
    out_info->reserved          = le_r32(pay + 0xBCU);
    return out_info->status;
}

int rk1828_raw_alloc(
    rk1828_raw_ctx_t *ctx,
    uint32_t pool_kind,
    uint32_t bank_id,
    uint64_t size,
    uint32_t align,
    uint32_t flags,
    rk1828_raw_alloc_t *out_alloc
) {
    if (!ctx || !out_alloc) return -EINVAL;
    uint8_t req[24];
    le_w32(req + 0x00U, pool_kind);
    le_w32(req + 0x04U, bank_id);
    le_w64(req + 0x08U, size);
    le_w32(req + 0x10U, align ? align : 64U);
    le_w32(req + 0x14U, flags);

    uint8_t rep[64];
    memset(rep, 0, sizeof(rep));
    uint32_t got = 0;
    int rc = raw_rpc_call(ctx, RK1828_RAW_OP_MEM_ALLOC, req, sizeof(req), rep, sizeof(rep), &got, 4500U);
    if (rc < 0) return rc;
    if (got < 32U) {
        set_err(ctx, "short RAW_MEM_ALLOC reply: %u", got);
        return -EPROTO;
    }
    memset(out_alloc, 0, sizeof(*out_alloc));
    out_alloc->status          = le_ri32(rep + 0x00U);
    out_alloc->local_addr      = le_r32(rep + 0x04U);
    out_alloc->ep_paddr        = le_r64(rep + 0x08U);
    out_alloc->aligned_size    = le_r64(rep + 0x10U);
    out_alloc->pool_free_after = le_r64(rep + 0x18U);
    out_alloc->pool_kind       = pool_kind;
    out_alloc->bank_id         = bank_id;
    if (out_alloc->status != 0) {
        set_err(ctx, "RAW_MEM_ALLOC failed with status=%d", out_alloc->status);
    }
    return out_alloc->status;
}

int rk1828_raw_free(rk1828_raw_ctx_t *ctx, uint64_t ep_paddr) {
    if (!ctx) return -EINVAL;
    uint8_t req[16];
    le_w64(req + 0x00U, ep_paddr);
    le_w64(req + 0x08U, 0ULL);
    uint8_t rep[16];
    memset(rep, 0, sizeof(rep));
    uint32_t got = 0;
    int rc = raw_rpc_call(ctx, RK1828_RAW_OP_MEM_FREE, req, sizeof(req), rep, sizeof(rep), &got, 4500U);
    if (rc < 0) return rc;
    int32_t st = le_ri32(rep);
    if (st != 0) set_err(ctx, "RAW_MEM_FREE(0x%llx) failed: status=%d", (unsigned long long)ep_paddr, st);
    return st;
}

int rk1828_raw_dma_write(rk1828_raw_ctx_t *ctx, uint64_t ep_paddr, const void *src, size_t size) {
    if (!ctx || (!src && size > 0)) return -EINVAL;
    const uint8_t *p = (const uint8_t *)src;
    size_t off = 0;
    while (off < size) {
        uint32_t take = (size - off) < BULK_DMA_BUF_BYTES ? (uint32_t)(size - off) : BULK_DMA_BUF_BYTES;
        memcpy(ctx->bulk_dma.map, p + off, take);

        struct rkep_dma_cache_cfg fl;
        memset(&fl, 0, sizeof(fl));
        fl.addr = ctx->bulk_dma.dma_addr;
        fl.size = take;
        if (ioctl(ctx->fd, RKEP_DMA_CACHE_FLUSH, &fl) < 0) {
            set_err(ctx, "RKEP_DMA_CACHE_FLUSH failed: errno=%d", errno);
            return -EIO;
        }

        struct rkep_dma_block_req req;
        memset(&req, 0, sizeof(req));
        req.vir_id = 0;
        req.chn = 1;
        req.wr = 1;
        req.flag = 0;
        req.block.bus_paddr = ep_paddr + off;
        req.block.local_paddr = ctx->bulk_dma.dma_addr;
        req.block.size = take;
        if (ioctl(ctx->fd, RKEP_DMA_XFER_BLOCK, &req) < 0) {
            set_err(ctx, "RKEP_DMA_XFER_BLOCK(wr=1) failed at 0x%llx: errno=%d",
                    (unsigned long long)(ep_paddr + off), errno);
            return -EIO;
        }
        off += take;
    }
    return 0;
}

int rk1828_raw_dma_read(rk1828_raw_ctx_t *ctx, uint64_t ep_paddr, void *dst, size_t size) {
    if (!ctx || (!dst && size > 0)) return -EINVAL;
    uint8_t *p = (uint8_t *)dst;
    size_t off = 0;
    while (off < size) {
        uint32_t take = (size - off) < BULK_DMA_BUF_BYTES ? (uint32_t)(size - off) : BULK_DMA_BUF_BYTES;

        /* Pre-poison the coherent bounce buffer and flush it so a stalled/failed NPU
         * DMA read can never silently return stale host-side map contents. */
        memset(ctx->bulk_dma.map, 0x5A, take);
        struct rkep_dma_cache_cfg fl;
        memset(&fl, 0, sizeof(fl));
        fl.addr = ctx->bulk_dma.dma_addr;
        fl.size = take;
        if (ioctl(ctx->fd, RKEP_DMA_CACHE_FLUSH, &fl) < 0) {
            set_err(ctx, "RKEP_DMA_CACHE_FLUSH(pre-read) failed: errno=%d", errno);
            return -EIO;
        }

        struct rkep_dma_cache_cfg inv;
        memset(&inv, 0, sizeof(inv));
        inv.addr = ctx->bulk_dma.dma_addr;
        inv.size = take;
        if (ioctl(ctx->fd, RKEP_DMA_CACHE_INVALIDE, &inv) < 0) {
            set_err(ctx, "RKEP_DMA_CACHE_INVALIDE(pre) failed: errno=%d", errno);
            return -EIO;
        }

        struct rkep_dma_block_req req;
        memset(&req, 0, sizeof(req));
        req.vir_id = 0;
        req.chn = 1;
        req.wr = 0;
        req.flag = 0;
        req.block.bus_paddr = ep_paddr + off;
        req.block.local_paddr = ctx->bulk_dma.dma_addr;
        req.block.size = take;
        if (ioctl(ctx->fd, RKEP_DMA_XFER_BLOCK, &req) < 0) {
            set_err(ctx, "RKEP_DMA_XFER_BLOCK(wr=0) failed at 0x%llx: errno=%d",
                    (unsigned long long)(ep_paddr + off), errno);
            return -EIO;
        }

        if (ioctl(ctx->fd, RKEP_DMA_CACHE_INVALIDE, &inv) < 0) {
            set_err(ctx, "RKEP_DMA_CACHE_INVALIDE(post) failed: errno=%d", errno);
            return -EIO;
        }
        memcpy(p + off, ctx->bulk_dma.map, take);
        off += take;
    }
    return 0;
}

int rk1828_raw_inline_write(rk1828_raw_ctx_t *ctx, uint64_t ep_paddr, const void *src, uint32_t len) {
    if (!ctx || (!src && len > 0) || len > 4096U) return -EINVAL;
    uint8_t req[24 + 4096];
    le_w32(req + 0x00U, 0U);
    le_w32(req + 0x04U, len);
    le_w64(req + 0x08U, ep_paddr);
    le_w64(req + 0x10U, 0ULL);
    if (len > 0) memcpy(req + 24U, src, len);
    uint8_t rep[32];
    memset(rep, 0, sizeof(rep));
    uint32_t got = 0;
    int rc = raw_rpc_call(ctx, RK1828_RAW_OP_INLINE_MEM_MMIO, req, 24U + len, rep, sizeof(rep), &got, 4500U);
    if (rc < 0) return rc;
    return le_ri32(rep);
}

int rk1828_raw_inline_read(rk1828_raw_ctx_t *ctx, uint64_t ep_paddr, void *dst, uint32_t len) {
    if (!ctx || (!dst && len > 0) || len > 4096U) return -EINVAL;
    uint8_t req[24];
    le_w32(req + 0x00U, 1U);
    le_w32(req + 0x04U, len);
    le_w64(req + 0x08U, ep_paddr);
    le_w64(req + 0x10U, 0ULL);
    uint8_t rep[24 + 4096];
    memset(rep, 0, 24U);
    uint32_t got = 0;
    int rc = raw_rpc_call(ctx, RK1828_RAW_OP_INLINE_MEM_MMIO, req, sizeof(req), rep, sizeof(rep), &got, 4500U);
    if (rc < 0) return rc;
    int32_t st = le_ri32(rep);
    if (st != 0) return st;
    if (got < 24U + len) {
        set_err(ctx, "short inline_read reply: %u < %u", got, 24U + len);
        return -EPROTO;
    }
    if (len > 0) memcpy(dst, rep + 24U, len);
    return 0;
}

int rk1828_raw_dcache_maint(rk1828_raw_ctx_t *ctx, uint64_t ep_paddr, uint32_t len, uint32_t dcache_mode) {
    if (!ctx) return -EINVAL;
    uint8_t req[24];
    le_w32(req + 0x00U, 2U);
    le_w32(req + 0x04U, len);
    le_w64(req + 0x08U, ep_paddr);
    le_w64(req + 0x10U, dcache_mode);
    uint8_t rep[32];
    memset(rep, 0, sizeof(rep));
    uint32_t got = 0;
    int rc = raw_rpc_call(ctx, RK1828_RAW_OP_INLINE_MEM_MMIO, req, sizeof(req), rep, sizeof(rep), &got, 4500U);
    if (rc < 0) return rc;
    return le_ri32(rep);
}

int rk1828_raw_mmio32_batch(
    rk1828_raw_ctx_t *ctx,
    uint32_t domain_mode,
    rk1828_raw_mmio32_op_t *ops,
    uint32_t count,
    uint64_t *out_card_rdtime
) {
    if (!ctx || (!ops && count > 0) || count > 64U) return -EINVAL;
    if (domain_mode != RK1828_RAW_MMIO_DOMAIN_SUBSOC && domain_mode != RK1828_RAW_MMIO_DOMAIN_NODE2) {
        return -EINVAL;
    }
    uint8_t req[24 + 64 * 16];
    le_w32(req + 0x00U, domain_mode);
    le_w32(req + 0x04U, count);
    le_w64(req + 0x08U, 0ULL);
    le_w64(req + 0x10U, 0ULL);
    for (uint32_t i = 0; i < count; i++) {
        uint8_t *e = req + 24U + i * 16U;
        le_w32(e + 0U, ops[i].op);
        le_w32(e + 4U, ops[i].value);
        le_w64(e + 8U, ops[i].addr);
    }
    uint8_t rep[24 + 64 * 16];
    memset(rep, 0, 24U);
    uint32_t got = 0;
    int rc = raw_rpc_call(
        ctx,
        RK1828_RAW_OP_INLINE_MEM_MMIO,
        req,
        24U + count * 16U,
        rep,
        sizeof(rep),
        &got,
        4500U
    );
    if (rc < 0) return rc;
    int32_t st = le_ri32(rep);
    if (st != 0) return st;
    if (got < 24U + count * 16U) {
        set_err(ctx, "short mmio32_batch reply: %u", got);
        return -EPROTO;
    }
    if (out_card_rdtime) *out_card_rdtime = le_r64(rep + 0x08U);
    for (uint32_t i = 0; i < count; i++) {
        const uint8_t *e = rep + 24U + i * 16U;
        ops[i].value = le_r32(e + 4U);
    }
    return 0;
}

static void parse_job_result(const uint8_t *rep, rk1828_raw_job_result_t *out) {
    memset(out, 0, sizeof(*out));
    out->status        = le_ri32(rep + 0x00U);
    out->job_id        = le_r32(rep + 0x04U);
    out->task_count    = le_r32(rep + 0x08U);
    out->done_mask     = le_r32(rep + 0x0CU);
    out->submit_rdtime = le_r64(rep + 0x10U);
    out->done_rdtime   = le_r64(rep + 0x18U);
    for (uint32_t i = 0; i < 4U; i++) {
        const uint8_t *tp = rep + 0x20U + i * 32U;
        out->tasks[i].core_id     = le_ri32(tp + 0x00U);
        out->tasks[i].task_state  = le_r32(tp + 0x04U);
        out->tasks[i].entry_point = le_r32(tp + 0x08U);
        out->tasks[i].pc          = le_r32(tp + 0x0CU);
        out->tasks[i].reg44       = le_r32(tp + 0x10U);
        out->tasks[i].raw_status  = le_r32(tp + 0x14U);
        out->tasks[i].reg60       = le_r32(tp + 0x18U);
        out->tasks[i].was_reset   = le_r32(tp + 0x1CU);
    }
}

int rk1828_raw_submit(
    rk1828_raw_ctx_t *ctx,
    const rk1828_raw_task_spec_t *tasks,
    uint32_t task_count,
    uint32_t flags,
    uint32_t timeout_ms,
    rk1828_raw_job_result_t *out_res
) {
    if (out_res) {
        memset(out_res, 0, sizeof(*out_res));
        out_res->status = -EINVAL;
    }
    if (!ctx || !tasks || !out_res || task_count == 0U || task_count > 4U) return -EINVAL;
    out_res->status = -EIO;
    uint8_t req[16 + 4 * 24];
    memset(req, 0, sizeof(req));
    uint32_t eff_tmo = timeout_ms ? timeout_ms : 2000U;
    le_w32(req + 0x00U, task_count);
    le_w32(req + 0x04U, flags);
    le_w32(req + 0x08U, eff_tmo);
    for (uint32_t i = 0; i < task_count; i++) {
        uint8_t *td = req + 16U + i * 24U;
        le_w32(td + 0x00U, (uint32_t)tasks[i].core_id);
        le_w32(td + 0x04U, tasks[i].entry_off);
        le_w64(td + 0x08U, tasks[i].bin_paddr);
        le_w64(td + 0x10U, tasks[i].arg_paddr);
    }
    uint8_t rep[192];
    memset(rep, 0, sizeof(rep));
    uint32_t got = 0;
    /* Layered deadline: node2=eff_tmo < subsoc_bridge=eff_tmo+1500 < host_rpc=eff_tmo+3500 */
    uint32_t rpc_tmo = (flags & RK1828_RAW_SUBMIT_SYNC) ? (eff_tmo + 3500U) : 4500U;
    int rc = raw_rpc_call(ctx, RK1828_RAW_OP_SUBMIT, req, 16U + task_count * 24U, rep, sizeof(rep), &got, rpc_tmo);
    if (rc < 0) {
        out_res->status = rc;
        return rc;
    }
    if (got < 160U) {
        out_res->status = -EPROTO;
        set_err(ctx, "short RAW_SUBMIT reply: %u < 160", got);
        return -EPROTO;
    }
    parse_job_result(rep, out_res);
    return 0;
}

int rk1828_raw_poll(rk1828_raw_ctx_t *ctx, uint32_t job_id, rk1828_raw_job_result_t *out_res) {
    if (out_res) {
        memset(out_res, 0, sizeof(*out_res));
        out_res->status = -EINVAL;
    }
    if (!ctx || !out_res) return -EINVAL;
    out_res->status = -EIO;
    uint8_t req[8];
    le_w32(req + 0U, job_id);
    le_w32(req + 4U, 0U);
    uint8_t rep[192];
    memset(rep, 0, sizeof(rep));
    uint32_t got = 0;
    int rc = raw_rpc_call(ctx, RK1828_RAW_OP_POLL, req, sizeof(req), rep, sizeof(rep), &got, 4500U);
    if (rc < 0) {
        out_res->status = rc;
        return rc;
    }
    if (got < 160U) {
        out_res->status = -EPROTO;
        set_err(ctx, "short RAW_POLL reply: %u < 160", got);
        return -EPROTO;
    }
    parse_job_result(rep, out_res);
    return 0;
}

int rk1828_raw_wait(
    rk1828_raw_ctx_t *ctx,
    uint32_t job_id,
    uint32_t timeout_ms,
    rk1828_raw_job_result_t *out_res
) {
    if (out_res) {
        memset(out_res, 0, sizeof(*out_res));
        out_res->status = -EINVAL;
    }
    if (!ctx || !out_res) return -EINVAL;
    out_res->status = -EIO;
    uint32_t eff_tmo = timeout_ms ? timeout_ms : 2000U;
    uint8_t req[8];
    le_w32(req + 0U, job_id);
    le_w32(req + 4U, eff_tmo);
    uint8_t rep[192];
    memset(rep, 0, sizeof(rep));
    uint32_t got = 0;
    int rc = raw_rpc_call(ctx, RK1828_RAW_OP_WAIT, req, sizeof(req), rep, sizeof(rep), &got, eff_tmo + 3500U);
    if (rc < 0) {
        out_res->status = rc;
        return rc;
    }
    if (got < 160U) {
        out_res->status = -EPROTO;
        set_err(ctx, "short RAW_WAIT reply: %u < 160", got);
        return -EPROTO;
    }
    parse_job_result(rep, out_res);
    return 0;
}

int rk1828_raw_core_reset(rk1828_raw_ctx_t *ctx, uint32_t core_mask, rk1828_raw_job_result_t *out_res) {
    if (out_res) {
        memset(out_res, 0, sizeof(*out_res));
        out_res->status = -EINVAL;
    }
    if (!ctx || !out_res) return -EINVAL;
    out_res->status = -EIO;
    uint8_t req[8];
    le_w32(req + 0U, core_mask & 0xFU);
    le_w32(req + 4U, 0U);
    uint8_t rep[192];
    memset(rep, 0, sizeof(rep));
    uint32_t got = 0;
    int rc = raw_rpc_call(ctx, RK1828_RAW_OP_CORE_RESET, req, sizeof(req), rep, sizeof(rep), &got, 4500U);
    if (rc < 0) {
        out_res->status = rc;
        return rc;
    }
    if (got < 160U) {
        out_res->status = -EPROTO;
        set_err(ctx, "short RAW_CORE_RESET reply: %u < 160", got);
        return -EPROTO;
    }
    parse_job_result(rep, out_res);
    return 0;
}
