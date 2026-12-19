/* SPDX-License-Identifier: MIT */
/*
 * Zero-dependency C host runtime interface for RK1828 `.rknn`-free Raw Direct Control.
 * Speaks directly to `/dev/pcie-rkep-*` + RAM-patched `RawNpuService` (`0x7100..0x7107`).
 */
#ifndef RK1828_RAW_H
#define RK1828_RAW_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RK1828_RAW_ABI_VERSION          0x00010000U
#define RK1828_RAW_SERVICE_MAGIC        0x52415732U  /* "RAW2" */
#define RK1828_RAW_PATCH_VERSION        0x00020001U  /* RTOS event/mq wait build */

#define RK1828_RAW_OP_PING_INFO         0x7100U
#define RK1828_RAW_OP_MEM_ALLOC         0x7101U
#define RK1828_RAW_OP_MEM_FREE          0x7102U
#define RK1828_RAW_OP_SUBMIT            0x7103U
#define RK1828_RAW_OP_POLL              0x7104U
#define RK1828_RAW_OP_WAIT              0x7105U
#define RK1828_RAW_OP_CORE_RESET        0x7106U
#define RK1828_RAW_OP_INLINE_MEM_MMIO   0x7107U

#define RK1828_RAW_POOL_DRAM            0U
#define RK1828_RAW_POOL_CBUF            1U

#define RK1828_RAW_ALLOC_ZERO           0x1U

#define RK1828_RAW_SUBMIT_ASYNC         0x0U
#define RK1828_RAW_SUBMIT_SYNC          0x1U

#define RK1828_RAW_MMIO_DOMAIN_SUBSOC   3U
#define RK1828_RAW_MMIO_DOMAIN_NODE2    4U

/* Device task status in rk1828_raw_job_result_t.status (NOT a C transport return code) */
#define RK1828_RAW_ERR_TIMEOUT_RESET    (-110)

/* Explicit C transport / session / bridge error codes returned by rk1828_raw_*() */
#define RK1828_RAW_ERR_BRIDGE_TIMEOUT   (-62)   /* -ETIME: subsoc->node2 bridge wait expired */
#define RK1828_RAW_ERR_SESSION_TAINTED  (-77)   /* -EBADFD: session tainted by prior timeout/mismatch */

#define RK1828_RAW_BRIDGE_ERR_MAGIC0    0x52415745U  /* "RAWE" */
#define RK1828_RAW_BRIDGE_ERR_MAGIC1    0x42524447U  /* "BRDG" */

typedef struct rk1828_raw_ctx rk1828_raw_ctx_t;

typedef struct {
    int32_t  status;
    uint32_t abi_version;
    uint32_t service_magic;
    uint32_t active_core_count;
    uint64_t card_rdtime_24m;
    uint64_t cbuf_paddr_base;
    uint64_t cbuf_total_bytes;
    uint64_t cbuf_used_bytes;
    uint64_t dram_total_bytes[8];
    uint64_t dram_used_bytes[8];
    uint32_t active_jobs;
    uint32_t total_submits;
    uint32_t total_core_resets;
    uint32_t reserved; /* legacy name; firmware now reports RK1828_RAW_PATCH_VERSION */
} rk1828_raw_info_t;

typedef struct {
    int32_t  status;
    uint32_t local_addr;
    uint64_t ep_paddr;
    uint64_t aligned_size;
    uint64_t pool_free_after;
    uint32_t pool_kind;
    uint32_t bank_id;
} rk1828_raw_alloc_t;

typedef struct {
    int32_t  core_id;
    uint32_t entry_off;
    uint64_t bin_paddr;
    uint64_t arg_paddr;
} rk1828_raw_task_spec_t;

typedef struct {
    int32_t  core_id;
    uint32_t task_state;
    uint32_t entry_point;
    uint32_t pc;
    uint32_t reg44;
    uint32_t raw_status;
    uint32_t reg60;
    uint32_t was_reset;
} rk1828_raw_task_fault_t;

typedef struct {
    int32_t  status;        /* 0 = done, 1 = running, -110 = timeout + auto per-core soft reset */
    uint32_t job_id;
    uint32_t task_count;
    uint32_t done_mask;
    uint64_t submit_rdtime;
    uint64_t done_rdtime;
    rk1828_raw_task_fault_t tasks[4];
} rk1828_raw_job_result_t;

typedef struct {
    uint32_t op;            /* 0 = read32, 1 = write32 */
    uint32_t value;
    uint64_t addr;
} rk1828_raw_mmio32_op_t;

uint32_t rk1828_raw_abi_version(void);

int rk1828_raw_open(
    const char *dev_path,
    const char *mutex_path,
    int hold_on_unconfirmed_destroy,
    rk1828_raw_ctx_t **out_ctx,
    char *err_buf,
    size_t err_buf_sz
);

typedef int (*rk1828_raw_mock_rpc_fn_t)(
    void *user_data,
    const uint8_t *req_frame,
    uint32_t req_len,
    uint8_t *rep_frame,
    uint32_t max_rep_len,
    uint32_t *out_rep_len,
    uint32_t timeout_ms
);

int rk1828_raw_open_mock(
    rk1828_raw_mock_rpc_fn_t mock_fn,
    void *user_data,
    rk1828_raw_ctx_t **out_ctx
);

void rk1828_raw_close(rk1828_raw_ctx_t *ctx);
const char *rk1828_raw_last_error(const rk1828_raw_ctx_t *ctx);
int rk1828_raw_virtual_id(const rk1828_raw_ctx_t *ctx);
int rk1828_raw_is_tainted(const rk1828_raw_ctx_t *ctx);
uint32_t rk1828_raw_rpc_seq(const rk1828_raw_ctx_t *ctx);
int rk1828_raw_read_err_event(rk1828_raw_ctx_t *ctx, uint8_t out_err32[32]);

int rk1828_raw_ping(rk1828_raw_ctx_t *ctx, rk1828_raw_info_t *out_info);

int rk1828_raw_alloc(
    rk1828_raw_ctx_t *ctx,
    uint32_t pool_kind,
    uint32_t bank_id,
    uint64_t size,
    uint32_t align,
    uint32_t flags,
    rk1828_raw_alloc_t *out_alloc
);

int rk1828_raw_free(rk1828_raw_ctx_t *ctx, uint64_t ep_paddr);

int rk1828_raw_dma_write(
    rk1828_raw_ctx_t *ctx,
    uint64_t ep_paddr,
    const void *src,
    size_t size
);

int rk1828_raw_dma_read(
    rk1828_raw_ctx_t *ctx,
    uint64_t ep_paddr,
    void *dst,
    size_t size
);

int rk1828_raw_inline_write(
    rk1828_raw_ctx_t *ctx,
    uint64_t ep_paddr,
    const void *src,
    uint32_t len
);

int rk1828_raw_inline_read(
    rk1828_raw_ctx_t *ctx,
    uint64_t ep_paddr,
    void *dst,
    uint32_t len
);

int rk1828_raw_dcache_maint(
    rk1828_raw_ctx_t *ctx,
    uint64_t ep_paddr,
    uint32_t len,
    uint32_t dcache_mode
);

int rk1828_raw_mmio32_batch(
    rk1828_raw_ctx_t *ctx,
    uint32_t domain_mode,
    rk1828_raw_mmio32_op_t *ops,
    uint32_t count,
    uint64_t *out_card_rdtime
);

/*
 * Job execution & control RPCs:
 * Return 0 iff RPC transport and 160-byte protocol parse succeeded.
 * Negative return values (< 0) strictly denote host/RPC/bridge/protocol errors.
 * Device task outcome (0=done, 1=running, -110=task timeout + auto per-core reset,
 * or <0 device-side submission error) is reported exclusively in out_res->status.
 */
int rk1828_raw_submit(
    rk1828_raw_ctx_t *ctx,
    const rk1828_raw_task_spec_t *tasks,
    uint32_t task_count,
    uint32_t flags,
    uint32_t timeout_ms,
    rk1828_raw_job_result_t *out_res
);

int rk1828_raw_poll(
    rk1828_raw_ctx_t *ctx,
    uint32_t job_id,
    rk1828_raw_job_result_t *out_res
);

int rk1828_raw_wait(
    rk1828_raw_ctx_t *ctx,
    uint32_t job_id,
    uint32_t timeout_ms,
    rk1828_raw_job_result_t *out_res
);

int rk1828_raw_core_reset(
    rk1828_raw_ctx_t *ctx,
    uint32_t core_mask,
    rk1828_raw_job_result_t *out_res
);

#ifdef __cplusplus
}
#endif

#endif /* RK1828_RAW_H */
