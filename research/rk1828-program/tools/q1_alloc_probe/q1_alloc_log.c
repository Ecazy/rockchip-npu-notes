#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "rknn3_api.h"

typedef int (*rknn3_query_fn)(rknn3_context, rknn3_query_cmd, void*, uint64_t);

static rknn3_query_fn real_query;

static void log_alloc_info(const void* info, uint64_t size)
{
    if (!info || size < sizeof(rknn3_allocation_info))
        return;
    const char* path = getenv("Q1_ALLOC_LOG");
    if (!path || !*path)
        path = "/tmp/q1_alloc.json";
    FILE* f = fopen(path, "w");
    if (!f)
        return;
    size_t n = (size_t)(size / sizeof(rknn3_allocation_info));
    fprintf(f, "{\n  \"records\": %zu,\n  \"items\": [\n", n);
    for (size_t i = 0; i < n; i++) {
        const rknn3_allocation_info* a = &((const rknn3_allocation_info*)info)[i];
        const rknn3_tensor_mem* m = &a->internal_mem;
        fprintf(f,
            "    {\"index\": %zu, \"alloc_core_id\": %d, "
            "\"internal_virt\": \"%p\", \"internal_phys\": \"0x%llx\", "
            "\"internal_fd\": %d, \"internal_buffer_id\": \"0x%llx\", "
            "\"internal_offset\": \"0x%llx\", \"internal_size\": \"0x%llx\", "
            "\"internal_flags\": \"0x%llx\", \"internal_core_id\": %d, "
            "\"internal_priv_data\": \"%p\"}%s\n",
            i, a->core_id,
            m->virt_addr, (unsigned long long)m->phys_addr,
            m->fd, (unsigned long long)m->buffer_id,
            (unsigned long long)m->offset, (unsigned long long)m->size,
            (unsigned long long)m->flags, m->core_id,
            m->priv_data,
            (i + 1 == n) ? "" : ",");
    }
    fprintf(f, "  ]\n}\n");
    fclose(f);
}

int rknn3_query(rknn3_context ctx, rknn3_query_cmd cmd, void* info, uint64_t size)
{
    if (!real_query)
        real_query = (rknn3_query_fn)dlsym(RTLD_NEXT, "rknn3_query");
    if (!real_query)
        return -1;
    int ret = real_query(ctx, cmd, info, size);
    if (cmd == RKNN3_QUERY_ALLOCATION_INFO && ret == 0)
        log_alloc_info(info, size);
    return ret;
}
