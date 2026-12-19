#include <stdint.h>
#include <string.h>
#include "rknn3_api.h"
int rknn3_query(rknn3_context ctx, rknn3_query_cmd cmd, void* info, uint64_t size) {
    (void)ctx;
    if (cmd != RKNN3_QUERY_ALLOCATION_INFO) return -1;
    if (size < 2*sizeof(rknn3_allocation_info)) return -1;
    rknn3_allocation_info* a=(rknn3_allocation_info*)info;
    memset(a,0,size);
    a[0].core_id=0; a[0].internal_mem.virt_addr=(void*)0x1000; a[0].internal_mem.phys_addr=0x400c6000ULL; a[0].internal_mem.size=0x2000; a[0].internal_mem.core_id=0; a[0].internal_mem.buffer_id=0xaa;
    a[1].core_id=1; a[1].internal_mem.virt_addr=(void*)0x2000; a[1].internal_mem.phys_addr=0x400c8000ULL; a[1].internal_mem.size=0x3000; a[1].internal_mem.core_id=1; a[1].internal_mem.buffer_id=0xbb;
    return 0;
}
