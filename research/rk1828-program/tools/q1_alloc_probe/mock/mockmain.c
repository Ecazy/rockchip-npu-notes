#include <stdint.h>
#include <stdio.h>
#include "rknn3_api.h"
int main(void){ rknn3_allocation_info a[2]; int r=rknn3_query(1,RKNN3_QUERY_ALLOCATION_INFO,a,sizeof(a)); printf("ret=%d\\n",r); return r; }
