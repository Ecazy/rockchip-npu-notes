    auipc a0, 0
    addi a0, a0, -256
    lw a1, 16(a0)
    addi a2, zero, 0
    addi a3, zero, 0
    addi a4, zero, 0
    addi a5, zero, 0
    addi a6, zero, 0
    addi t3, zero, 0
    addi t5, zero, 0
    addi t6, zero, 0
    lw a7, 8(a1)
    lw t0, 0(a1)
    li t1, 1096172110
    bne t0, t1, abnormal
    lw t0, 4(a1)
    li t1, 3
    bne t0, t1, abnormal
    lw a4, 12(a1)
    lw a5, 16(a1)
    lw a6, 32(a1)
    lw t0, 36(a1)
    li t1, 256
    bne t0, t1, abnormal
    li t1, 256
    bltu a4, t1, abnormal
    li t1, 4
    bltu a5, t1, abnormal
    li t1, 65536
    bltu t1, a5, abnormal
    andi t0, a5, 3
    bne t0, zero, abnormal
    add t0, a4, a5
    li t1, 256
    add t0, t0, t1
    li t1, 294912
    bltu t1, t0, abnormal
    beq a6, zero, abnormal
    li a2, 1
    li a2, 10
    li t0, 4293927936
    li t1, 244388
    sw t1, 4(t0)
    li t1, 805502976
    sw t1, 8(t0)
    li t1, 134332416
    sw t1, 76(t0)
    lw t1, 4(zero)
    srli t1, t1, 16
    sw t1, 112(zero)
    li t1, 174756
    sw t1, 4(t0)
    sw zero, 8(t0)
    li t0, 4293922832
    li t1, 28679
    sw t1, 0(t0)
    li t0, 4293939216
    li t1, 1792
    sw t1, 0(t0)
    li t0, 4293918744
    li t1, 0
    sw t1, 0(t0)
    li t0, 4293922820
    li t1, 62
    sw t1, 0(t0)
    li t0, 4293931012
    li t1, 62
    sw t1, 0(t0)
    li t0, 4293935108
    li t1, 62
    sw t1, 0(t0)
    li t0, 4293939204
    li t1, 62
    sw t1, 0(t0)
    lw a0, 28(a1)
    li a2, 20
    li t0, 4293927940
    li t1, 244388
    sw t1, 0(t0)
    li t0, 4293927944
    li t1, 1879506944
    sw t1, 0(t0)
    li t0, 4293928108
    li t1, 134479872
    sw t1, 0(t0)
    addi t0, a4, -256
    li t1, 2779077210
    li t4, 64
n3_before_init:
    sw t1, 0(t0)
    addi t0, t0, 4
    addi t4, t4, -1
    bne t4, zero, n3_before_init
    add t0, a4, a5
    li t1, 2779077210
    li t4, 64
n3_after_init:
    sw t1, 0(t0)
    addi t0, t0, 4
    addi t4, t4, -1
    bne t4, zero, n3_after_init
    addi t0, a4, 0
    srli t4, a5, 2
    li t1, 2654435769
    li t2, 0
n3_write_loop:
    sw a0, 0(t0)
    add t2, t2, a0
    slli ra, t2, 5
    xor t2, t2, ra
    srli ra, t2, 3
    xor t2, t2, ra
    add a0, a0, t1
    addi t0, t0, 4
    addi t4, t4, -1
    bne t4, zero, n3_write_loop
    addi a0, t2, 0
    li t0, 4293927940
    li t1, 174756
    sw t1, 0(t0)
    li t0, 4293927944
    sw zero, 0(t0)
    li t0, 4293928108
    sw zero, 0(t0)
    li a2, 30
    li t0, 4293935120
    li t1, 1082139153
    sw t1, 0(t0)
    li t1, 4160749568
    sw t1, 4(t0)
    li t1, 0
    sw t1, 8(t0)
    li t1, 0
    sw t1, 12(t0)
    li t1, 0
    sw t1, 16(t0)
    li t1, 0
    sw t1, 20(t0)
    li t1, 0
    sw t1, 24(t0)
    li t1, 0
    sw t1, 28(t0)
    li t1, 0
    sw t1, 32(t0)
    li t1, 0
    sw t1, 36(t0)
    li t1, 1
    sw t1, 40(t0)
    li t1, 0
    sw t1, 44(t0)
    li t1, 1
    sw t1, 48(t0)
    li t1, 0
    sw t1, 52(t0)
    li t1, 0
    sw t1, 56(t0)
    li t1, 0
    sw t1, 60(t0)
    li t1, 9437215
    sw t1, 64(t0)
    li t1, 31
    sw t1, 68(t0)
    li t1, 0
    sw t1, 72(t0)
    li t1, 0
    sw t1, 76(t0)
    li t1, 12319
    sw t1, 80(t0)
    li t1, 1
    sw t1, 84(t0)
    li t1, 1
    sw t1, 88(t0)
    li t1, 0
    sw t1, 92(t0)
    li t1, 2147483648
    sw t1, 96(t0)
    li t1, 2147483647
    sw t1, 100(t0)
    li t1, 2147483648
    sw t1, 104(t0)
    li t1, 2147483647
    sw t1, 108(t0)
    li t1, 984320
    sw t1, 112(t0)
    li t1, 0
    sw t1, 116(t0)
    li t1, 0
    sw t1, 120(t0)
    li t1, 0
    sw t1, 124(t0)
    li t0, 4293935248
    li t1, 0
    sw t1, 0(t0)
    li t1, 0
    sw t1, 4(t0)
    li t1, 0
    sw t1, 8(t0)
    li t1, 0
    sw t1, 12(t0)
    li t0, 4293939232
    li t1, 2228229
    sw t1, 0(t0)
    li t1, 2048
    sw t1, 4(t0)
    li t1, 1
    sw t1, 8(t0)
    li t1, 2048
    sw t1, 12(t0)
    li t1, 0
    sw t1, 16(t0)
    li t1, 0
    sw t1, 20(t0)
    li t1, 0
    sw t1, 24(t0)
    li t1, 0
    sw t1, 28(t0)
    li t1, 0
    sw t1, 32(t0)
    li t1, 0
    sw t1, 36(t0)
    li t1, 0
    sw t1, 40(t0)
    li t1, 0
    sw t1, 44(t0)
    li t1, 0
    sw t1, 48(t0)
    li t1, 0
    sw t1, 52(t0)
    li t1, 0
    sw t1, 56(t0)
    li t1, 0
    sw t1, 60(t0)
    li t1, 0
    sw t1, 64(t0)
    li t1, 0
    sw t1, 68(t0)
    li t1, 0
    sw t1, 72(t0)
    li t1, 0
    sw t1, 76(t0)
    li t1, 0
    sw t1, 80(t0)
    li t1, 0
    sw t1, 84(t0)
    li t1, 0
    sw t1, 88(t0)
    li t1, 0
    sw t1, 92(t0)
    li t1, 0
    sw t1, 96(t0)
    li t1, 0
    sw t1, 100(t0)
    li t1, 0
    sw t1, 104(t0)
    li t1, 0
    sw t1, 108(t0)
    lw t1, 16(a1)
    srli t1, t1, 1
    addi t2, t1, -1
    slli t1, t2, 16
    or t1, t1, t2
    li t0, 4293935140
    sw t1, 0(t0)
    li t0, 4293939256
    sw t2, 0(t0)
    li t0, 4293939284
    sw a4, 0(t0)
    lw t1, 24(a1)
    li t0, 4293935152
    sw t1, 0(t0)
    li t0, 4293927940
    li t1, 175012
    sw t1, 0(t0)
    li t0, 4293927944
    li t1, 28672
    sw t1, 0(t0)
    li t0, 4293928108
    li t1, 134479872
    sw t1, 0(t0)
    li t3, 0
    li t5, 0
    li t6, 0
    li t0, 4293920776
    li t1, 24
    sw t1, 0(t0)
    li a2, 40
poll_loop:
    csrr t5, 0x7d0
    beq t5, zero, poll_done
    addi t3, t3, 1
    bltu t3, a6, poll_loop
    j timeout_path
poll_done:
    li a2, 50
    li t0, 4293927940
    li t1, 174756
    sw t1, 0(t0)
    li t0, 4293927944
    sw zero, 0(t0)
    li t0, 4293928108
    sw zero, 0(t0)
    sw a0, 72(a7)
    li t0, 4293927940
    li t1, 244388
    sw t1, 0(t0)
    li t0, 4293927944
    li t1, 1879506944
    sw t1, 0(t0)
    li t0, 4293928108
    li t1, 134479872
    sw t1, 0(t0)
    addi t0, a4, -256
    li t4, 64
n3_before_check:
    lw t1, 0(t0)
    li ra, 2779077210
    bne t1, ra, guard_fail
    addi t0, t0, 4
    addi t4, t4, -1
    bne t4, zero, n3_before_check
    add t0, a4, a5
    li t4, 64
n3_after_check:
    lw t1, 0(t0)
    li ra, 2779077210
    bne t1, ra, guard_fail
    addi t0, t0, 4
    addi t4, t4, -1
    bne t4, zero, n3_after_check
    li t0, 4293927940
    li t1, 174756
    sw t1, 0(t0)
    li t0, 4293927944
    sw zero, 0(t0)
    li t0, 4293928108
    sw zero, 0(t0)
    lw t0, 24(a1)
    lw t4, 16(a1)
    srli t4, t4, 2
    li t2, 0
n3_dst_loop:
    lw t1, 0(t0)
    add t2, t2, t1
    slli ra, t2, 5
    xor t2, t2, ra
    srli ra, t2, 3
    xor t2, t2, ra
    addi t0, t0, 4
    addi t4, t4, -1
    bne t4, zero, n3_dst_loop
    lw t1, 72(a7)
    bne t2, t1, isolation_fail
    sw t2, 76(a7)
    addi t0, a4, 0
    lw t4, 16(a1)
    srli t4, t4, 2
    li t2, 0
n3_shadow_loop:
    lw t1, 0(t0)
    li ra, 1515890085
    bne t1, ra, isolation_fail
    add t2, t2, t1
    slli a0, t2, 5
    xor t2, t2, a0
    srli a0, t2, 3
    xor t2, t2, a0
    addi t0, t0, 4
    addi t4, t4, -1
    bne t4, zero, n3_shadow_loop
    sw t2, 80(a7)
    li t1, 1
    sw t1, 92(a7)
    sw t1, 96(a7)
    sw t1, 104(a7)
    li t1, 2779077210
    sw t1, 84(a7)
    sw t1, 88(a7)
    li t1, 1
    sw t1, 100(a7)
    li a3, 0
    li a2, 90
    li t6, 0
    j cleanup
abnormal:
    li a3, 1
    li a2, 92
    li t6, 2
    j cleanup
timeout_path:
    li a3, 2
    li a2, 91
    li t6, 1
    j cleanup
guard_fail:
    li a3, 5
    li a2, 93
    li t6, 2
    j cleanup
isolation_fail:
    li a3, 4
    li a2, 94
    li t6, 2
    j cleanup
data_fail:
    li a3, 3
    li a2, 94
    li t6, 2
    j cleanup
cleanup:
    li t0, 4293927936
    li t1, 174756
    sw t1, 4(t0)
    sw zero, 8(t0)
    sw zero, 172(t0)
    fence iorw, iorw
    li t1, 1447445070
    sw t1, 0(a7)
    li t1, 1
    sw t1, 4(a7)
    li t1, 3
    sw t1, 8(a7)
    sw a3, 12(a7)
    sw a2, 16(a7)
    li t1, 2
    sw t1, 20(a7)
    li t1, 7
    sw t1, 24(a7)
    sw a4, 28(a7)
    sw a5, 32(a7)
    li t1, 256
    sw t1, 36(a7)
    sw a6, 40(a7)
    sw t3, 44(a7)
    sw t5, 48(a7)
    sw t6, 52(a7)
    li t1, 174756
    sw t1, 56(a7)
    sw zero, 60(a7)
    sw zero, 64(a7)
    li t1, 1347308611
    sw t1, 68(a7)
    li t1, 0
    sw t1, 108(a7)
    lw t1, 28(a1)
    sw t1, 112(a7)
    sw zero, 116(a7)
    sw zero, 120(a7)
    sw zero, 124(a7)
    fence iorw, iorw
    li t0, 4293918720
    li t1, 1
    sw t1, 96(t0)
spin_forever:
    jal zero, spin_forever
