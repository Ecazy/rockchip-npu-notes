    auipc a0, 0
    addi a0, a0, -256
    lw a1, 16(a0)
    addi a2, zero, 0
    addi a3, zero, 0
    addi a4, zero, 0
    addi a5, zero, 0
    addi a6, zero, 0
    addi a7, zero, 0
    addi t3, zero, 0
    addi t5, zero, 0
    addi t6, zero, 0
    li t0, 1073733632
    bltu t0, a0, fatal_no_diag
    beq a1, zero, fatal_no_diag
    andi t0, a1, 63
    bne t0, zero, fatal_no_diag
    li t0, 1073741760
    bltu t0, a1, fatal_no_diag
    li t2, 8192
    add t0, a0, t2
    bgeu a1, t0, noov_1
    addi t1, a1, 64
    bltu a0, t1, fatal_no_diag
noov_1:
    lw a7, 8(a1)
    lw a4, 12(a1)
    lw a5, 16(a1)
    lw a6, 32(a1)
    lw t3, 40(a1)
    beq a7, zero, fatal_no_diag
    andi t0, a7, 63
    bne t0, zero, fatal_no_diag
    li t0, 1073741696
    bltu t0, a7, fatal_no_diag
    li t2, 8192
    add t0, a0, t2
    bgeu a7, t0, noov_2
    addi t1, a7, 128
    bltu a0, t1, fatal_no_diag
noov_2:
    addi t0, a1, 64
    bgeu a7, t0, noov_3
    addi t1, a7, 128
    bltu a1, t1, fatal_no_diag
noov_3:
    li t0, 4
    bltu a5, t0, fatal_no_diag
    li t0, 65536
    bltu t0, a5, fatal_no_diag
    andi t0, a5, 3
    bne t0, zero, fatal_no_diag
    andi t0, a4, 3
    bne t0, zero, fatal_no_diag
    li t0, 256
    bltu a4, t0, fatal_no_diag
    li t0, 294912
    bgeu a4, t0, fatal_no_diag
    li t0, 294656
    bltu t0, a4, fatal_no_diag
    sub t0, t0, a4
    bltu t0, a5, fatal_no_diag
    andi t0, t3, 3
    bne t0, zero, fatal_no_diag
    li t0, 1073741824
    sub t0, t0, a5
    bltu t0, t3, fatal_no_diag
    lw t4, 20(a1)
    andi t0, t4, 3
    bne t0, zero, fatal_no_diag
    li t0, 1073741824
    sub t0, t0, a5
    bltu t0, t4, fatal_no_diag
    lw ra, 24(a1)
    andi t0, ra, 3
    bne t0, zero, fatal_no_diag
    li t0, 1073741824
    sub t0, t0, a5
    bltu t0, ra, fatal_no_diag
    addi t0, a1, 64
    bgeu a0, t0, noov_4
    li t2, 8192
    add t1, a0, t2
    bltu a1, t1, fatal_no_diag
noov_4:
    addi t0, a7, 128
    bgeu a0, t0, noov_5
    li t2, 8192
    add t1, a0, t2
    bltu a7, t1, fatal_no_diag
noov_5:
    add t0, t4, a5
    bgeu a0, t0, noov_6
    li t2, 8192
    add t1, a0, t2
    bltu t4, t1, fatal_no_diag
noov_6:
    add t0, ra, a5
    bgeu a0, t0, noov_7
    li t2, 8192
    add t1, a0, t2
    bltu ra, t1, fatal_no_diag
noov_7:
    add t0, t3, a5
    bgeu a0, t0, noov_8
    li t2, 8192
    add t1, a0, t2
    bltu t3, t1, fatal_no_diag
noov_8:
    addi t0, a7, 128
    bgeu a1, t0, noov_9
    addi t1, a1, 64
    bltu a7, t1, fatal_no_diag
noov_9:
    add t0, t4, a5
    bgeu a1, t0, noov_10
    addi t1, a1, 64
    bltu t4, t1, fatal_no_diag
noov_10:
    add t0, ra, a5
    bgeu a1, t0, noov_11
    addi t1, a1, 64
    bltu ra, t1, fatal_no_diag
noov_11:
    add t0, t3, a5
    bgeu a1, t0, noov_12
    addi t1, a1, 64
    bltu t3, t1, fatal_no_diag
noov_12:
    add t0, t4, a5
    bgeu a7, t0, noov_13
    addi t1, a7, 128
    bltu t4, t1, fatal_no_diag
noov_13:
    add t0, ra, a5
    bgeu a7, t0, noov_14
    addi t1, a7, 128
    bltu ra, t1, fatal_no_diag
noov_14:
    add t0, t3, a5
    bgeu a7, t0, noov_15
    addi t1, a7, 128
    bltu t3, t1, fatal_no_diag
noov_15:
    add t0, ra, a5
    bgeu t4, t0, noov_16
    add t1, t4, a5
    bltu ra, t1, fatal_no_diag
noov_16:
    add t0, t3, a5
    bgeu t4, t0, noov_17
    add t1, t4, a5
    bltu t3, t1, fatal_no_diag
noov_17:
    add t0, t3, a5
    bgeu ra, t0, noov_18
    add t1, ra, a5
    bltu t3, t1, fatal_no_diag
noov_18:
    li a2, 1
    li t3, 0
    li t5, 0
readiness_loop:
    csrr t5, 0x7d0
    beq t5, zero, readiness_done
    li t1, 2147484416
    and t0, t5, t1
    li t2, 2147483648
    beq t0, t2, readiness_wait
    li t0, 4293918784
    li t1, 8388607
    sw t1, 0(t0)
    li t0, 4293920772
    li t1, 1
    sw t1, 0(t0)
    j readiness_done
readiness_wait:
    addi t3, t3, 1
    bltu t3, a6, readiness_loop
    li a3, 6
    li a2, 96
    li t6, 3
    j cleanup_readiness_timeout_unknown
readiness_done:
    li t3, 0
    li t5, 0
    li t6, 0
    lw t0, 0(a1)
    li t1, 1096172110
    bne t0, t1, abnormal
    lw t0, 4(a1)
    li t1, 1
    bne t0, t1, abnormal
    lw t0, 36(a1)
    li t1, 256
    bne t0, t1, abnormal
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
    li a2, 20
    lw t0, 20(a1)
    lw t4, 16(a1)
    srli t4, t4, 2
    li t2, 0
n1_src_loop:
    lw t1, 0(t0)
    add t2, t2, t1
    slli ra, t2, 5
    xor t2, t2, ra
    srli ra, t2, 3
    xor t2, t2, ra
    addi t0, t0, 4
    addi t4, t4, -1
    bne t4, zero, n1_src_loop
    sw t2, 72(a7)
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
n1_before_init:
    sw t1, 0(t0)
    addi t0, t0, 4
    addi t4, t4, -1
    bne t4, zero, n1_before_init
    add t0, a4, a5
    li t1, 2779077210
    li t4, 64
n1_after_init:
    sw t1, 0(t0)
    addi t0, t0, 4
    addi t4, t4, -1
    bne t4, zero, n1_after_init
    addi t0, a4, 0
    srli t4, a5, 2
    li t1, 1515890085
n1_target_init:
    sw t1, 0(t0)
    addi t0, t0, 4
    addi t4, t4, -1
    bne t4, zero, n1_target_init
    li t0, 4293927940
    li t1, 174756
    sw t1, 0(t0)
    li t0, 4293927944
    sw zero, 0(t0)
    li t0, 4293928108
    sw zero, 0(t0)
    li a2, 30
    lw t1, 16(a1)
    srli t1, t1, 1
    addi t2, t1, -1
    slli ra, t2, 16
    or ra, ra, t2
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
    sw ra, 20(t0)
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
    sw t2, 24(t0)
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
    li t0, 4293935152
    sw a4, 0(t0)
    lw t1, 20(a1)
    li t0, 4293939284
    sw t1, 0(t0)
    li t0, 4293927940
    li t1, 191140
    sw t1, 0(t0)
    li t0, 4293927944
    li t1, 117440512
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
post_poll_loop:
    csrr t5, 0x7d0
    beq t5, zero, post_poll_wait
    li t1, 2147484416
    and t0, t5, t1
    li t2, 2147483648
    beq t0, t2, post_poll_wait
    li t0, 4293918784
    li t1, 8388607
    sw t1, 0(t0)
    li t0, 4293920772
    li t1, 1
    sw t1, 0(t0)
    li t0, 124
    add t0, a7, t0
    li t1, 1
    sw t1, 0(t0)
    j post_poll_done
post_poll_wait:
    addi t3, t3, 1
    bltu t3, a6, post_poll_loop
    li a3, 2
    li a2, 91
    li t6, 1
    j cleanup_timeout_unknown
post_poll_done:
    li a2, 50
    li t0, 4293927940
    li t1, 174756
    sw t1, 0(t0)
    li t0, 4293927944
    sw zero, 0(t0)
    li t0, 4293928108
    sw zero, 0(t0)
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
n1_before_check:
    lw t1, 0(t0)
    li ra, 2779077210
    bne t1, ra, guard_fail
    addi t0, t0, 4
    addi t4, t4, -1
    bne t4, zero, n1_before_check
    add t0, a4, a5
    li t4, 64
n1_after_check:
    lw t1, 0(t0)
    li ra, 2779077210
    bne t1, ra, guard_fail
    addi t0, t0, 4
    addi t4, t4, -1
    bne t4, zero, n1_after_check
    addi t0, a4, 0
    srli t4, a5, 2
    li t2, 0
n1_readback:
    lw t1, 0(t0)
    add t2, t2, t1
    slli ra, t2, 5
    xor t2, t2, ra
    srli ra, t2, 3
    xor t2, t2, ra
    addi t0, t0, 4
    addi t4, t4, -1
    bne t4, zero, n1_readback
    li t0, 4293927940
    li t1, 174756
    sw t1, 0(t0)
    li t0, 4293927944
    sw zero, 0(t0)
    li t0, 4293928108
    sw zero, 0(t0)
    lw t1, 72(a7)
    bne t2, t1, isolation_fail
    sw t2, 76(a7)
    lw t0, 40(a1)
    lw t4, 16(a1)
    srli t4, t4, 2
    li t2, 0
n1_shadow_loop:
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
    bne t4, zero, n1_shadow_loop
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
    j cleanup_safe_completed
fatal_no_diag:
    j finish_signal_spin
abnormal:
    li a3, 1
    li a2, 92
    li t6, 2
    j cleanup_prestart
guard_fail:
    li a3, 5
    li a2, 93
    li t6, 2
    j cleanup_safe_completed
isolation_fail:
    li a3, 4
    li a2, 94
    li t6, 2
    j cleanup_safe_completed
data_fail:
    li a3, 3
    li a2, 94
    li t6, 2
    j cleanup_safe_completed
cleanup_safe_completed:
    li t0, 4293927936
    li t1, 174756
    sw t1, 4(t0)
    sw zero, 8(t0)
    sw zero, 172(t0)
    fence iorw, iorw
    li t1, 1447445070
    sw t1, 0(a7)
    li t1, 2
    sw t1, 4(a7)
    li t1, 1
    sw t1, 8(a7)
    sw a3, 12(a7)
    sw a2, 16(a7)
    li t1, 1
    sw t1, 20(a7)
    li t1, 30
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
    li t1, 1
    sw t1, 116(a7)
    li t1, 1
    sw t1, 120(a7)
    j finish_signal_spin
cleanup_prestart:
    li t0, 4293927936
    li t1, 174756
    sw t1, 4(t0)
    sw zero, 8(t0)
    sw zero, 172(t0)
    fence iorw, iorw
    li t1, 1447445070
    sw t1, 0(a7)
    li t1, 2
    sw t1, 4(a7)
    li t1, 1
    sw t1, 8(a7)
    sw a3, 12(a7)
    sw a2, 16(a7)
    li t1, 1
    sw t1, 20(a7)
    li t1, 30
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
    li t1, 0
    sw t1, 116(a7)
    li t1, 1
    sw t1, 120(a7)
    sw zero, 124(a7)
    j finish_signal_spin
cleanup_timeout_unknown:
    li t1, 1447445070
    sw t1, 0(a7)
    li t1, 2
    sw t1, 4(a7)
    li t1, 1
    sw t1, 8(a7)
    sw a3, 12(a7)
    sw a2, 16(a7)
    li t1, 1
    sw t1, 20(a7)
    li t1, 30
    sw t1, 24(a7)
    sw a4, 28(a7)
    sw a5, 32(a7)
    li t1, 256
    sw t1, 36(a7)
    sw a6, 40(a7)
    sw t3, 44(a7)
    sw t5, 48(a7)
    sw t6, 52(a7)
    sw zero, 56(a7)
    sw zero, 60(a7)
    sw zero, 64(a7)
    li t1, 1162825044
    sw t1, 68(a7)
    li t1, 0
    sw t1, 108(a7)
    lw t1, 28(a1)
    sw t1, 112(a7)
    li t1, 2
    sw t1, 116(a7)
    li t1, 0
    sw t1, 120(a7)
    sw zero, 124(a7)
    j finish_signal_spin
cleanup_readiness_timeout_unknown:
    li t1, 1447445070
    sw t1, 0(a7)
    li t1, 2
    sw t1, 4(a7)
    li t1, 1
    sw t1, 8(a7)
    sw a3, 12(a7)
    sw a2, 16(a7)
    li t1, 1
    sw t1, 20(a7)
    li t1, 30
    sw t1, 24(a7)
    sw a4, 28(a7)
    sw a5, 32(a7)
    li t1, 256
    sw t1, 36(a7)
    sw a6, 40(a7)
    sw t3, 44(a7)
    sw t5, 48(a7)
    sw t6, 52(a7)
    sw zero, 56(a7)
    sw zero, 60(a7)
    sw zero, 64(a7)
    li t1, 1162825044
    sw t1, 68(a7)
    li t1, 0
    sw t1, 108(a7)
    lw t1, 28(a1)
    sw t1, 112(a7)
    li t1, 3
    sw t1, 116(a7)
    li t1, 0
    sw t1, 120(a7)
    sw zero, 124(a7)
    j finish_signal_spin
finish_signal_spin:
    fence iorw, iorw
    li t0, 4293918720
    li t1, 1
    sw t1, 96(t0)
spin_forever:
    jal zero, spin_forever
