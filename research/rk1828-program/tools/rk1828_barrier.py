"""Own inline P1 barrier lowerer for the observed runtime mask3/Core0/1 pair.

Generated code preserves a0,a2..a6. Clobbers t0..t6,a1,a7; callers must reset
their vector payload pointer and NPU block bases. It is not a firmware ABI call.
Device synchronization is unverified until a paired data-dependent experiment.
"""


def barrier_lines(label, local_core):
    if type(local_core) is not int or local_core not in (0, 1):
        raise ValueError("barrier currently supports root0, local0/1, mask3 only")
    if not label or not label.replace("_", "a").isalnum() or label[0].isdigit():
        raise ValueError("invalid assembly label prefix")
    return [
        f"{label}_start:", "    li t3, 0xfff00000",
        f"{label}_csr:", "    csrr t2, 0x7d0", f"    beqz t2, {label}_config",
        "    li t0, 0x80000300", "    and t4, t2, t0", "    li t1, 0x80000000",
        f"    beq t4, t1, {label}_csr", "    li t4, 0x007fffff", "    sw t4, 64(t3)",
        "    li t5, 0xfff00804", "    li t4, 1", "    sw t4, 0(t5)",
        f"{label}_config:", "    li t0, 0xfff02400", "    li t1, 0x3baa4", "    li t2, 0x40040000",
        "    sw t1, 4(t0)", "    sw t2, 8(t0)", "    li t2, 0x0c002300", "    sw t2, 160(t0)",
        f"    li t4, {local_core + 3}", "    sw t4, 0(zero)", "    fence rw, rw",
        f"    li t5, {local_core}", f"    bnez t5, {label}_worker", "    li t6, 24",
        *["    nop"] * 7,
        f"{label}_root_poll:", "    lw a1, 0(zero)", "    and a7, a1, t6",
        f"    bne a7, t6, {label}_root_poll", "    sw t6, 4(zero)", "    li a1, 32",
        "    sw a1, 0(zero)", f"    j {label}_cleanup",
        f"{label}_worker:", "    lw a1, 0(zero)", "    srl a7, a1, t4", "    andi a7, a7, 1",
        f"    bnez a7, {label}_worker",
        f"{label}_cleanup:", "    li t1, 0x2aaa4", "    li t2, 0", "    sw t1, 4(t0)",
        "    sw t2, 8(t0)", "    fence rw, rw", f"{label}_end:",
    ]
