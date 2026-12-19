"""One-command reproduction of the only two self-authored device results that survived review.

Builds two programs from scratch (no vendor plan involved), runs them on the device and compares
against CPU references:

  OP_NEG2    read input buffer -> flip both fp16 sign bits -> write output buffer
  OP_CHAIN2  ... -> fp16 negate -> scratch buffer -> fp16 negate -> output (= identity)

Both programs set the container entry to 0xa100, which is where their code is written, so the
device executes *our* instructions (C-1276: judge by the entry field, not by "prefix intact").

Usage: python tools/verify_rv32_ops.py [--container ...] [--weight ...] [--input ...]
Exit code 0 only when both operators match bit for bit.
"""
import argparse, hashlib, os, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emit_own_program as E
import rk1828_onboard as ob

CODE = 0xa100
N = 161280
SCRATCH = 2 * 0x50000


def _pcrel(delta):
    hi = ((delta + 0x800) >> 12) & 0xFFFFF
    hs = hi - 0x100000 if hi & 0x80000 else hi
    return hi, delta - (hs << 12)


def _prologue():
    h, l = _pcrel(0x60 - CODE)
    return [
        "    auipc  a0, 0",
        "    lui    t3, %d" % h,
        "    addi   t3, t3, %d" % l,
        "    add    a0, a0, t3",
        "    li     t4, 0x8000",
        "    slli   t4, t4, 16",
        "    li     t5, 0x8000",
        "    or     t4, t4, t5                 # 0x80008000, both fp16 lanes",
    ]


def _binop_loop(label, src, dst, n, insn="xor"):
    return [
        "    mv     t0, %s" % src,
        "    mv     t1, %s" % dst,
        "    li     t2, %d" % n,
        label + ": lw     t3, 0(t0)",
        "    %s    t3, t3, t4" % insn,
        "    sw     t3, 0(t1)",
        "    addi   t0, t0, 4",
        "    addi   t1, t1, 4",
        "    addi   t2, t2, -2",
        "    bnez   t2, " + label,
    ]


def build(mode):
    body = _prologue()
    if mode == "abs":
        body += ["    lw     t0, 136(a0)", "    lw     t1, 144(a0)",
                 "    li     t4, 0x7fff",
                 "    slli   t5, t4, 16",
                 "    or     t4, t4, t5                 # 0x7fff7fff, clears both sign bits"]
        body += _binop_loop("op", "t0", "t1", N, insn="and")
    elif mode == "neg":
        body += ["    lw     t0, 136(a0)", "    lw     t1, 144(a0)"]
        body += _binop_loop("op", "t0", "t1", N)
    else:
        body += ["    lw     a1, 144(a0)", "    lw     t0, 136(a0)",
                 "    li     t6, %d" % SCRATCH, "    add    t1, t0, t6"]
        body += _binop_loop("sa", "t0", "t1", N)
        body += ["    lw     t0, 136(a0)", "    add    t0, t0, t6", "    mv     t1, a1"]
        body += _binop_loop("sb", "t0", "t1", N)
    asm = E.HEADER.format(code=hex(CODE)) + "\n".join(body) + """
    lui   t0, 1048320
    li    t1, 1
    sw    t1, 96(t0)
1:  j      1b
"""
    return E._assemble(asm, CODE)


def make_container(base_path, prog, out_path):
    d = bytearray(open(base_path, "rb").read())
    i = d.find(b"NNRV")
    struct.pack_into("<I", d, i + 8, CODE)          # entry -> our code
    d[0x940 + CODE:0x940 + CODE + len(prog)] = prog
    open(out_path, "wb").write(bytes(d))
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", default="results/2026-12-01-official-layer/vendor/model_full.rknn")
    ap.add_argument("--weight", default="results/2026-12-01-official-layer/vendor/model_full.weight")
    ap.add_argument("--input", default="results/2026-12-01-official-layer/x.npy")
    ap.add_argument("--out", default="results/2026-12-08-c-layer0/verify-ops")
    ap.add_argument("--repeat", type=int, default=2,
                    help="run each operator this many times and require identical device output")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    x = np.load(a.input).astype(np.float32)
    xw = x.reshape(-1).astype(np.float16).view(np.uint16)

    ok = True
    for mode, ref_name in (("neg", "xor 0x8000"), ("abs", "and 0x7fff"), ("chain", "identity")):
        prog = build(mode)
        ck = make_container(a.container, prog, os.path.join(a.out, "OP_%s_verify.rknn" % mode))
        digests = []
        for rep in range(max(1, a.repeat)):
            d = os.path.join(a.out, "%s-r%d" % (mode, rep))
            os.makedirs(d, exist_ok=True)
            ob.run_device(ck, a.weight, x, d, 240)
            p = os.path.join(d, "device-out.npy")
            if not os.path.exists(p):
                print("%-6s rep%d NO OUTPUT" % (mode, rep)); ok = False; break
            raw = open(p, "rb").read()
            digests.append(hashlib.sha256(raw).hexdigest())
            got = np.load(p).reshape(-1).astype(np.float16).view(np.uint16)
            ref = (np.bitwise_xor(xw, np.uint16(0x8000)) if mode == "neg"
                   else (np.bitwise_and(xw, np.uint16(0x7FFF)) if mode == "abs" else xw))
            n = min(got.size, ref.size)
            eq = int(np.sum(got[:n] == ref[:n]))
            good = (eq == n and n == N)
            ok = ok and good
            print("%-6s (%s) rep%d: %d/%d bitwise equal -> %s"
                  % (mode, ref_name, rep, eq, n, "PASS" if good else "FAIL"))
        if len(set(digests)) > 1:
            print("%-6s deterministic: FAIL (%d distinct outputs)" % (mode, len(set(digests))))
            ok = False
        elif digests:
            print("%-6s deterministic: PASS" % mode)
    print("VERDICT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
