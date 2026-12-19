#!/usr/bin/env python3
"""Barrier entry + post-low0-write immediate + common-return snapshot (no stack/DDMA).

Hooks:
  ae90 entry -> record counter/entry fields
  af58 after `sw t3,0(zero)` -> record immediate low0/4/a2 with same counter
  b02c common return -> record exit fields, valid, a0=0, return b030
  a1fc report -> copy 22-word scratch to output then report
No DDMA reads, no stack, no output overwrite before final diagnostic.
"""
from __future__ import annotations
import argparse, hashlib, json, struct, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import emit_own_program as eop
import rk1828_readout_base as rb
import rk1828_barrier_scratch_nostack as base

ENTRY_HOOK=0xae90; ENTRY_CAVE=0xbe20; ENTRY_RESUME=0xae94
IMM_HOOK=0xaf58; IMM_CAVE=0xc000; IMM_RESUME=0xaf5c
RET_HOOK=0xb02c; RET_CAVE=0xbf00; RET_RESUME=0xb030
FINAL_HOOK=0xa1fc; FINAL_CAVE=0xc100; SCRATCH=0xc800; IO_OFF=0x90; EP=0x70

def asm(addr,lines): return eop._assemble(eop.HEADER.format(code=hex(addr))+"\n".join(lines)+"\n",addr)
def jw(target,pc): return "    .word %#010x" % base.jal(0,target,pc)

def check_anchor(code: bytes, cave: int):
    """Verify the first AUIPC + LUI/ADDI sequence resolves to SCRATCH."""
    from capstone import Cs, CS_ARCH_RISCV, CS_MODE_RISCV32, CS_MODE_RISCVC
    md=Cs(CS_ARCH_RISCV,CS_MODE_RISCV32|CS_MODE_RISCVC); md.detail=True
    ins=list(md.disasm(code,cave))
    if len(ins)<3 or ins[0].mnemonic!='auipc': raise SystemExit('anchor: no auipc at %#x'%cave)
    anchor=cave+(ins[0].operands[1].imm<<12)
    lui=ins[1]; addi=ins[2]
    if lui.mnemonic!='lui' or addi.mnemonic!='addi': raise SystemExit('anchor sequence mismatch at %#x'%cave)
    val=(lui.operands[1].imm<<12)+addi.operands[2].imm
    if anchor+val != SCRATCH: raise SystemExit('scratch anchor %#x+%#x != %#x'%(anchor,val,SCRATCH))

def build(model,out):
    m=Path(model).read_bytes(); n=m.find(b'NNRV'); img=n-16
    for a in (ENTRY_CAVE,RET_CAVE,IMM_CAVE,FINAL_CAVE):
        if any(m[img+a:img+a+128]): raise SystemExit('cave %#x not zero'%a)
    d=bytearray(m)
    def cave_store(base_off, low_offs, arg_offs, seq_off, tag_off, valid_off, tag, resume):
        L=["    auipc a3, 0"]
        L += rb._lui_addi("a4", SCRATCH-base_off)
        L += ["    add a3,a3,a4", "    lw a4,0(a3)", "    sw a4,%d(a3)"%seq_off,
              "    lw a4,0(zero)", "    sw a4,%d(a3)"%low_offs[0],
              "    lw a4,4(zero)", "    sw a4,%d(a3)"%low_offs[1]]
        L += ["    sw a0,%d(a3)"%arg_offs[0], "    sw a1,%d(a3)"%arg_offs[1], "    sw a2,%d(a3)"%arg_offs[2]]
        L += rb._lui_addi("a4",tag); L += ["    sw a4,%d(a3)"%tag_off]
        if valid_off is not None:
            L += ["    addi a4,zero,1", "    sw a4,%d(a3)"%valid_off]
        pc=base_off+4*len(L); L.append(jw(resume,pc)); return L
    # Entry has its own counter increment / clear flags.
    E=["    auipc a3, 0"]
    E += rb._lui_addi("a4", SCRATCH-ENTRY_CAVE)
    E += ["    add a3,a3,a4", "    lw a4,0(a3)", "    addi a4,a4,1", "    sw a4,0(a3)", "    sw a4,24(a3)",
          "    sw zero,60(a3)", "    sw zero,84(a3)",
          "    lw a4,0(zero)", "    sw a4,4(a3)", "    lw a4,4(zero)", "    sw a4,8(a3)",
          "    sw a0,12(a3)", "    sw a1,16(a3)", "    sw a2,20(a3)"]
    E += rb._lui_addi("a4",0xCAFE0001); E += ["    sw a4,28(a3)", "    lui a3,524288"]
    pc=ENTRY_CAVE+4*len(E); E.append(jw(ENTRY_RESUME,pc)); en=asm(ENTRY_CAVE,E)
    # Immediate after low0 write: low0/4/a2 + seq + tagC + valid84
    I=["    auipc a3, 0"]
    I += rb._lui_addi("a4", SCRATCH-IMM_CAVE)
    I += ["    add a3,a3,a4", "    lw a4,0(a3)", "    sw a4,76(a3)",
          "    lw a4,0(zero)", "    sw a4,64(a3)", "    lw a4,4(zero)", "    sw a4,68(a3)",
          "    sw a2,72(a3)", "    addi a4,zero,1", "    sw a4,84(a3)"]
    I += rb._lui_addi("a4",0xCAFE0003); I += ["    sw a4,80(a3)"]
    pc=IMM_CAVE+4*len(I); I.append(jw(IMM_RESUME,pc)); imm=asm(IMM_CAVE,I)
    # Common return: exit fields, valid60=1, a0=0, return b030.
    R=["    auipc a3, 0"]
    R += rb._lui_addi("a4", SCRATCH-RET_CAVE)
    R += ["    add a3,a3,a4", "    lw a4,0(a3)", "    sw a4,52(a3)",
          "    lw a4,0(zero)", "    sw a4,32(a3)", "    lw a4,4(zero)", "    sw a4,36(a3)",
          "    sw a0,40(a3)", "    sw a1,44(a3)", "    sw a2,48(a3)"]
    R += rb._lui_addi("a4",0xCAFE0002); R += ["    sw a4,56(a3)", "    addi a4,zero,1", "    sw a4,60(a3)", "    addi a0,zero,0"]
    pc=RET_CAVE+4*len(R); R.append(jw(RET_RESUME,pc)); ret=asm(RET_CAVE,R)
    # Final reads 22 words offset 0..84
    F=["    auipc t0, 0"]
    F += rb._lui_addi("a4", SCRATCH-FINAL_CAVE)
    F += ["    add a3,t0,a4"]
    F += rb._lui_addi("a4", EP-FINAL_CAVE)
    F += ["    add a1,t0,a4", "    lw a0,%d(a1)"%IO_OFF, "    lui a5,262144", "    addi a5,a5,-1", "    and a0,a0,a5"]
    for i in range(22): F += ["    lw a4,%d(a3)"%(4*i), "    sw a4,%d(a0)"%(4*i)]
    # Read back the runtime bytes of the immediate hook site and its neighbors.
    for k,addr in enumerate([0xaf54,0xaf58,0xaf5c,0xb02c]):
        F += rb._lui_addi("t3", addr-FINAL_CAVE)
        F += ["    add t3,t0,t3", "    lw a4,0(t3)", "    sw a4,%d(a0)"%(88+4*k)]
    F += ["    lui a4,1048320", "    addi a3,zero,1", "    sw a3,96(a4)", "1:  j 1b"]
    fin=asm(FINAL_CAVE,F)
    for a,data in [(ENTRY_CAVE,en),(IMM_CAVE,imm),(RET_CAVE,ret)]:
        check_anchor(data,a)
    for a,data in [(ENTRY_CAVE,en),(IMM_CAVE,imm),(RET_CAVE,ret),(FINAL_CAVE,fin)]: d[img+a:img+a+len(data)]=data
    for hook,cave in [(ENTRY_HOOK,ENTRY_CAVE),(IMM_HOOK,IMM_CAVE),(RET_HOOK,RET_CAVE),(FINAL_HOOK,FINAL_CAVE)]:
        d[img+hook:img+hook+4]=struct.pack('<I',base.jal(0,cave,hook))
    Path(out).write_bytes(d)
    return {'model':str(Path(model).resolve()),'out':str(Path(out).resolve()),'out_sha256':hashlib.sha256(d).hexdigest(),
            'caves':{'entry':hex(ENTRY_CAVE),'immediate':hex(IMM_CAVE),'return':hex(RET_CAVE),'final':hex(FINAL_CAVE)},
            'hooks':{'entry':hex(ENTRY_HOOK),'immediate':hex(IMM_HOOK),'return':hex(RET_HOOK),'final':hex(FINAL_HOOK)},
            'scratch':hex(SCRATCH),'read_words':26,'no_stack':True,'no_ddma_reads':True,'diagnostic_only':True}

def analyze(npy):
    import numpy as np
    x=np.load(npy).ravel(); h=x.astype(np.float16).view(np.uint16)
    if len(h)<52: raise SystemExit('need 26 words')
    w=[int(h[2*i])|(int(h[2*i+1])<<16) for i in range(26)]
    bad=[i for i in range(26) if (int(h[2*i])&0x7c00)==0x7c00 or (int(h[2*i+1])&0x7c00)==0x7c00]
    tags_ok=w[7]==0xCAFE0001 and w[14]==0xCAFE0002 and w[20]==0xCAFE0003
    paired=w[6]==w[13]==w[19] and w[15]==1 and w[21]==1
    return {'words':[hex(x) for x in w],'unreliable_words':bad,'entry_seq':hex(w[6]),'exit_seq':hex(w[13]),
            'immediate_seq':hex(w[19]),'tags_ok':tags_ok,'paired':paired,
            'immediate_low':[hex(w[16]),hex(w[17])],'immediate_a2':hex(w[18]),
            'runtime_code_words':{'0xaf54':hex(w[22]),'0xaf58':hex(w[23]),'0xaf5c':hex(w[24]),'0xb02c':hex(w[25])}}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model'); ap.add_argument('--out'); ap.add_argument('--json'); ap.add_argument('--analyze')
    a=ap.parse_args()
    if a.analyze: print(json.dumps(analyze(a.analyze),indent=1)); return 0
    if not(a.model and a.out and a.json): raise SystemExit('model/out/json required')
    r=build(a.model,a.out); Path(a.json).write_text(json.dumps(r,indent=1)+'\n'); print(json.dumps(r,indent=1))
if __name__=='__main__': raise SystemExit(main())
