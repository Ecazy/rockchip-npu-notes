#!/usr/bin/env python3
"""List explicit store instructions in the core0 barrier function and test scratch overlap."""
import argparse,json
from pathlib import Path
from capstone import Cs,CS_ARCH_RISCV,CS_MODE_RISCV32,CS_MODE_RISCVC
START=0xae90; END=0xb030
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--json',required=True); ap.add_argument('--scratch',default='0xc600'); a=ap.parse_args()
 m=Path(a.model).read_bytes(); n=m.find(b'NNRV'); img=n-16; s=int(a.scratch,0)
 md=Cs(CS_ARCH_RISCV,CS_MODE_RISCV32|CS_MODE_RISCVC); md.detail=True
 stores=[]
 for ins in md.disasm(m[img+START:img+END],START):
  if ins.mnemonic in ('sw','sd','sh','sb'):
   stores.append({'pc':hex(ins.address),'mnemonic':ins.mnemonic,'op':ins.op_str})
 r={'model':str(Path(a.model).resolve()),'scratch':hex(s),'scratch_range':[hex(s),hex(s+0x80)],
    'stores':stores,'literal_scratch_store':any(hex(s) in x['op'] or '0xc6' in x['op'] for x in stores)}
 Path(a.json).write_text(json.dumps(r,indent=1)+'\n'); print(json.dumps(r,indent=1))
if __name__=='__main__': main()
