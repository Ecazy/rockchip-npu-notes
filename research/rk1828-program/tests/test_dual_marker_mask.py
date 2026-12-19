import json, struct, sys, unittest
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'tools'))
import rk1828_min_container as mc
import rk1828_emulate as emu
from capstone import Cs, CS_ARCH_RISCV, CS_MODE_RISCV32

MODEL=ROOT/'results'/'2026-11-27-m1-dualcore'/'m1-dual-marker-r2.rknn'

@unittest.skipUnless(MODEL.exists(), 'dual marker R2 candidate absent')
class DualMarkerMaskTest(unittest.TestCase):
    def emulate(self, segment, marker, tag, io0=0x400c8000, io1=0x400d0000, core=1, task=0x42, mask=3):
        code=0x15ff0
        md=Cs(CS_ARCH_RISCV, CS_MODE_RISCV32); dec={}
        for ins in md.disasm(segment[code:code+108],code): dec[ins.address]={'mnemonic':ins.mnemonic,'ops':ins.op_str}
        e=emu.Emu(segment,code,1000,dec); e.dev.update({0xf0:io1,0xe8:io0,0xb4:task,0xb0:mask,0x64:core}); e.mem_segments=[(0x000d0000,bytearray(64))]
        for i in range(200):
            if not e.step(): break
            if e.pc==code and i>3: break
        mem=e.mem_segments[0][1]
        vals=[struct.unpack_from('<I',mem,4*j)[0] for j in range(7)]
        return vals,e.trace
    def test_both_markers_mask_high_io1_and_preserve_raw(self):
        d=MODEL.read_bytes(); lay=mc.top_layout_parse(d); segs=[]
        # two commands are contiguous at network_offset; same size 127488
        n=127488
        for i in range(2):
            segs.append(d[lay['network_offset']+i*n:lay['network_offset']+(i+1)*n])
        for i,(seg,marker,tag) in enumerate(((segs[0],1,0x3c003c01),(segs[1],2,0x3c003c02))):
            vals,trace=self.emulate(seg,marker,tag)
            self.assertEqual(struct.pack('<7I',*vals), struct.pack('<7I',0x400c8000,0x400d0000,marker,1,0x42,3,tag))
            self.assertTrue(any(t.get('kind')=='w' and t.get('addr')==0xfff00060 and t.get('value')==1 for t in trace))

if __name__=='__main__': unittest.main()
