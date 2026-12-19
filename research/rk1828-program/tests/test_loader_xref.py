import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_loader_xref as lx
FW = '/home/maoyu/rk1828-build/pkg/root_m2/usr/lib/firmware/rknn3_rk1820.img'

@unittest.skipUnless(os.path.exists(FW), 'V1.2.0 firmware not available')
class LoaderXrefTest(unittest.TestCase):
    def test_halfword_boundary_auipc_is_found(self):
        # c.nop at 0; auipc a0,0 at 2; addi a0,a0,0x100 at 6; target at 0x102.
        payload = bytearray(0x103)
        payload[0:10] = bytes.fromhex("01001705000013050510")
        payload[0x102] = ord("X")
        hits = lx.scan(bytes(payload), 0, 0x102)
        self.assertEqual([(h["pc"], h["target"]) for h in hits], [("0x2", "0x102")])
    def test_exact_loader_string_and_no_reloc_xref(self):
        import rk1828_exec_type_audit as ea
        from pathlib import Path
        parts = ea.parse_rkaf(Path(FW).read_bytes())
        p = parts['payloads']['subsoc_os']; base = parts['partitions']['subsoc_os']['load_address_field']
        load = lx.full_string(p, lx.NEEDLES['load_command'])
        rel = lx.full_string(p, lx.NEEDLES['relocation'])
        self.assertIsNotNone(load); self.assertIsNotNone(rel)
        self.assertTrue(load['text'].startswith('I RKNN3: Loading command for core'))
        self.assertEqual(load['start'], 0x1bc7b8)
        self.assertEqual(rel['start'], 0x19b6e8)
        hits = lx.scan(p, base, base + load['start'])
        self.assertEqual([(h['pc'], h['target']) for h in hits],
                         [('0x2af2930', '0x2bbcbb8')])
        self.assertEqual(lx.scan(p, base, base + rel['start']), [])

if __name__ == '__main__': unittest.main()
