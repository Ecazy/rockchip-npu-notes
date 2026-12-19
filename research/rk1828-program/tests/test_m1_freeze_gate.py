import json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
FREEZE=ROOT/'results'/'2026-11-27-m1-dualcore'/'freeze-m1.json'
RUNNER=ROOT/'tools'/'rk1828_m1_dualcore_runner.py'

@unittest.skipUnless(FREEZE.exists(), 'M1 freeze absent')
class M1FreezeGateTest(unittest.TestCase):
    def run_runner(self, freeze, dry=True):
        cmd=[sys.executable,str(RUNNER),'--freeze',str(freeze),'--out-dir','/tmp/m1-gate-test','--tag','m1','--core-mask','0x3']
        if dry: cmd.append('--dry-run')
        return subprocess.run(cmd,capture_output=True,text=True)

    def test_valid_freeze_preflight_passes_without_device(self):
        r=self.run_runner(FREEZE)
        self.assertEqual(r.returncode,0,r.stderr)
        self.assertIn('"dry_run": true',r.stdout)
        self.assertNotIn('rknn3_model_test',r.stdout)

    def test_corrupt_model_hash_rejected_before_device(self):
        f=json.loads(FREEZE.read_text())
        f['candidate']['model']['sha256']='0'*64
        with tempfile.NamedTemporaryFile('w',suffix='.json',delete=False) as t:
            json.dump(f,t); name=t.name
        try:
            r=self.run_runner(name)
            self.assertNotEqual(r.returncode,0)
            self.assertIn('frozen asset hash mismatch',r.stderr)
        finally:
            os.unlink(name)

if __name__=='__main__': unittest.main()

class M1MaskDeclarationTest(unittest.TestCase):
    MODEL=ROOT/'results'/'2026-11-27-m1-dualcore'/'m1-single-core0-mask1.rknn'
    @unittest.skipUnless(MODEL.exists(), 'single-core0 mask candidate absent')
    def test_mask_popcount_must_match_header_npu(self):
        import rk1828_m1_dualcore_runner as m1
        self.assertEqual(m1.check_mask_declaration(self.MODEL,'0x2')['header_npu'],1)
        with self.assertRaises(SystemExit):
            m1.check_mask_declaration(self.MODEL,'0x3')
