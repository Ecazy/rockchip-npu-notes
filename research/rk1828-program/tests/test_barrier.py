from pathlib import Path
import re,sys,unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from rk1828_barrier import barrier_lines


class BarrierLoweringTests(unittest.TestCase):
    def test_inline_body_never_calls_vendor_or_uses_s_registers(self):
        for role in [0,1]:
            text='\n'.join(barrier_lines('phase',role))
            self.assertFalse(re.search(r'\bs(?:[0-9]|1[01])\b',text))
            self.assertFalse(re.search(r'\b(?:jalr|call|ret)\b',text))
            self.assertIn('0x0c002300',text)
            self.assertIn('0x40040000',text)

    def test_unique_phase_labels_allow_repeated_collectives(self):
        text='\n'.join(barrier_lines('first',0)+barrier_lines('second',0))
        labels=re.findall(r'^([A-Za-z0-9_]+):',text,re.M)
        self.assertEqual(len(labels),len(set(labels)))

    def test_unverified_role_and_injected_label_are_rejected(self):
        for role in [2,-1,True]:
            with self.assertRaises(ValueError):barrier_lines('safe',role)
        for label in ['','1bad','bad\nlabel','bad:']:
            with self.assertRaises(ValueError):barrier_lines(label,0)


if __name__=='__main__':unittest.main()
