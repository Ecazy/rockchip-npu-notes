import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from rk1828_layer0_input_layout import replace
from rk1828_layer0_segment_gen import segments
from rk1828_internal_layout import translate_plan

WHOLE = ROOT / 'results/2026-12-10-gemm-envelope/aligned-plan.json'
PROFILE = ROOT / 'results/2026-12-10-operator-lowering/RMSNorm-280x576/plan.json'


@unittest.skipUnless(WHOLE.exists() and PROFILE.exists(), 'admitted profiles are unavailable')
class DirectInputLayout(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(WHOLE.read_text())
        self.profile = json.loads(PROFILE.read_text())

    def test_only_preparation_changes_and_the_complete_arithmetic_tail_survives(self):
        snapshot = copy.deepcopy(self.plan)
        result = replace(self.plan, self.profile)
        self.assertEqual(self.plan, snapshot)
        old, new = segments(self.plan['trace']), segments(result['trace'])
        self.assertEqual(len(new), len(old) - 4)
        self.assertEqual(new[1:], old[5:])
        target = next(event['src'] for event in new[0] if event.get('addr') == 0xFFF04030)
        self.assertEqual(target, {'slot': 'internal_addr', 'addend': 0})

    def test_uniformly_translated_plan_uses_its_actual_native_input_binding(self):
        moved = translate_plan(self.plan, 65536, 6289920, 6355456)
        optimized = replace(moved, self.profile)
        target = next(event['src'] for event in segments(optimized['trace'])[0] if event.get('addr') == 0xFFF04030)
        self.assertEqual(target, {'slot': 'internal_addr', 'addend': 65536})

    def test_refuses_a_different_arithmetic_profile(self):
        changed = copy.deepcopy(self.profile)
        block = segments(changed['trace'])[1]
        next(event for event in block if event.get('addr') == 0xFFF04010)['words'][16] ^= 1
        with self.assertRaisesRegex(ValueError, 'arithmetic'):
            replace(self.plan, changed)

    def test_refuses_a_different_input_geometry(self):
        changed = copy.deepcopy(self.profile)
        block = segments(changed['trace'])[0]
        next(event for event in block if event.get('addr') == 0xFFF04010)['words'][4] += 0x10000
        with self.assertRaisesRegex(ValueError, 'geometry'):
            replace(self.plan, changed)
