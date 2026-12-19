import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
import rk1828_task_path_static as tps
import rk1828_two_task_isolated as tti

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
REF = os.path.join(ROOT, 'results', '2026-11-25-multicore-fit', 'core2-3op', 'target', 'model.rknn')
FW = '/home/maoyu/rk1828-build/pkg/root_m2/usr/lib/firmware/rknn3_rk1820.img'


def minimal_sm():
    return {
        'command_size': 20, 'internal_size': 30, 'weight_size': 40,
        'compute_graphs': [{
            'inputs': [0], 'outputs': [1, 3],
            'tensors': [
                {'name': 'input', 'connect': 'input', 'category': 1, 'plan_core': 0},
                {'name': 'out0', 'connect': 'out0', 'category': 2, 'plan_core': 0},
                {'name': 'int0', 'connect': '', 'category': 7, 'plan_core': 0},
                {'name': 'out1', 'connect': 'out1', 'category': 2, 'plan_core': 1},
                {'name': 'int1', 'connect': '', 'category': 7, 'plan_core': 1},
            ],
            'tasks': [
                {'id': 0, 'name': 'task_sub_0_segment_0', 'plan_core': 0,
                 'inputs': [0], 'outputs': [1], 'internals': [2],
                 'commands': [[0, 10]], 'memory_info': {'weight': 10, 'internal': 10}},
                {'id': 0, 'name': 'task_sub_1_segment_0', 'plan_core': 1,
                 'inputs': [0], 'outputs': [3], 'internals': [4],
                 'commands': [[0, 10]], 'memory_info': {'weight': 30, 'internal': 20}},
            ],
        }],
    }


class ValidatorTest(unittest.TestCase):
    def test_valid(self):
        tti._validate_two_task(minimal_sm())

    def test_duplicate_internal_name_rejected(self):
        sm = minimal_sm()
        sm['compute_graphs'][0]['tensors'][4]['name'] = 'int0'
        with self.assertRaises(AssertionError):
            tti._validate_two_task(sm)

    def test_internal_wrong_core_rejected(self):
        sm = minimal_sm()
        sm['compute_graphs'][0]['tensors'][4]['plan_core'] = 0
        with self.assertRaises(AssertionError):
            tti._validate_two_task(sm)

    def test_nonzero_task_id_rejected(self):
        sm = minimal_sm()
        sm['compute_graphs'][0]['tasks'][1]['id'] = 1
        with self.assertRaises(AssertionError):
            tti._validate_two_task(sm)


@unittest.skipUnless(os.path.exists(REF) and os.path.exists(FW), 'reference/firmware absent')
class CandidateAuditTest(unittest.TestCase):
    def test_r5_static_checks(self):
        model = os.path.join(ROOT, 'results', '2026-11-27-task-path-r5', 'binding-probe-r5.rknn')
        if not os.path.exists(model):
            self.skipTest('r5 candidate absent')
        rec = tps.audit(model, REF, FW)
        self.assertTrue(all(v for v in rec['checks'].values() if isinstance(v, bool)), rec['checks'])
        self.assertEqual(rec['model_sha256'], '66449e5b64474898ef19741608f49179669b942de3b6c078a0fc4d04145d07d1')

    def test_old_candidate_flags_known_defects(self):
        model = os.path.join(ROOT, 'results', '2026-11-25-task-binding', 'binding-probe-r3.rknn')
        if not os.path.exists(model):
            self.skipTest('old candidate absent')
        rec = tps.audit(model, REF, FW)
        self.assertFalse(rec['checks']['task_ids_match_compute_graph'])
        self.assertFalse(rec['checks']['internal_tensors_unique'])
        self.assertFalse(rec['checks']['internal_plan_core_matches_task'])


if __name__ == '__main__':
    unittest.main()
