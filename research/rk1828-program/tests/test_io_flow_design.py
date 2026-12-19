import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class OutputTransferBounds(unittest.TestCase):
    def test_cli_emits_matching_source_and_destination_tail_extents(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            plan = {'header': {}, 'trace': [{'kind': 'w', 'addr': 0xFFF00808, 'value': 24},
                                            {'kind': 'poll', 'addr': 2000}]}
            descriptor = {'rule': '0x40802211', 'tail': 't', 'R': 1, 'S': 65536}
            rdma = [0] * 28
            rdma[6] = 65535
            rules = {'runs': [{'at': index, 'groups': [[0xFFF04010, descriptor],
                                                        [0xFFF05020, {'rule': 'rdma', 'sig': 'r'}]]}
                              for index in (0, 187)],
                     'rdma_table': {'r': rdma}, 'templates': {'t': {'lane1': 0xF8000000, 'tail': [0] * 20}}}
            (target / 'plan.json').write_text(json.dumps(plan))
            (target / 'rules.json').write_text(json.dumps(rules))
            process = subprocess.run([sys.executable, str(ROOT / 'tools/rk1828_io_flow_design.py'),
                                      '--plan', str(target / 'plan.json'), '--rules', str(target / 'rules.json'),
                                      '--out', str(target / 'out.json')], capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            trace = json.loads((target / 'out.json').read_text())['trace']
            destination = [event['words'] for event in trace if event['kind'] == 'v' and event['addr'] == 0xFFF04010]
            source = [event['words'] for event in trace if event['kind'] == 'v' and event['addr'] == 0xFFF05020]
            pointers = [event['src']['addend'] for event in trace if event.get('src', {}).get('slot') == 'io_addr1']
            counts = [(words[5] & 0xFFFF) + 1 for words in destination]
            self.assertEqual(counts, [65536, 65536, 30208])
            self.assertEqual([words[6] + 1 for words in source], counts)
            self.assertEqual(pointers[-1] + counts[-1] * 2, 280 * 576 * 2)


if __name__ == '__main__':
    unittest.main()
