import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'tools'))
import rk1828_accept_run as runner


class AcceptancePaths(unittest.TestCase):
    def test_relative_workdir_passes_readable_absolute_input_to_runner(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            values = np.ones((1, 2, 3), dtype=np.float32)
            np.save(root / 'input.npy', values)

            def execute(command, **arguments):
                input_path = Path(command[4])
                self.assertTrue(input_path.is_absolute())
                self.assertTrue(input_path.is_file())
                target = Path(arguments['cwd'])
                self.assertTrue(target.is_absolute())
                np.save(target / 'rt_output0.npy', np.load(input_path))
                arguments['stdout'].write(b'Loop 1 output[0] baseline checksum: 0x123\nrun 1.0 ms\n')
                return SimpleNamespace(returncode=0)

            with patch.object(runner.ob, 'health_check', return_value={'ok': True}), \
                    patch.object(runner.subprocess, 'run', side_effect=execute):
                record = runner.accept(str(root / 'model.rknn'), str(root / 'weight'),
                                       [str(root / 'input.npy')], os.path.relpath(root / 'run'), 3,
                                       reference=str(root / 'input.npy'))
            self.assertTrue(record['pass'])
            self.assertTrue(record['identical'])
