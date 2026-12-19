import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'tools'))


class DeviceLockTest(unittest.TestCase):
    def test_lock_path_is_the_repository_device_lock(self):
        from rk1828_devlock import LOCK_PATH, ROOT as repo_root
        self.assertEqual(LOCK_PATH.name, '.rk1828-device.lock')
        self.assertEqual(LOCK_PATH, repo_root / '.rk1828-device.lock')

    def test_sequential_acquisition_works(self):
        from rk1828_devlock import device_lock
        with device_lock(timeout_s=5):
            pass
        with device_lock(timeout_s=5):
            pass


if __name__ == '__main__':
    unittest.main()
