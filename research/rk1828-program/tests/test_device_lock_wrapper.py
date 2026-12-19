import contextlib
import errno
import io
from pathlib import Path
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import rk1828_device_lock as wrapper


class DeviceLockWrapperTests(unittest.TestCase):
    def test_permission_denied_never_launches_the_device_command(self):
        with mock.patch.object(sys, 'argv', ['device-lock', '--purpose', 'test', '--', 'device-command']), \
                mock.patch.object(wrapper, '_open_lock', side_effect=PermissionError('another uid')), \
                mock.patch.object(wrapper.subprocess, 'call') as command, \
                contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(wrapper.main(), wrapper.BUSY)
            command.assert_not_called()
            self.assertIn('refusing to run without', error.getvalue())

    def test_busy_lock_never_launches_the_device_command(self):
        fake = mock.MagicMock()
        fake.fileno.return_value = 9
        with mock.patch.object(sys, 'argv', ['device-lock', '--', 'device-command']), \
                mock.patch.object(wrapper, '_open_lock', return_value=9), \
                mock.patch.object(wrapper.os, 'fdopen', return_value=fake), \
                mock.patch.object(wrapper.fcntl, 'flock', side_effect=BlockingIOError(errno.EAGAIN, 'busy')), \
                mock.patch.object(wrapper, '_read_holder', return_value='other owner'), \
                mock.patch.object(wrapper.subprocess, 'call') as command, \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(wrapper.main(), wrapper.BUSY)
            command.assert_not_called()

    def test_success_keeps_lock_around_the_command_and_forwards_its_exit(self):
        events = []
        fake = mock.MagicMock()
        fake.fileno.return_value = 9
        with mock.patch.object(sys, 'argv', ['device-lock', '--purpose', 'test', '--', 'device-command']), \
                mock.patch.object(wrapper, '_open_lock', return_value=9), \
                mock.patch.object(wrapper.os, 'fdopen', return_value=fake), \
                mock.patch.object(wrapper.fcntl, 'flock', side_effect=lambda descriptor, operation: events.append(operation)), \
                mock.patch.object(wrapper.subprocess, 'call', side_effect=lambda command: events.append(command) or 7):
            self.assertEqual(wrapper.main(), 7)
        self.assertEqual(events, [wrapper.fcntl.LOCK_EX | wrapper.fcntl.LOCK_NB, ['device-command'], wrapper.fcntl.LOCK_UN])
        fake.close.assert_called_once()
