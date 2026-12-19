from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rk1828_command_scan as scan
import rk1828_emulate as emu
import rk1828_emit_minconv as emitter

CODE = 0x1000
SCRATCH = 0x30000
OUTPUT = 0x3330000


def build(count, **options):
    trace = {"header": {"exec_params_sub": 0x70},
             "trace": [{"kind": "poll", "addr": 0x7d0} for _ in range(count)]}
    kick_before_polls = options.pop('kick_before_polls', None)
    if kick_before_polls is not None:
        trace['trace'] = []
        for index in range(count):
            if index in kick_before_polls:
                trace['trace'].append({'kind': 'w', 'addr': 0xfff00808, 'value': 24})
            trace['trace'].append({'kind': 'poll', 'addr': 0x7d0})
    assembly, _, _, _ = emitter.build(trace, CODE, scratch_sub=SCRATCH,
                                       diagnose=True, shared_diagnose=True, **options)
    return emitter.assemble(assembly, CODE)


class SharedDiagnosticPollTests(unittest.TestCase):
    def test_legacy_diagnostic_refuses_to_overflow_six_slots(self):
        trace = {"header": {"exec_params_sub": 0x70},
                 "trace": [{"kind": "poll", "addr": 0x7d0}] * 7}
        with self.assertRaisesRegex(SystemExit, "six record slots"):
            emitter.build(trace, CODE, scratch_sub=SCRATCH, diagnose=True)

    def run_program(self, count, samples, initial_output=None, **options):
        program = build(count, **options)
        with tempfile.TemporaryDirectory() as directory:
            instructions, _ = scan.parse_llvm(scan.disassemble_llvm(program, CODE, directory))
        image = bytearray(0x40000)
        image[CODE:CODE + len(program)] = program
        struct.pack_into("<I", image, SCRATCH - 4, 0x12345678)
        struct.pack_into("<I", image, SCRATCH + 112, 0x87654321)
        machine = emu.Emu(bytes(image), CODE, 100000, {row["pc"]: row for row in instructions})
        machine.dev.update({0x74: 0, 0x78: 0x1110000, 0x80: 0x4440000,
                            0xf8: 0x2220000, 0x100: OUTPUT})
        output = bytearray(initial_output if initial_output is not None else bytes(112))
        machine.mem_segments = [(OUTPUT, output)]
        machine.csr_done_seq = samples
        for _ in range(100000):
            previous = machine.pc
            self.assertTrue(machine.step(), machine.status)
            if previous == machine.pc:
                break
        else:
            self.fail("shared diagnostic poll did not terminate")
        self.assertEqual(struct.unpack_from("<I", machine.mem, SCRATCH - 4)[0], 0x12345678)
        self.assertEqual(struct.unpack_from("<I", machine.mem, SCRATCH + 112)[0], 0x87654321)
        return machine, struct.unpack("<28I", output)

    def test_twenty_four_polls_retain_only_last_six_without_overflow(self):
        samples = [0] + [0x10000000 + index for index in range(1, 24)]
        machine, words = self.run_program(24, samples)
        self.assertEqual(machine.polls, 24)
        self.assertEqual(words[:3], (24, 4, 24))
        self.assertEqual(list(words[16:22]), samples[18:24])
        self.assertEqual(words[22:28], (1,) * 6)

    def test_busy_limit_delivers_stage_without_submitting_later_segments(self):
        with mock.patch.object(emitter, "POLL_LIMIT", 4):
            machine, words = self.run_program(24, [0, 0x80000000])
        self.assertEqual(machine.polls, 5)
        self.assertEqual(words[:3], (2, 2, 2))
        self.assertEqual(words[13], 0x80000000)
        self.assertEqual(words[23], 4)

    def test_code_growth_is_one_call_per_additional_poll(self):
        self.assertEqual(len(build(192)) - len(build(24)), (192 - 24) * 4)

    def test_runtime_stop_after_poll(self):
        machine, words = self.run_program(24, [0], stop_after_poll=3)
        self.assertEqual(machine.polls, 3)
        self.assertEqual(words[2], 3)

    def test_confirmation_writes_are_owned_once_by_the_shared_poll(self):
        machine, words = self.run_program(24, [0, 0x80000100], branch_too=True)
        confirmations = [(event["addr"], event["value"]) for event in machine.trace
                         if event["kind"] == "w" and event["addr"] in (0xfff00040, 0xfff00804)]
        self.assertEqual(confirmations, [(0xfff00040, 0x7fffff), (0xfff00804, 1)] * 23)
        self.assertEqual(words[:3], (24, 4, 24))

    def test_preserve_output_does_not_overwrite_completed_numeric_data(self):
        machine, words = self.run_program(24, [0, 0x80000100],
                                          preserve_output=True, initial_output=bytes([0x55]) * 112)
        self.assertEqual(words, (0x55555555,) * 28)
        self.assertEqual(struct.unpack_from("<I", machine.mem, SCRATCH + 4)[0], 4)
        self.assertEqual(struct.unpack_from("<I", machine.mem, SCRATCH + 8)[0], 24)

    def test_preserve_output_still_delivers_diagnostic_on_abort(self):
        with mock.patch.object(emitter, "POLL_LIMIT", 4):
            _, words = self.run_program(24, [0, 0x80000000], preserve_output=True)
        self.assertEqual(words[:3], (2, 2, 2))
        self.assertEqual(words[14], emitter.SCR_MARK)

    def test_preserve_output_refuses_truncated_execution(self):
        with self.assertRaisesRegex(SystemExit, "requires complete"):
            build(24, preserve_output=True, stop_after_poll=3)

    def test_completion_rechecks_add_reads_without_acknowledgements(self):
        for rechecks in (0, 1, 2):
            machine, words = self.run_program(4, [0, 0x80000100], branch_too=True,
                                              completion_rechecks=rechecks)
            self.assertEqual(machine.polls, 4 + 3 * rechecks)
            confirmations = [(event['addr'], event['value']) for event in machine.trace
                             if event['kind'] == 'w' and event['addr'] in (0xfff00040, 0xfff00804)]
            self.assertEqual(confirmations, [(0xfff00040, 0x7fffff), (0xfff00804, 1)] * 3)
            self.assertEqual(words[:3], (4, 4, 4))

    def test_completion_recheck_busy_is_bounded_and_stops_later_polls(self):
        with mock.patch.object(emitter, 'POLL_LIMIT', 4):
            machine, words = self.run_program(4, [0, 0x80000100, 0x80000000],
                                              completion_rechecks=1)
        self.assertEqual(machine.polls, 6)
        self.assertEqual(words[:3], (2, 2, 2))
        self.assertEqual(words[13], 0x80000000)

    def test_completion_rechecks_reject_invalid_counts_and_poll_modes(self):
        for count in (-1, 3, True):
            with self.assertRaisesRegex(SystemExit, 'must be 0, 1 or 2'):
                build(4, completion_rechecks=count)
        trace = {'trace': [], 'header': {'exec_params_sub': 0x70}}
        with self.assertRaisesRegex(SystemExit, 'require shared diagnostic'):
            emitter.build(trace, CODE, completion_rechecks=1)

    def test_post_submit_zero_waits_for_nonzero_status_without_extra_ack(self):
        machine, words = self.run_program(4, [0, 0, 0, 0x80000100], branch_too=True,
                                          require_post_submit_status=True)
        self.assertEqual(machine.polls, 6)
        self.assertEqual(words[:3], (4, 4, 4))
        self.assertEqual(words[22:26], (0, 3, 1, 1))
        confirmations = [event for event in machine.trace if event['kind'] == 'w'
                         and event['addr'] in (0xfff00040, 0xfff00804)]
        self.assertEqual(len(confirmations), 6)

    def test_post_submit_zero_timeout_is_bounded_and_never_submits_later_stages(self):
        with mock.patch.object(emitter, 'POLL_LIMIT', 4):
            machine, words = self.run_program(4, [0], require_post_submit_status=True)
        self.assertEqual(machine.polls, 5)
        self.assertEqual(words[:3], (2, 2, 2))
        self.assertEqual(words[23], 4)

    def test_post_submit_status_requires_shared_diagnostic_mode(self):
        trace = {'trace': [], 'header': {'exec_params_sub': 0x70}}
        with self.assertRaisesRegex(SystemExit, 'requires shared diagnostic'):
            emitter.build(trace, CODE, require_post_submit_status=True)

    def test_submission_owned_status_distinguishes_idle_fence_from_new_work(self):
        machine, words = self.run_program(4, [0, 0, 0x80000100, 0, 0, 0x80000200],
                                          kick_before_polls=[1, 3], branch_too=True,
                                          require_submission_status=True)
        self.assertEqual(machine.polls, 6)
        self.assertEqual(words[:3], (4, 4, 4))
        self.assertEqual(words[22:26], (0, 2, 0, 2))
        confirmations = [event for event in machine.trace if event['kind'] == 'w'
                         and event['addr'] in (0xfff00040, 0xfff00804)]
        self.assertEqual(len(confirmations), 4)

    def test_submission_owned_status_handles_busy_and_keeps_exact_iteration_counts(self):
        machine, words = self.run_program(4, [0, 0x80000000, 0x80000100, 0, 0x80000200],
                                          kick_before_polls=[1, 3], require_submission_status=True)
        self.assertEqual(machine.polls, 5)
        self.assertEqual(words[:3], (4, 4, 4))
        self.assertEqual(words[22:26], (0, 2, 0, 1))

    def test_submission_owned_zero_timeout_stops_before_later_kick(self):
        with mock.patch.object(emitter, 'POLL_LIMIT', 4):
            machine, words = self.run_program(4, [0], kick_before_polls=[1, 3],
                                              require_submission_status=True)
        self.assertEqual(machine.polls, 5)
        self.assertEqual(words[:3], (2, 2, 2))
        self.assertEqual(words[23], 4)
        kicks = [event for event in machine.trace if event['kind'] == 'w' and event['addr'] == 0xfff00808]
        self.assertEqual(len(kicks), 1)

    def test_poll_owners_rejects_unobserved_or_unfinished_submissions(self):
        kick = {'kind': 'w', 'addr': 0xfff00808, 'value': 24}
        for events in ([kick], [kick, kick, {'kind': 'poll', 'addr': 0x7d0}]):
            with self.assertRaises(SystemExit):
                emitter.poll_owners({'trace': events})

    def test_submission_status_rejects_incompatible_poll_contracts(self):
        for options in ({'require_post_submit_status': True}, {'completion_rechecks': 1}):
            with self.assertRaisesRegex(SystemExit, 'requires exclusive shared'):
                build(4, require_submission_status=True, **options)


if __name__ == "__main__":
    unittest.main()
