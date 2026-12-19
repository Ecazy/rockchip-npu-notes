#!/usr/bin/env python3
"""Text-level contract tests for tools/rknn3_generic_runner.cpp.

The runner drives the NPU, so nothing here executes it - not even --dry-run,
which would still link the real librknn3_api. What is pinned instead is what a
green build cannot show: that geometry is queried rather than compiled in, that
--inputs really splits on '#', that a failed run never frees buffers the device
may still own, and that --dry-run contains no rknn3_* call at all.
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tools" / "rknn3_generic_runner.cpp"
LEGACY = ROOT / "tools" / "rknn3_multi_pipeline_runner.cpp"
BUILD = ROOT / "tools" / "build_generic_runner.sh"

# Geometry of the fixed E43 pipeline this runner replaces. A hit means a shape
# or capacity leaked back into a runner that must stay shape-agnostic.
GEOMETRY = [
    (r"\b9216\b", "E43 input capacity 9216 bytes"),
    (r"\b8960\b", "E43 output logical bytes 8960"),
    (r"\b18432\b", "E43 two-stage output capacity 18432"),
    (r"\b20\b", "E43 spatial dim 20"),
    (r"\b14\b", "E43 spatial dim 14"),
    (r"\{\s*1\s*,\s*1\s*,\s*20\s*,", "literal NC1HWC2 input shape {1,1,20,14,16}"),
    (r"16\s*\*\s*stages", "output shape scaled by --stages"),
]


def read(path):
    return path.read_text(encoding="utf-8")


def block(text, start_marker):
    """Source region from start_marker to the closing brace of that block."""
    start = text.index(start_marker)
    end = text.index("\n}\n", start)
    return text[start:end + 3]


def violations(text):
    return [why for pattern, why in GEOMETRY if re.search(pattern, text)]


def split_inputs(arg):
    """Python mirror of the C++ split_inputs contract asserted below."""
    paths, pos = [], 0
    while True:
        end = arg.find("#", pos)
        token = arg[pos:] if end == -1 else arg[pos:end]
        if not token:
            raise ValueError("empty token")
        paths.append(token)
        if end == -1:
            return paths
        pos = end + 1


class GeometryTest(unittest.TestCase):
    def test_source_has_no_hardcoded_geometry(self):
        text = read(SOURCE)
        self.assertEqual(violations(text), [],
                         "hardcoded E43 geometry in the generic runner: %s" % violations(text))

    def test_detector_fires_on_the_legacy_runner(self):
        # Counter-example, so a green result above is not a silent no-op: the
        # legacy runner really does compile in 9216/8960 and the shapes.
        if not LEGACY.exists():
            self.skipTest("legacy runner not present")
        found = violations(read(LEGACY))
        self.assertIn("E43 input capacity 9216 bytes", found)
        self.assertIn("E43 output logical bytes 8960", found)

    def test_geometry_comes_from_queried_attrs(self):
        text = read(SOURCE)
        self.assertRegex(text, r"rknn3_create_mem\(context,\s*attr\.aligned_size,\s*attr\.core_id,")
        for cmd in ("RKNN3_QUERY_IN_OUT_NUM", "RKNN3_QUERY_INPUT_ATTR", "RKNN3_QUERY_OUTPUT_ATTR"):
            self.assertIn(cmd, text)
        # Readback and native.json report the queried extent, not a buffer guess.
        self.assertEqual(len(re.findall(r"write_file\([^;]*aligned_size\)", text)), 2)
        for field in ("dtype", "layout", "shape", "aligned_size", "core_id"):
            self.assertIn('\\"%s\\"' % field, text)


class InputsArgTest(unittest.TestCase):
    def test_inputs_split_on_hash(self):
        text = read(SOURCE)
        region = block(text, "std::vector<std::string> split_inputs(")
        self.assertIn("arg.find('#', pos)", region)
        self.assertIn("pos = end + 1;", region)
        self.assertRegex(region, r"if \(token\.empty\(\)\) throw")
        self.assertRegex(region, r"if \(end == std::string::npos\) break;")

    def test_inputs_split_contract_one_and_two_files(self):
        self.assertEqual(split_inputs("/tmp/a.bin"), ["/tmp/a.bin"])
        self.assertEqual(split_inputs("/tmp/a.bin#/tmp/b.bin"), ["/tmp/a.bin", "/tmp/b.bin"])
        self.assertEqual(len(split_inputs("/tmp/a#/tmp/b#/tmp/c")), 3)
        for bad in ("", "#", "/tmp/a.bin#", "#/tmp/a.bin", "/tmp/a##/tmp/b"):
            with self.assertRaises(ValueError):
                split_inputs(bad)

    def test_oversized_input_is_rejected_not_truncated(self):
        text = read(SOURCE)
        self.assertIn("larger than aligned_size", text)
        self.assertRegex(text, r"if \(data\.size\(\) > aligned\)")


class FailurePathTest(unittest.TestCase):
    def test_failed_run_does_not_free_device_buffers(self):
        text = read(SOURCE)
        catch = block(text, "} catch (...) {")
        self.assertIn("Never infer DMA quiescence", catch)
        guard = catch.index("if (!invoked || run_ok) {")
        self.assertLess(guard, catch.index("rknn3_destroy_mem"))
        for match in re.finditer(r"rknn3_destroy_mem|rknn3_destroy\(", catch):
            self.assertGreater(match.start(), guard,
                               "buffer released outside the run_ok guard: %s" % catch[match.start():][:60])
        # Nothing may be released in the window where the device may be running.
        window = text[text.index("invoked = true;"):text.index("run_ok = true;")]
        self.assertNotIn("destroy", window)
        self.assertNotIn("free(", catch)

    def test_dry_run_issues_no_api_call(self):
        text = read(SOURCE)
        region = block(text, "int print_dry_run(")
        self.assertNotIn("rknn3_", region.replace("rknn3_query(RKNN3_", ""))
        self.assertIn("api_calls=0", region)
        # main must leave through the dry-run branch, never entering run_model
        # (which is where the first API entry point lives).
        main = block(text, "int main(int argc, char** argv) {")
        self.assertLess(main.index("if (opt.dry_run) return print_dry_run"),
                        main.index("return run_model("))
        self.assertNotIn("rknn3_", main.split("if (opt.dry_run) return print_dry_run")[0])


class CliContractTest(unittest.TestCase):
    def test_all_required_options_are_parsed(self):
        text = read(SOURCE)
        for flag in ("--model", "--weight", "--core-mask", "--inputs", "--out-dir",
                     "--stages", "--input-fill", "--dry-run"):
            self.assertIn('"%s"' % flag, text)
        self.assertIn("rknn3_query", text)

    def test_stages_never_sizes_a_buffer(self):
        text = read(SOURCE)
        self.assertIn("stages never size a buffer", text)
        self.assertEqual(re.findall(r"opt\.stages\s*\*", text), [])

    def test_build_script_uses_shared_paths_and_werror(self):
        text = read(BUILD)
        self.assertIn("-Wall -Wextra -Werror", text)
        self.assertIn("RKNN3_API_INCLUDE", text)
        self.assertIn("RKNN3_API_LIB", text)
        self.assertIn("/usr/lib/librknn3_api.so", text)
        self.assertIn("sha256sum", text)


if __name__ == "__main__":
    unittest.main()
