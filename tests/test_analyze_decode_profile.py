import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class DecodeProfileRefusalTests(unittest.TestCase):
    def test_a_period_ns_a_float_cannot_hold_is_named_not_a_traceback(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            header = root / "compute.h"
            header.write_text(
                "enum class ComputeKernel : uint16_t {\n"
                "  MatmulVecBF16,\n"
                "};\n",
                encoding="utf-8",
            )
            windows = root / "windows.jsonl"
            windows.write_text('{"prompt":true,"start_monotonic":0}\n', encoding="utf-8")
            profile = root / "profile.jsonl"
            profile.write_text(
                '{"k":"meta","period_ns":' + "9" * 400 + ',"valid_bits":64}\n',
                encoding="utf-8",
            )
            result = subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools/analyze_decode_profile.py"),
                 "--profile", str(profile), "--windows", str(windows),
                 "--compute-h", str(header)],
                capture_output=True, text=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("period_ns must be a finite number", result.stderr)
        self.assertNotIn("OverflowError", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_a_bool_period_ns_is_refused_not_counted_as_one(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            header = root / "compute.h"
            header.write_text(
                "enum class ComputeKernel : uint16_t {\n"
                "  MatmulVecBF16,\n"
                "};\n",
                encoding="utf-8",
            )
            windows = root / "windows.jsonl"
            windows.write_text('{"prompt":true,"start_monotonic":0}\n', encoding="utf-8")
            profile = root / "profile.jsonl"
            profile.write_text(
                '{"k":"meta","period_ns":true,"valid_bits":64}\n', encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools/analyze_decode_profile.py"),
                 "--profile", str(profile), "--windows", str(windows),
                 "--compute-h", str(header)],
                capture_output=True, text=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("got True", result.stderr)


class DecodeProfileEnumTests(unittest.TestCase):
    def test_cli_maps_commented_explicit_enum_and_next_implicit_id(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            header = root / "compute.h"
            header.write_text(
                "enum class Other { Wrong, };\n"
                "enum class ComputeKernel : uint16_t {\n"
                "  Before,\n"
                "  Commented, // retained id with {braces}\n"
                "  Explicit = 2, // fixed id\n"
                "  After,\n"
                "  Count,\n"
                "};\n",
                encoding="utf-8",
            )
            windows = root / "windows.jsonl"
            windows.write_text(
                '{"prompt":true,"start_monotonic":0}\n'
                + "".join(f'{{"t1":{i * 10}}}\n' for i in range(1, 10)),
                encoding="utf-8",
            )
            profile = root / "profile.jsonl"
            profile.write_text(
                '{"k":"meta","period_ns":1,"valid_bits":64}\n'
                '{"k":"s","s":1,"t":40}\n'
                '{"k":"d","s":1,"e":3,"n":1,"op":"op","t0":1,"t1":2}\n',
                encoding="utf-8",
            )
            result = subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools/analyze_decode_profile.py"),
                 "--profile", str(profile), "--windows", str(windows),
                 "--compute-h", str(header)],
                check=True, capture_output=True, text=True,
            )
        output = json.loads(result.stdout)
        self.assertEqual(output["top_kernels_by_count"], [["After|n=1|op=op", 1, 0.0]])
        self.assertEqual(output["timing_mode"], "t1-t0")

    def test_apple_honeykrisp_uses_dt1_within_submit_and_resets_across_submits(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            header = root / "compute.h"
            header.write_text(
                "enum class ComputeKernel : uint16_t {\n"
                "  First,\n"
                "  Heavy,\n"
                "  Count,\n"
                "};\n",
                encoding="utf-8",
            )
            windows = root / "windows.jsonl"
            windows.write_text(
                '{"prompt":true,"start_monotonic":0}\n'
                + "".join(f'{{"t1":{i * 10000000}}}\n' for i in range(1, 10)),
                encoding="utf-8",
            )
            profile = root / "profile.jsonl"
            # On Honeykrisp, Heavy's real GPU time (2.0 ms = 2_000_000 ns) sits in
            # t0[1] - t1[0]; t1[1] - t0[1] is only 20 us. Next submit resets prev_t1.
            profile.write_text(
                '{"k":"meta","device":"Apple M1 Max (G13C C0)","period_ns":1.0,"valid_bits":64}\n'
                '{"k":"s","s":1,"t":45000000}\n'
                '{"k":"d","s":1,"e":0,"n":1,"op":0,"t0":1000000,"t1":1010000}\n'
                '{"k":"d","s":1,"e":1,"n":1,"op":4,"t0":3010000,"t1":3030000}\n'
                '{"k":"s","s":2,"t":55000000}\n'
                '{"k":"d","s":2,"e":0,"n":1,"op":0,"t0":9000000,"t1":9020000}\n',
                encoding="utf-8",
            )
            result = subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools/analyze_decode_profile.py"),
                 "--profile", str(profile), "--windows", str(windows),
                 "--compute-h", str(header)],
                check=True, capture_output=True, text=True,
            )
        output = json.loads(result.stdout)
        self.assertEqual(output["timing_mode"], "dt1")
        by_key = {k: ms for k, ms, _ in output["top_kernels_by_gpu_ms"]}
        self.assertAlmostEqual(by_key["Heavy|n=1|op=4"], 2.02, places=3)
        # Submit 1 First = 0.01 ms, Submit 2 First = 0.02 ms (reset across submit boundary)
        self.assertAlmostEqual(by_key["First|n=1|op=0"], 0.03, places=3)

    def test_dt1_counter_wrap_and_untimed_dispatch_break(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            header = root / "compute.h"
            header.write_text(
                "enum class ComputeKernel : uint16_t {\n"
                "  First,\n"
                "  Wrapped,\n"
                "  AfterGap,\n"
                "  Count,\n"
                "};\n",
                encoding="utf-8",
            )
            windows = root / "windows.jsonl"
            windows.write_text(
                '{"prompt":true,"start_monotonic":0}\n'
                + "".join(f'{{"t1":{i * 10000000}}}\n' for i in range(1, 10)),
                encoding="utf-8",
            )
            # Submit 1: 8-bit counter wraps (240,245) -> (4,8) at 1 us/tick:
            # First = 5 us, Wrapped = (8 - 245) mod 256 = 19 us -> total 24 us.
            # Submit 2: untimed dispatch between (100,105) and (125,130) breaks
            # the chain -> AfterGap gets t1-t0 = 5 us (not 25 us).
            profile = root / "profile.jsonl"
            profile.write_text(
                '{"k":"meta","device":"Apple M1 Max (G13C C0)","period_ns":1000.0,"valid_bits":8}\n'
                '{"k":"s","s":1,"t":45000000}\n'
                '{"k":"d","s":1,"e":0,"n":1,"op":0,"t0":240,"t1":245}\n'
                '{"k":"d","s":1,"e":1,"n":1,"op":0,"t0":4,"t1":8}\n'
                '{"k":"s","s":2,"t":55000000}\n'
                '{"k":"d","s":2,"e":0,"n":1,"op":0,"t0":100,"t1":105}\n'
                '{"k":"d","s":2,"e":0,"n":1,"op":0}\n'
                '{"k":"d","s":2,"e":2,"n":1,"op":0,"t0":125,"t1":130}\n',
                encoding="utf-8",
            )
            result = subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools/analyze_decode_profile.py"),
                 "--profile", str(profile), "--windows", str(windows),
                 "--compute-h", str(header)],
                check=True, capture_output=True, text=True,
            )
        output = json.loads(result.stdout)
        by_key = {k: ms for k, ms, _ in output["top_kernels_by_gpu_ms"]}
        self.assertAlmostEqual(by_key["Wrapped|n=1|op=0"], 0.019, places=6)
        self.assertAlmostEqual(by_key["AfterGap|n=1|op=0"], 0.005, places=6)
        self.assertAlmostEqual(output["steady"]["gpu_ms_total"], 0.034, places=6)

    def test_plain_mode_preserves_monotone_interval_above_half_valid_bits(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            header = root / "compute.h"
            header.write_text(
                "enum class ComputeKernel : uint16_t {\n"
                "  Long,\n"
                "  Count,\n"
                "};\n",
                encoding="utf-8",
            )
            windows = root / "windows.jsonl"
            windows.write_text(
                '{"prompt":true,"start_monotonic":0}\n'
                + "".join(f'{{"t1":{i * 10000000}}}\n' for i in range(1, 10)),
                encoding="utf-8",
            )
            # 36-bit NVIDIA counter, non-wrapping interval of 40_000_000_000 ns
            # (> 2^35 half-range) must stay 40_000 ms in plain t1-t0 mode.
            profile = root / "profile.jsonl"
            profile.write_text(
                '{"k":"meta","device":"NVIDIA GeForce RTX 5060 Ti","period_ns":1.0,"valid_bits":36}\n'
                '{"k":"s","s":1,"t":45000000}\n'
                '{"k":"d","s":1,"e":0,"n":1,"op":0,"t0":100,"t1":40000000100}\n',
                encoding="utf-8",
            )
            result = subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools/analyze_decode_profile.py"),
                 "--profile", str(profile), "--windows", str(windows),
                 "--compute-h", str(header)],
                check=True, capture_output=True, text=True,
            )
        output = json.loads(result.stdout)
        self.assertEqual(output["timing_mode"], "t1-t0")
        self.assertAlmostEqual(output["steady"]["gpu_ms_total"], 40000.0, places=3)

    def test_negative_bool_and_nonint_enum_ids_fall_back_not_wrap(self):
        # e=-1 must not resolve to names[-1] ("Count") and silently credit
        # the last kernel; e=true and a string id must not alias names[1]
        # or crash either — every invalid id takes the e<id> fallback.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            header = root / "compute.h"
            header.write_text(
                "enum class ComputeKernel : uint16_t {\n"
                "  First,\n"
                "  Last,\n"
                "  Count,\n"
                "};\n",
                encoding="utf-8",
            )
            windows = root / "windows.jsonl"
            windows.write_text(
                '{"prompt":true,"start_monotonic":0}\n'
                + "".join(f'{{"t1":{i * 10000000}}}\n' for i in range(1, 10)),
                encoding="utf-8",
            )
            profile = root / "profile.jsonl"
            profile.write_text(
                '{"k":"meta","period_ns":1.0,"valid_bits":64}\n'
                '{"k":"s","s":1,"t":45000000}\n'
                '{"k":"d","s":1,"e":0,"n":1,"op":0,"t0":100,"t1":200}\n'
                '{"k":"d","s":1,"e":-1,"n":1,"op":0,"t0":300,"t1":400}\n'
                '{"k":"d","s":1,"e":true,"n":1,"op":0,"t0":500,"t1":600}\n'
                '{"k":"d","s":1,"e":"2","n":1,"op":0,"t0":700,"t1":800}\n',
                encoding="utf-8",
            )
            result = subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools/analyze_decode_profile.py"),
                 "--profile", str(profile), "--windows", str(windows),
                 "--compute-h", str(header)],
                check=True, capture_output=True, text=True,
            )
        output = json.loads(result.stdout)
        keys = {k for k, _, _ in output["top_kernels_by_count"]}
        self.assertIn("First|n=1|op=0", keys)
        self.assertIn("e-1|n=1|op=0", keys)
        self.assertIn("eTrue|n=1|op=0", keys)
        self.assertIn("e2|n=1|op=0", keys)
        self.assertNotIn("Last|n=1|op=0", keys)
        self.assertNotIn("Count|n=1|op=0", keys)


class DecodeProfileWeightBandwidthTests(unittest.TestCase):
    def test_weight_kernel_gbs_from_binding_ranges_and_model_coverage(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            header = root / "compute.h"
            header.write_text(
                "enum class ComputeKernel : uint16_t {\n"
                "  MatmulVecBF16,\n"
                "  SoftmaxF16,\n"
                "  Count,\n"
                "};\n",
                encoding="utf-8",
            )
            windows = root / "windows.jsonl"
            windows.write_text(
                '{"prompt":true,"start_monotonic":0}\n'
                + "".join(f'{{"t1":{i * 10000000}}}\n' for i in range(1, 10)),
                encoding="utf-8",
            )
            # Matmul dispatch: 8 MiB weight binding beside a 4 KiB activation
            # binding -> weight bytes = max range = 8388608 over 20000 ns
            # -> 419.4 GB/s. Softmax carries no weight attribution.
            profile = root / "profile.jsonl"
            profile.write_text(
                '{"k":"meta","device":"NVIDIA GeForce RTX 5060 Ti","period_ns":1.0,"valid_bits":36}\n'
                '{"k":"s","s":1,"t":45000000}\n'
                '{"k":"d","s":1,"e":0,"n":1,"op":0,"t0":100,"t1":20100,'
                '"b":[[7,0,8388608],[9,0,4096]]}\n'
                '{"k":"d","s":1,"e":1,"n":1,"op":0,"t0":30000,"t1":31000,'
                '"b":[[9,0,4096]]}\n',
                encoding="utf-8",
            )
            result = subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools/analyze_decode_profile.py"),
                 "--profile", str(profile), "--windows", str(windows),
                 "--compute-h", str(header), "--model-bytes", "8388608"],
                check=True, capture_output=True, text=True,
            )
        output = json.loads(result.stdout)
        wb = output["weight_bandwidth"]
        self.assertEqual(wb["model_bytes"], 8388608)
        self.assertEqual(wb["weight_bytes_total"], 8388608)
        # 5 steady tokens -> 1677721.6 B/tok -> coverage 0.2 of model_bytes.
        self.assertAlmostEqual(wb["weight_bytes_per_token"], 1677721.6, places=1)
        self.assertAlmostEqual(wb["model_coverage"], 0.2, places=4)
        self.assertEqual(len(wb["per_kernel"]), 1)
        row = wb["per_kernel"][0]
        self.assertEqual(row["kernel"], "MatmulVecBF16")
        self.assertEqual(row["dispatches"], 1)
        self.assertEqual(row["weight_bytes"], 8388608)
        self.assertAlmostEqual(row["weight_GB_s"], 419.4, places=1)
        # R81: per-kernel GB/s given the model's weight bytes. The kernel
        # owns the whole weight stream (share 1.0), so its model-scaled
        # stream is model_bytes per token (8388608) over its per-token GPU
        # time (20000 ns / 5 steady tokens = 4000 ns) -> 2097.2 GB/s.
        self.assertAlmostEqual(row["model_GB_s"], 2097.2, places=1)
        self.assertIn("GB/s", result.stderr)
        self.assertIn("GB/s@model", result.stderr)

    def test_profile_without_bindings_reports_zero_weight_stream(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            header = root / "compute.h"
            header.write_text(
                "enum class ComputeKernel : uint16_t {\n"
                "  MatmulVecBF16,\n"
                "  Count,\n"
                "};\n",
                encoding="utf-8",
            )
            windows = root / "windows.jsonl"
            windows.write_text(
                '{"prompt":true,"start_monotonic":0}\n'
                + "".join(f'{{"t1":{i * 10000000}}}\n' for i in range(1, 10)),
                encoding="utf-8",
            )
            # Old profiles carry no b field: kernel counts as weight work but
            # reports 0 bytes, never crashes.
            profile = root / "profile.jsonl"
            profile.write_text(
                '{"k":"meta","device":"NVIDIA GeForce RTX 5060 Ti","period_ns":1.0,"valid_bits":36}\n'
                '{"k":"s","s":1,"t":45000000}\n'
                '{"k":"d","s":1,"e":0,"n":1,"op":0,"t0":100,"t1":20100}\n',
                encoding="utf-8",
            )
            result = subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools/analyze_decode_profile.py"),
                 "--profile", str(profile), "--windows", str(windows),
                 "--compute-h", str(header)],
                check=True, capture_output=True, text=True,
            )
        output = json.loads(result.stdout)
        wb = output["weight_bandwidth"]
        self.assertIsNone(wb["model_bytes"])
        self.assertIsNone(wb["model_coverage"])
        self.assertEqual(wb["weight_bytes_total"], 0)
        self.assertEqual(wb["per_kernel"][0]["weight_GB_s"], 0.0)


class DecodeProfileDegenerateInputs(unittest.TestCase):
    """The windows driver file must be guarded like the profile stream:
    a blank or non-JSON line, a missing meta record, or a one-token run
    must not crash the analyzer."""

    def _write(self, root, windows, profile=None):
        (root / "compute.h").write_text(
            "enum class ComputeKernel : uint16_t {\n"
            "  First,\n"
            "  Count,\n"
            "};\n",
            encoding="utf-8",
        )
        (root / "windows.jsonl").write_text(windows, encoding="utf-8")
        (root / "profile.jsonl").write_text(
            profile or '{"k":"meta","period_ns":1,"valid_bits":64}\n',
            encoding="utf-8",
        )
        return [
            sys.executable, str(REPO_ROOT / "tools/analyze_decode_profile.py"),
            "--profile", str(root / "profile.jsonl"),
            "--windows", str(root / "windows.jsonl"),
            "--compute-h", str(root / "compute.h"),
        ]

    def test_missing_meta_refuses_with_message(self):
        with tempfile.TemporaryDirectory() as td:
            argv = self._write(Path(td), '{"t1":100}\n')
            result = subprocess.run(argv, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no meta record", result.stderr)
        self.assertNotIn("TypeError", result.stderr + result.stdout)

    def test_one_token_window_reports_without_crash(self):
        # steady = rows[1:] is empty: medians must degrade to 0, not
        # statistics.StatisticsError on an empty sequence.
        with tempfile.TemporaryDirectory() as td:
            argv = self._write(
                Path(td),
                '{"prompt":true,"start_monotonic":0}\n{"t1":100}\n',
            )
            result = subprocess.run(argv, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        out = json.loads(result.stdout)
        self.assertEqual(out["tokens"], 1)
        self.assertEqual(out["steady_tokens"], 0)
        self.assertEqual(out["steady"]["tok_s_from_wall"], 0)

    def test_blank_and_malformed_windows_lines_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            argv = self._write(
                Path(td),
                '{"prompt":true,"start_monotonic":0}\n'
                "\n"
                "not-json\n"
                "5\n"
                '{"t1":100}\n{"t1":200}\n',
            )
            result = subprocess.run(argv, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["tokens"], 2)

    def test_window_record_without_t1_skipped(self):
        with tempfile.TemporaryDirectory() as td:
            argv = self._write(
                Path(td),
                '{"prompt":true,"start_monotonic":0}\n'
                '{"note":"no timestamp"}\n'
                '{"t1":100}\n',
            )
            result = subprocess.run(argv, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["tokens"], 1)


class DecodeProfileNonFiniteInputs(unittest.TestCase):
    """A corrupt period_ns / --model-bytes must refuse, not emit nan or inf
    into the receipt as if measured."""

    @staticmethod
    def _run(profile_meta, extra_args=()):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            header = root / "compute.h"
            header.write_text(
                "enum class ComputeKernel : uint16_t {\n"
                "  MatmulVecBF16,\n"
                "};\n",
                encoding="utf-8",
            )
            windows = root / "windows.jsonl"
            windows.write_text(
                '{"prompt":true,"start_monotonic":0}\n'
                + "".join(f'{{"t1":{i * 10000000}}}\n' for i in range(1, 10)),
                encoding="utf-8",
            )
            profile = root / "profile.jsonl"
            profile.write_text(
                f'{{"k":"meta","device":"Apple M4","period_ns":{profile_meta},"valid_bits":36}}\n'
                '{"k":"s","s":1,"t":45000000}\n'
                '{"k":"d","s":1,"e":0,"n":1,"op":0,"t0":100,"t1":20100,'
                '"b":[[7,0,8388608]]}\n',
                encoding="utf-8",
            )
            return subprocess.run(
                [sys.executable, str(REPO_ROOT / "tools/analyze_decode_profile.py"),
                 "--profile", str(profile), "--windows", str(windows),
                 "--compute-h", str(header), *extra_args],
                check=False, capture_output=True, text=True,
            )

    def test_nan_and_inf_period_refuse(self):
        for literal in ("NaN", "Infinity", "-Infinity"):
            result = self._run(literal)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("period_ns must be a finite number > 0", result.stderr)

    def test_zero_and_negative_period_refuse(self):
        for literal in ("0", "-1.0"):
            result = self._run(literal)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("period_ns must be a finite number > 0", result.stderr)

    def test_model_bytes_non_finite_and_negative_refuse(self):
        for literal in ("inf", "nan", "1" + "0" * 400, "-5"):
            result = self._run(1.0, ("--model-bytes", literal))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("--model-bytes must be a finite number >= 0", result.stderr)

    def test_valid_inputs_still_pass(self):
        result = self._run(1.0, ("--model-bytes", "8388608"))
        self.assertEqual(result.returncode, 0)
        output = json.loads(result.stdout)
        self.assertEqual(output["weight_bandwidth"]["model_bytes"], 8388608)


if __name__ == "__main__":
    unittest.main()
