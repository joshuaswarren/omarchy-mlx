"""Tests for profile_analyze.py: delayed-record phase attribution.

Stdlib unittest only. The fixtures replicate the real MLX_OMARCHY_GPU_PROFILE
event contract (gpu_profiler.h): {"k":"meta"|"d"|"s"|"j"} NDJSON plus the
markers file written by scripts/profile_generate.py. Dispatch ("k":"d")
records are emitted late - at join or ring-slot reuse - so the fixtures put
them in flushed order, NOT submission order: a correct analyzer must
attribute by the submission id d["s"] against the submit record's host time,
never by file order.
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "profile_analyze.py"

MARKERS = [
    {"t": 1000, "p": "load_start"},
    {"t": 2000, "p": "load_done"},
    {"t": 3000, "p": "prefill_start"},
    {"t": 9000, "p": "prefill_done"},
    {"t": 9500, "p": "decode_start"},
    {"t": 12000, "p": "tok"},
    {"t": 20000, "p": "tok"},
    {"t": 25000, "p": "decode_done"},
]

# Flushed order: decode submission 3 first, prefill submission 1 last.
# Host submit times decide windows: s1@3500=prefill, s2@11000=decode,
# s3@15000=decode; s4@2500 falls between load_done and prefill_start
# (submit outside named phases); s99 has no submit record at all. The
# two unknowables must stay distinct.
PROFILE = [
    {"k": "meta", "device": "llvmpipe", "period_ns": 33.333,
     "valid_bits": 64, "pool": 65536, "label": "t", "host_t0": 100,
     "wheel": "0.32.4.dev1+diag.testsha", "tag": "diag.testsha"},
    {"k": "kn", "names": ["K0", "K1", "K2", "K3", "K4",
                          "KernelFive", "K6", "KernelSeven"]},
    {"k": "d", "s": 3, "e": 7, "op": 0, "n": 1, "gx": 1, "gy": 1, "gz": 1,
     "h": 120, "t0": 5200, "t1": 8200, "b": [[1, 0, 256]]},
    {"k": "d", "s": 2, "e": 7, "op": 0, "n": 1, "gx": 1, "gy": 1, "gz": 1,
     "h": 100, "t0": 4200, "t1": 5200, "b": [[1, 0, 256]]},
    {"k": "d", "s": 1, "e": 5, "op": 0, "n": 1, "gx": 32, "gy": 1, "gz": 1,
     "h": 150, "t0": 3500, "t1": 4200, "b": [[1, 0, 256]]},
    {"k": "d", "s": 4, "e": 5, "op": 0, "n": 1, "gx": 1, "gy": 1, "gz": 1,
     "h": 10, "t0": 300, "t1": 400, "b": []},
    {"k": "d", "s": 99, "e": 5, "op": 0, "n": 1, "gx": 1, "gy": 1, "gz": 1,
     "h": 10, "t0": 100, "t1": 200, "b": []},
    {"k": "s", "s": 1, "dur": 800, "t": 3500},
    {"k": "s", "s": 2, "dur": 300, "t": 11000},
    {"k": "s", "s": 3, "dur": 300, "t": 15000},
    {"k": "s", "s": 4, "dur": 50, "t": 2500},
    {"k": "j", "s": 1, "wait": 500, "inval": 100, "t": 8000},
    {"k": "j", "s": 3, "wait": 900, "inval": 100, "t": 21000},
    {"k": "end", "t": 30000, "dispatches": 5, "dropped": 0,
     "submissions": 4, "joins": 2},
]


def write_fixture(dirpath, records, markers=None):
    profile = Path(dirpath) / "profile.jsonl"
    profile.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    markers_path = None
    if markers is not None:
        markers_path = Path(dirpath) / "markers.jsonl"
        markers_path.write_text(
            "\n".join(json.dumps(m) for m in markers) + "\n",
            encoding="utf-8")
    return profile, markers_path


def run_analyzer(profile, markers_path=None, extra=None):
    cmd = [sys.executable, str(SCRIPT), str(profile)]
    if markers_path:
        cmd += ["--markers", str(markers_path)]
    if extra:
        cmd += extra
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60)


class AttributionTests(unittest.TestCase):
    def test_phases_follow_submission_not_file_order(self):
        with tempfile.TemporaryDirectory() as td:
            profile, markers_path = write_fixture(td, PROFILE, MARKERS)
            r = run_analyzer(profile, markers_path)
        self.assertEqual(r.returncode, 0, r.stderr)
        # Submission 1's dispatch record appears LAST in the file, but its
        # submit time lands in prefill: attribution must say prefill.
        self.assertIn("prefill: dispatches=1", r.stdout)
        self.assertIn("decode: dispatches=2", r.stdout)
        # Two DISTINCT unknowables, never conflated:
        self.assertIn("unknown (no matching submit record): dispatches=1",
                      r.stdout)
        self.assertIn("unknown (submit outside named phases): dispatches=1",
                      r.stdout)
        # Host-marker windows are labeled as windows, not semantic phases.
        self.assertIn("per host-marker window", r.stdout)
        self.assertIn("windows are NOT", r.stdout)

    def test_no_zero_fabrication_for_unknown_dispatch(self):
        with tempfile.TemporaryDirectory() as td:
            profile, markers_path = write_fixture(td, PROFILE, MARKERS)
            r = run_analyzer(profile, markers_path)
        # Both unknown dispatches carry real GPU time (100 ticks each);
        # neither may vanish into a named phase or a zero.
        unknown_rows = [ln for ln in r.stdout.splitlines()
                        if "unknown (" in ln and "dispatches=1" in ln]
        self.assertEqual(len(unknown_rows), 2)
        for ln in unknown_rows:
            self.assertNotIn("gpu_busy=0.000ms", ln)
            self.assertNotIn("gpu_busy=0ns", ln)

    def test_submit_before_the_first_marker_is_outside_named_phases(self):
        # A harness that marks only prefill and decode (warm-up first): submission 4
        # at t=2500 precedes prefill_start, so no named phase owns it.
        with tempfile.TemporaryDirectory() as td:
            profile, markers_path = write_fixture(td, PROFILE, MARKERS[2:])
            r = run_analyzer(profile, markers_path)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("prefill: dispatches=1", r.stdout)
        self.assertIn("unknown (submit outside named phases): dispatches=1",
                      r.stdout)

    def test_decode_rates_use_interval_denominator(self):
        with tempfile.TemporaryDirectory() as td:
            profile, markers_path = write_fixture(td, PROFILE, MARKERS)
            r = run_analyzer(profile, markers_path)
        # 2 tok markers = 1 inter-token interval; the yield count must
        # not be the denominator (39879/64 vs /63 class of error).
        self.assertIn("dispatches/decode-interval: 2.0 "
                      "(2 over 1 inter-token intervals", r.stdout)
        self.assertIn("submissions/decode-interval: 2.0 (2 over 1 intervals)",
                      r.stdout)
        self.assertNotIn("decode-token", r.stdout)

    def test_dependency_proxy_labeled_as_proxy_only(self):
        with tempfile.TemporaryDirectory() as td:
            profile, markers_path = write_fixture(td, PROFILE, MARKERS)
            r = run_analyzer(profile, markers_path)
        # Disjoint compute bindings say nothing about transfer/fill/alias
        # dependencies or which barriers are removable.
        self.assertNotIn("barrier-free", r.stdout)
        self.assertIn("compute-binding", r.stdout)
        self.assertIn("not a barrier-correctness bound", r.stdout)

    def test_kn_record_names_kernels(self):
        with tempfile.TemporaryDirectory() as td:
            profile, markers_path = write_fixture(td, PROFILE, MARKERS)
            r = run_analyzer(profile, markers_path)
        # The kn record names enum 7/5 at record time; no compute.h needed.
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("KernelSeven", r.stdout)
        self.assertIn("KernelFive", r.stdout)
        self.assertIn("wheel=0.32.4.dev1+diag.testsha", r.stdout)

    def test_no_names_source_exits_2(self):
        legacy = [r for r in PROFILE if r.get("k") != "kn"]
        with tempfile.TemporaryDirectory() as td:
            profile, markers_path = write_fixture(td, legacy, MARKERS)
            r = run_analyzer(profile, markers_path)
        self.assertEqual(r.returncode, 2)
        self.assertIn("no kn record", r.stderr)

    def test_legacy_compute_h_maps_names(self):
        header = (
            "enum class ComputeKernel : uint16_t {\n"
            "  Zero,\n  One,\n  Two,\n  Three,\n  Four,\n"
            "  HeaderFive,\n  Six,\n  HeaderSeven,\n  Count,\n};\n")
        legacy = [r for r in PROFILE if r.get("k") != "kn"]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "compute.h"
            path.write_text(header, encoding="utf-8")
            profile, markers_path = write_fixture(td, legacy, MARKERS)
            r = run_analyzer(profile, markers_path,
                             ["--compute-h", str(path)])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("HeaderSeven", r.stdout)

    def test_malformed_kn_exits_2(self):
        bad = PROFILE[:1] + [{"k": "kn", "names": "notalist"}] + PROFILE[2:]
        with tempfile.TemporaryDirectory() as td:
            profile, _ = write_fixture(td, bad)
            r = run_analyzer(profile)
        self.assertEqual(r.returncode, 2)
        self.assertIn("malformed kn record", r.stderr)

    def test_expect_wheel_refuses_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            profile, _ = write_fixture(td, PROFILE)
            r = run_analyzer(profile, extra=[
                "--expect-wheel", "0.32.4.dev1+diag.other"])
        self.assertEqual(r.returncode, 3)
        self.assertIn("wheel mismatch", r.stderr)

    def test_expect_tag_match_passes(self):
        with tempfile.TemporaryDirectory() as td:
            profile, markers_path = write_fixture(td, PROFILE, MARKERS)
            r = run_analyzer(profile, markers_path,
                             ["--expect-tag", "diag.testsha"])
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_enum_parse_keeps_enumerators_with_trailing_comments(self):
        # A retired enumerator keeps its id (append-only) and is written
        # `Name, // retired ...`; dropping it shifts every later name by one.
        header = (
            "enum class ComputeKernel : uint16_t {\n"
            "  Alpha,\n"
            "  Retired, // retired: no shader; the id stays\n"
            "  // a comment line\n"
            "  Gamma,\n"
            "  Count,\n"
            "};\n")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "compute.h"
            path.write_text(header, encoding="utf-8")
            spec = importlib.util.spec_from_file_location("profile_analyze", SCRIPT)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            names = module.parse_kernel_names(str(path))
        self.assertEqual(names, ["Alpha", "Retired", "Gamma", "Count"])


class MalformedInputTests(unittest.TestCase):
    def test_malformed_json_line_exits_2_with_line_number(self):
        with tempfile.TemporaryDirectory() as td:
            profile, _ = write_fixture(td, PROFILE[:3])
            with open(profile, "a", encoding="utf-8") as fh:
                fh.write("{not json}\n")
            r = run_analyzer(profile)
        self.assertEqual(r.returncode, 2)
        self.assertIn("malformed profile line 4", r.stderr)

    def test_missing_meta_exits_1(self):
        with tempfile.TemporaryDirectory() as td:
            profile, _ = write_fixture(td, PROFILE[1:])
            r = run_analyzer(profile)
        self.assertEqual(r.returncode, 1)
        self.assertIn("no meta line", r.stderr)

    def test_meta_without_period_ns_exits_2(self):
        bad = [{"k": "meta", "device": "llvmpipe", "valid_bits": 64}]
        with tempfile.TemporaryDirectory() as td:
            profile, _ = write_fixture(td, bad)
            r = run_analyzer(profile)
        self.assertEqual(r.returncode, 2)
        self.assertIn("period_ns", r.stderr)

    def test_missing_file_fails_nonzero(self):
        r = run_analyzer(Path("/nonexistent/profile.jsonl"))
        self.assertNotEqual(r.returncode, 0)

    def test_dispatches_on_empty_submission_exit_2(self):
        # Real M2 capture shape: submission 6 closed the buffer, then an
        # empty submit 7 (close=0) took the slot and the flush tagged the
        # buffer's dispatch with 7.
        bad = PROFILE[:1] + [
            {"k": "d", "s": 7, "e": 5, "op": 0, "n": 1, "gx": 1, "gy": 1,
             "gz": 1, "h": 10, "t0": 300, "t1": 400, "b": []},
            {"k": "q", "s": 6, "close": 900, "queue_t0": 910,
             "queue_t1": 950},
            {"k": "s", "s": 6, "dur": 50, "t": 960},
            {"k": "q", "s": 7, "close": 0, "queue_t0": 980,
             "queue_t1": 990},
            {"k": "s", "s": 7, "dur": 20, "t": 995},
        ]
        with tempfile.TemporaryDirectory() as td:
            profile, _ = write_fixture(td, bad)
            r = run_analyzer(profile)
        self.assertEqual(r.returncode, 2)
        self.assertIn("submission 7 closed no command buffer", r.stderr)

    def test_empty_submission_without_dispatches_is_valid(self):
        ok = PROFILE + [
            {"k": "q", "s": 3, "close": 14000, "queue_t0": 14100,
             "queue_t1": 14900},
            {"k": "q", "s": 5, "close": 0, "queue_t0": 16000,
             "queue_t1": 16100},
            {"k": "s", "s": 5, "dur": 20, "t": 16200},
        ]
        with tempfile.TemporaryDirectory() as td:
            profile, _ = write_fixture(td, ok)
            r = run_analyzer(profile)
        self.assertEqual(r.returncode, 0, r.stderr)


    def test_dispatch_records_with_bad_fields_exit_2_not_traceback(self):
        # d["s"], d["e"], d["t0"], d["h"] and d["b"] were all bare subscripts:
        # missing or wrong-typed fields died on KeyError/TypeError/IndexError.
        for rec in (
            {"k": "d", "e": 5},                        # no s
            {"k": "d", "s": 1},                        # no e
            {"k": "d", "s": [1], "e": 5},              # unhashable s
            {"k": "d", "s": 1, "e": 5, "t0": 300},     # t0 without t1
            {"k": "d", "s": 1, "e": 5, "t0": "300", "t1": 400},
            {"k": "d", "s": 1, "e": 5, "h": "late"},
            {"k": "d", "s": 1, "e": 5, "bar": "1"},
            {"k": "d", "s": 1, "e": 5, "b": [1]},      # binding not a list
            {"k": "d", "s": 1, "e": 5, "b": [[1], []]},  # empty binding entry
        ):
            with self.subTest(rec=rec):
                with tempfile.TemporaryDirectory() as td:
                    profile, _ = write_fixture(td, [PROFILE[0], rec])
                    r = run_analyzer(profile)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn("malformed profile line 2", r.stderr)

    def test_submit_join_and_queue_fields_are_checked(self):
        for rec in (
            {"k": "s", "s": 1},                  # no t
            {"k": "s", "t": 3500},               # no s
            {"k": "s", "s": 1, "t": "3500"},
            {"k": "s", "s": 1, "t": 3500, "dur": "800"},
            {"k": "j", "wait": 500},             # no t
            {"k": "j", "t": 8000, "wait": "500"},
            {"k": "q", "s": [1], "close": 0},    # unhashable s
        ):
            with self.subTest(rec=rec):
                with tempfile.TemporaryDirectory() as td:
                    profile, _ = write_fixture(td, [PROFILE[0], rec])
                    r = run_analyzer(profile)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn("malformed profile line 2", r.stderr)

    def test_meta_field_types_are_checked(self):
        # A float valid_bits reached 1 << valid_bits (TypeError), a negative
        # one a negative-shift ValueError, and NaN period_ns silently
        # poisoned every duration - all were accepted before.
        for meta in (
            {"k": "meta", "device": "x", "period_ns": 33.3,
             "valid_bits": 32.0},
            {"k": "meta", "device": "x", "period_ns": 33.3,
             "valid_bits": -4},
            {"k": "meta", "device": "x", "period_ns": float("nan"),
             "valid_bits": 64},
            {"k": "meta", "device": 9, "period_ns": 33.3,
             "valid_bits": 64},
        ):
            with self.subTest(meta=meta):
                with tempfile.TemporaryDirectory() as td:
                    profile, _ = write_fixture(td, [meta])
                    r = run_analyzer(profile)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn("malformed meta", r.stderr)

    def test_meta_without_device_still_runs_as_unknown(self):
        meta = {k: v for k, v in PROFILE[0].items() if k != "device"}
        with tempfile.TemporaryDirectory() as td:
            profile, _ = write_fixture(td, [meta] + PROFILE[1:])
            r = run_analyzer(profile)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("device=unknown", r.stdout)

    def test_non_object_lines_exit_2(self):
        for payload in ("[1, 2]", '"text"', "42"):
            with self.subTest(payload=payload):
                with tempfile.TemporaryDirectory() as td:
                    profile, _ = write_fixture(td, PROFILE[:1])
                    with open(profile, "a", encoding="utf-8") as fh:
                        fh.write(payload + "\n")
                    r = run_analyzer(profile)
                self.assertEqual(r.returncode, 2)
                self.assertIn("not a JSON object", r.stderr)

    def test_malformed_markers_lines_exit_2(self):
        # The markers file had no validation at all: bad JSON was a
        # traceback, and missing/wrong-typed t or p died in phase_of_host.
        for marker_line in (
            "{not json}", "[1, 2]",
            '{"p": "tok"}', '{"t": 1000}', '{"t": "1000", "p": "tok"}',
            '{"t": 1000, "p": 5}',
        ):
            with self.subTest(marker_line=marker_line):
                with tempfile.TemporaryDirectory() as td:
                    profile, markers_path = write_fixture(td, PROFILE,
                                                          MARKERS)
                    with open(markers_path, "w", encoding="utf-8") as fh:
                        fh.write(marker_line + "\n")
                    r = run_analyzer(profile, markers_path)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn("malformed markers line 1", r.stderr)

    def test_end_barriers_must_be_a_pair(self):
        # end_rec["barriers_skipped"] died on KeyError when only the
        # emitted count was written.
        for end in ({"k": "end", "t": 30000, "barriers": 3},
                    {"k": "end", "t": 30000, "barriers": "3",
                     "barriers_skipped": 1}):
            with self.subTest(end=end):
                with tempfile.TemporaryDirectory() as td:
                    profile, _ = write_fixture(td, PROFILE + [end])
                    r = run_analyzer(profile)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn("malformed profile line", r.stderr)


class CalibrationRecordTests(unittest.TestCase):
    def test_cal_floor_reported(self):
        rec = PROFILE + [
            {"k": "cal", "floor_ns": 152000, "samples": 32, "warmup": 2},
        ]
        with tempfile.TemporaryDirectory() as td:
            profile, _ = write_fixture(td, rec)
            r = run_analyzer(profile)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("calibrated floor=152000ns", r.stdout)
        self.assertIn("32 lone-submit samples", r.stdout)

    def test_cal_gpu_epoch_tolerated_when_present(self):
        rec = PROFILE + [
            {"k": "cal", "floor_ns": 90000, "samples": 32,
             "gpu_epoch": [1234567, 7654321]},
        ]
        with tempfile.TemporaryDirectory() as td:
            profile, _ = write_fixture(td, rec)
            r = run_analyzer(profile)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("gpu_epoch=[1234567, 7654321]", r.stdout)

    def test_cal_missing_floor_exits_2(self):
        rec = PROFILE + [{"k": "cal", "samples": 32}]
        with tempfile.TemporaryDirectory() as td:
            profile, _ = write_fixture(td, rec)
            r = run_analyzer(profile)
        self.assertEqual(r.returncode, 2)
        self.assertIn("malformed cal record", r.stderr)

    def test_cal_non_numeric_samples_exits_2(self):
        rec = PROFILE + [
            {"k": "cal", "floor_ns": 90000, "samples": "thirty-two"},
        ]
        with tempfile.TemporaryDirectory() as td:
            profile, _ = write_fixture(td, rec)
            r = run_analyzer(profile)
        self.assertEqual(r.returncode, 2)
        self.assertIn("malformed cal record", r.stderr)

    def test_cal_non_finite_values_exit_2_not_traceback(self):
        # isinstance(nan, float) is True, so the old check let NaN/Inf
        # through to int(floor), which raises ValueError.
        for bad in (float("nan"), float("inf"), float("-inf")):
            for field in ("floor_ns", "samples"):
                cal = {"k": "cal", "floor_ns": 90000, "samples": 32}
                cal[field] = bad
                with self.subTest(field=field, bad=bad):
                    with tempfile.TemporaryDirectory() as td:
                        profile, _ = write_fixture(td, PROFILE + [cal])
                        r = run_analyzer(profile)
                    self.assertEqual(r.returncode, 2, r.stderr)
                    self.assertIn("malformed cal record", r.stderr)
                    self.assertNotIn("Traceback", r.stderr)

    def test_non_utf8_files_exit_2_not_traceback(self):
        # A file truncated mid-write can be invalid UTF-8; iterating the
        # text stream used to die on UnicodeDecodeError.
        for use_markers in (False, True):
            with self.subTest(markers=use_markers):
                with tempfile.TemporaryDirectory() as td:
                    bad = Path(td) / "bad.jsonl"
                    bad.write_bytes(b'{"k":"meta"}\n\xff\xfe\n')
                    if use_markers:
                        profile, _ = write_fixture(td, PROFILE)
                        r = run_analyzer(profile, markers_path=bad)
                    else:
                        r = run_analyzer(bad)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn("UTF-8", r.stderr)
                self.assertNotIn("Traceback", r.stderr)

    def test_u64_overflow_fields_exit_2_not_traceback(self):
        # Producer integer fields are %u/PRIu64. A >u64 value survived the
        # is_int check and crashed the float math later (OverflowError:
        # int too large to convert to float).
        big = 10 ** 400
        cases = (
            {"k": "d", "s": 1, "e": 5, "h": big},
            {"k": "d", "s": 1, "e": 5, "bar": big},
            {"k": "d", "s": 1, "e": 5, "t0": big, "t1": big},
            {"k": "j", "s": 1, "t": 8000, "wait": big},
            {"k": "j", "s": 1, "t": 8000, "inval": big},
            {"k": "s", "s": 1, "t": 3500, "dur": big},
            {"k": "meta", "device": "x", "period_ns": big,
             "valid_bits": 64},
        )
        for rec in cases:
            with self.subTest(rec=rec):
                with tempfile.TemporaryDirectory() as td:
                    records = [rec] if rec["k"] == "meta" else [
                        PROFILE[0], rec]
                    profile, _ = write_fixture(td, records)
                    r = run_analyzer(profile)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertNotIn("Traceback", r.stderr)


class HoneykrispDt1Tests(unittest.TestCase):
    def test_apple_device_auto_uses_dt1_within_submit(self):
        rec = [
            {"k": "meta", "device": "Apple M1 Max (G13C C0)",
             "period_ns": 1.0, "valid_bits": 64, "pool": 65536,
             "label": "hk", "host_t0": 0},
            {"k": "kn", "names": ["kernel_0", "kernel_1", "kernel_2"]},
            {"k": "d", "s": 1, "e": 0, "op": 0, "n": 1, "gx": 1, "gy": 1,
             "gz": 1, "h": 10, "t0": 1000000, "t1": 1010000, "b": []},
            {"k": "d", "s": 1, "e": 1, "op": 4, "n": 1, "gx": 1, "gy": 1,
             "gz": 1, "h": 10, "t0": 3010000, "t1": 3030000, "b": []},
            {"k": "d", "s": 2, "e": 0, "op": 0, "n": 1, "gx": 1, "gy": 1,
             "gz": 1, "h": 10, "t0": 9000000, "t1": 9020000, "b": []},
            {"k": "s", "s": 1, "dur": 100, "t": 1000},
            {"k": "s", "s": 2, "dur": 100, "t": 2000},
            {"k": "end", "t": 3000, "dispatches": 3, "dropped": 0,
             "submissions": 2, "joins": 0},
        ]
        with tempfile.TemporaryDirectory() as td:
            profile, _ = write_fixture(td, rec)
            r = run_analyzer(profile)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("timing=dt1", r.stdout)
        # Heavy kernel_1 gets dt1 = 3030000 - 1010000 = 2.020ms, not 20us.
        self.assertIn("kernel_1                   n=1      total=2.020ms", r.stdout)
        # First kernel_0 gets 10us (submit 1) + 20us (submit 2 reset) = 30.0us.
        self.assertIn("kernel_0                   n=2      total=30.0us", r.stdout)
        # Intra-submit raw interval is labeled as included in dt1 busy, not double-counted as gap.
        self.assertIn("raw intra-submission timestamp intervals (included in dt1 busy):", r.stdout)
        self.assertNotIn("gaps intra-submission:", r.stdout)

    def test_dt1_counter_wrap_and_untimed_dispatch_break(self):
        # 8-bit wrap: (240,245) -> (4,8) at 1 us/tick => 5 us + 19 us = 24 us.
        wrap_rec = [
            {"k": "meta", "device": "Apple M1 Max (G13C C0)",
             "period_ns": 1000.0, "valid_bits": 8, "pool": 65536,
             "label": "wrap", "host_t0": 0},
            {"k": "kn", "names": ["kernel_0", "kernel_1", "kernel_2"]},
            {"k": "d", "s": 1, "e": 0, "op": 0, "n": 1, "gx": 1, "gy": 1,
             "gz": 1, "h": 10, "t0": 240, "t1": 245, "b": []},
            {"k": "d", "s": 1, "e": 1, "op": 0, "n": 1, "gx": 1, "gy": 1,
             "gz": 1, "h": 10, "t0": 4, "t1": 8, "b": []},
            {"k": "s", "s": 1, "dur": 100, "t": 1000},
            {"k": "end", "t": 2000, "dispatches": 2, "dropped": 0,
             "submissions": 1, "joins": 0},
        ]
        # Untimed dispatch between (100,105) and (125,130) breaks dt1 chain:
        # kernel_2 gets t1-t0 = 5 us, not 25 us.
        gap_rec = [
            {"k": "meta", "device": "Apple M1 Max (G13C C0)",
             "period_ns": 1000.0, "valid_bits": 64, "pool": 65536,
             "label": "gap", "host_t0": 0},
            {"k": "kn", "names": ["kernel_0", "kernel_1", "kernel_2"]},
            {"k": "d", "s": 1, "e": 0, "op": 0, "n": 1, "gx": 1, "gy": 1,
             "gz": 1, "h": 10, "t0": 100, "t1": 105, "b": []},
            {"k": "d", "s": 1, "e": 1, "op": 0, "n": 1, "gx": 1, "gy": 1,
             "gz": 1, "h": 10, "b": []},
            {"k": "d", "s": 1, "e": 2, "op": 0, "n": 1, "gx": 1, "gy": 1,
             "gz": 1, "h": 10, "t0": 125, "t1": 130, "b": []},
            {"k": "s", "s": 1, "dur": 100, "t": 1000},
            {"k": "end", "t": 2000, "dispatches": 3, "dropped": 0,
             "submissions": 1, "joins": 0},
        ]
        with tempfile.TemporaryDirectory() as td:
            p1, _ = write_fixture(td, wrap_rec)
            r1 = run_analyzer(p1)
            p2, _ = write_fixture(td, gap_rec)
            r2 = run_analyzer(p2)
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertIn("busy 24.0us / span 24.0us", r1.stdout)
        self.assertIn("kernel_1                   n=1      total=19.0us", r1.stdout)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("kernel_2                   n=1      total=5.0us", r2.stdout)
        self.assertIn("gaps intra-submission: n=1 total=20.0us", r2.stdout)

    def test_split_submit_counter_wrap_preserves_inter_submit_gap(self):
        # 8-bit wrap split across s=1 (240,245) then s=2 (4,8) at 1 us/tick:
        # s1=5us, s2=4us, inter-submit gap = (260 - 245) = +15.0us (not -24us).
        rec = [
            {"k": "meta", "device": "Apple M1 Max (G13C C0)",
             "period_ns": 1000.0, "valid_bits": 8, "pool": 65536,
             "label": "split-wrap", "host_t0": 0},
            {"k": "kn", "names": ["kernel_0", "kernel_1", "kernel_2"]},
            {"k": "d", "s": 1, "e": 0, "op": 0, "n": 1, "gx": 1, "gy": 1,
             "gz": 1, "h": 10, "t0": 240, "t1": 245, "b": []},
            {"k": "d", "s": 2, "e": 1, "op": 0, "n": 1, "gx": 1, "gy": 1,
             "gz": 1, "h": 10, "t0": 4, "t1": 8, "b": []},
            {"k": "s", "s": 1, "dur": 100, "t": 1000},
            {"k": "s", "s": 2, "dur": 100, "t": 2000},
            {"k": "end", "t": 3000, "dispatches": 2, "dropped": 0,
             "submissions": 2, "joins": 0},
        ]
        with tempfile.TemporaryDirectory() as td:
            profile, _ = write_fixture(td, rec)
            r = run_analyzer(profile)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("busy 9.0us / span 24.0us", r.stdout)
        self.assertIn("gaps inter-submission: n=1 total=15.0us", r.stdout)

    def test_missing_middle_submit_record_keeps_submission_id_order(self):
        # Missing s-record for s=2 between s=1 and s=3 must keep [1, 2, 3]
        # timeline order on both Apple and non-Apple devices (180ns total gap,
        # 2/2 disjoint pairs).
        for device in ("Apple M1 Max (G13C C0)", "NVIDIA GeForce RTX 5060 Ti"):
            rec = [
                {"k": "meta", "device": device, "period_ns": 1.0,
                 "valid_bits": 64, "pool": 65536, "label": "mid", "host_t0": 0},
                {"k": "kn", "names": ["kernel_0", "kernel_1", "kernel_2"]},
                {"k": "d", "s": 1, "e": 0, "op": 0, "n": 1, "gx": 1, "gy": 1,
                 "gz": 1, "h": 10, "t0": 100, "t1": 110, "b": [[1, 0, 64]]},
                {"k": "d", "s": 2, "e": 1, "op": 0, "n": 1, "gx": 1, "gy": 1,
                 "gz": 1, "h": 10, "t0": 200, "t1": 210, "b": [[2, 0, 64]]},
                {"k": "d", "s": 3, "e": 2, "op": 0, "n": 1, "gx": 1, "gy": 1,
                 "gz": 1, "h": 10, "t0": 300, "t1": 310, "b": [[1, 0, 64]]},
                {"k": "s", "s": 1, "dur": 10, "t": 1000},
                {"k": "s", "s": 3, "dur": 10, "t": 3000},
                {"k": "end", "t": 4000, "dispatches": 3, "dropped": 0,
                 "submissions": 2, "joins": 0},
            ]
            with tempfile.TemporaryDirectory() as td:
                profile, _ = write_fixture(td, rec)
                r = run_analyzer(profile)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("gaps inter-submission: n=2 total=180ns", r.stdout)
            self.assertIn("dependency proxy [all]: 2/2 consecutive pairs fully disjoint", r.stdout)


class OptionalHostCostTests(unittest.TestCase):
    def test_uninstrumented_joins_report_not_measured_not_zero(self):
        # joins without wait/inval fields must read "not measured", never a
        # fabricated 0ns total (w71 CHANGES on 5a781b8)
        rec = [dict(r) for r in PROFILE if r["k"] != "j"]
        rec.insert(-1, {"k": "j", "s": 1, "t": 8000})
        rec.insert(-1, {"k": "j", "s": 3, "t": 21000})
        with tempfile.TemporaryDirectory() as td:
            profile, markers_path = write_fixture(td, rec, MARKERS)
            r = run_analyzer(profile, markers_path)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("join_wait_total=not measured", r.stdout)
        self.assertIn("join wait per decode-interval: not measured", r.stdout)
        self.assertNotIn("join_wait_total=0ns", r.stdout)
        self.assertNotIn("join wait per decode-interval: 0ns", r.stdout)


if __name__ == "__main__":
    unittest.main()
