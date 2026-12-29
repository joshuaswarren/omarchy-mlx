"""Tests for bench_memory_bandwidth.py: byte accounting, statistics, refusals.

Stdlib unittest only, no network, no mlx import: the arithmetic and the
refusal paths run without a GPU. The timed loop is driven with the script's
own fake array module and a scripted clock, so the tests decide what GB/s the
loop must report.
"""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import bench_memory_bandwidth as bmb  # noqa: E402

SCRIPT = REPO_ROOT / "scripts" / "bench_memory_bandwidth.py"


class ByteAccountingTests(unittest.TestCase):
    def test_each_op_moves_its_documented_bytes(self):
        n = 1 << 30
        self.assertEqual(bmb.op_bytes("copy", n), 2 * n)
        self.assertEqual(bmb.op_bytes("triad", n), 3 * n)
        self.assertEqual(bmb.op_bytes("read", n), n)
        self.assertEqual(bmb.op_bytes("fill", n), n)

    def test_leg_residency_counts_shared_inputs_once(self):
        n = 1 << 30
        # a and b (2N) shared by every op, plus the widest output (N)
        self.assertEqual(bmb.leg_resident_bytes(["copy", "triad", "read", "fill"], n), 3 * n)
        # no triad: only one input is needed, plus the widest output (N)
        self.assertEqual(bmb.leg_resident_bytes(["copy", "read", "fill"], n), 2 * n)
        self.assertEqual(bmb.leg_resident_bytes(["read"], n), n)

    def test_gigabyte_is_1e9_bytes(self):
        self.assertEqual(bmb.GB, 1_000_000_000)
        self.assertEqual(bmb.gbps(2 * bmb.GB, 2.0), 1.0)


class StatisticsTests(unittest.TestCase):
    def test_median_and_spread(self):
        s = bmb.stats([2.0, 1.0, 3.0, 1.0, 1.0])
        self.assertEqual(s["median_s"], 1.0)
        self.assertEqual((s["min_s"], s["max_s"]), (1.0, 3.0))
        self.assertEqual(s["spread"], 3.0)

    def test_stability_label_uses_the_threshold(self):
        stable = {"spread": 1.25, "check": "ok"}
        unstable = {"spread": 1.2500001, "check": "ok"}
        self.assertEqual(bmb.stability(stable), "stable")
        self.assertEqual(bmb.stability(unstable), "UNSTABLE")

    def test_peak_ignores_bad_rows_and_reports_none_without_good_rows(self):
        rows = [{"op": "copy", "check": "ok", "median_gbs": 400.0},
                {"op": "read", "check": "BAD", "median_gbs": 900.0},
                {"op": "fill", "check": "ok", "median_gbs": 300.0}]
        self.assertEqual(bmb.peak(rows), 400.0)
        self.assertIsNone(bmb.peak([rows[1]]))
        self.assertIsNone(bmb.peak([]))


class SpecTests(unittest.TestCase):
    def test_parser_accepts_a_list_and_strips_blanks(self):
        self.assertEqual(bmb.parse_specs("614, 273"), [614.0, 273.0])
        self.assertEqual(bmb.parse_specs(" 614 "), [614.0])

    def test_parser_rejects_non_numbers_zero_and_empty(self):
        for bad in ("614,abc", "0", "-1", "inf", "", ","):
            with self.assertRaises(ValueError, msg=bad):
                bmb.parse_specs(bad)

    def test_percentage_line_names_every_spec(self):
        self.assertEqual(
            bmb.pct_line(461.0, [614.0, 273.0]),
            "75.08% of 614 GB/s; 168.86% of 273 GB/s")
        self.assertEqual(bmb.pct_line(614.0, [614.0]), "100.00% of 614 GB/s")


class MemoryGuardTests(unittest.TestCase):
    def test_refuses_when_over_the_fraction(self):
        with self.assertRaises(bmb.MemoryRefusal):
            bmb.ensure_memory(3 * bmb.GIB, total=8 * bmb.GIB, max_frac=0.25)

    def test_passes_at_or_under_the_fraction_and_without_a_total(self):
        bmb.ensure_memory(2 * bmb.GIB, total=8 * bmb.GIB, max_frac=0.25)
        bmb.ensure_memory(64 * bmb.GIB, total=0, max_frac=0.25)


class TimedLoopTests(unittest.TestCase):
    """Drive measure_op with the script's fake module and a scripted clock."""

    def setUp(self):
        self.clock = bmb._FakeClock()
        self.mx = bmb._FakeMX(self.clock)
        self.mx.float32 = "float32"
        self.a = self.mx.ones((1000,), "float32")  # 4000 bytes per operand
        self.b = self.mx.ones((1000,), "float32")
        self.ops = bmb.make_ops(self.mx)
        self.checks = bmb.make_checks(self.mx, 1000)

    def test_measured_gbs_is_moved_bytes_over_scripted_time(self):
        # 8000 bytes moved in 2 us is 4.0 GB/s at 1e9 bytes per GB
        self.clock.step["copy"] = 2e-6
        seconds, ok = bmb.measure_op(self.mx, self.clock, self.ops["copy"],
                                     self.checks["copy"], self.a, self.b, 2, 5)
        self.assertTrue(ok)
        self.assertEqual(len(seconds), 5)  # warmup passes are not samples
        self.assertAlmostEqual(bmb.gbps(8000, bmb.stats(seconds)["median_s"]), 4.0)

    def test_warmup_passes_run_but_are_not_timed(self):
        self.clock.step["read"] = 1e-6
        seconds, _ = bmb.measure_op(self.mx, self.clock, self.ops["read"],
                                    self.checks["read"], self.a, self.b, 7, 3)
        self.assertEqual(len(seconds), 3)
        # 7 warmup + 3 timed = 10 evals at 1 us each on the scripted clock
        self.assertAlmostEqual(self.clock.now, 10e-6)

    def test_wrong_output_fails_its_check(self):
        self.clock.step["triad"] = 1e-6
        self.mx.poison = True  # eval() corrupts the triad output
        triad = bmb._fake_triad(self.clock, self.mx)
        _, ok = bmb.measure_op(self.mx, self.clock, triad, self.checks["triad"],
                               self.a, self.b, 0, 5)
        self.assertFalse(ok)

    def test_every_check_accepts_a_correct_output(self):
        triad = bmb._fake_triad(self.clock, self.mx)
        self.ops["triad"] = triad
        for op in ("copy", "triad", "read", "fill"):
            self.clock.step[op] = 1e-6
            _, ok = bmb.measure_op(self.mx, self.clock, self.ops[op],
                                   self.checks[op], self.a, self.b, 0, 1)
            self.assertTrue(ok, op)


class TableTests(unittest.TestCase):
    def test_table_carries_gbs_stability_percent_and_check(self):
        leg = {"device": "gpu", "rows": [{
            "op": "copy", "bytes_per_pass": 2 * bmb.GIB, "median_gbs": 461.2,
            "min_gbs": 459.8, "max_gbs": 462.0, "spread": 1.005, "check": "ok"}]}
        text = bmb.format_table(leg, [614.0])
        self.assertIn("copy", text)
        self.assertIn("461.20", text)
        self.assertIn("stable", text)
        self.assertIn("75.11% of 614 GB/s", text)
        self.assertTrue(text.rstrip().endswith("ok"))

    def test_summary_reports_peak_against_every_spec(self):
        record = {"legs": [{"device": "gpu", "rows": [
            {"op": "copy", "check": "ok", "median_gbs": 461.2},
            {"op": "read", "check": "ok", "median_gbs": 500.0}]}]}
        self.assertEqual(
            bmb.summarize(record, [614.0, 273.0]),
            "peak (gpu): 500.00 GB/s = 81.43% of 614 GB/s; 183.15% of 273 GB/s\n"
            "measured bandwidth: 500.00 GB/s (gpu read); theoretical spec unresolved")

    def test_summary_headline_is_the_peak_against_the_resolved_spec(self):
        record = {"theoretical": {"gbps": 614.0, "chip": "M5 Max", "variant": "40-core GPU",
                                  "selection": "table: gpu cores"},
                  "legs": [{"device": "gpu", "rows": [
                      {"op": "copy", "check": "ok", "median_gbs": 461.2},
                      {"op": "read", "check": "ok", "median_gbs": 500.0},
                      {"op": "fill", "check": "BAD", "median_gbs": 900.0}]}]}
        text = bmb.summarize(record, [614.0])
        self.assertIn("measured bandwidth: 500.00 GB/s (gpu read) = 81.43% of theoretical "
                      "(614 GB/s, M5 Max 40-core GPU; table: gpu cores)", text)
        self.assertNotIn("900", text)


class SpecResolutionTests(unittest.TestCase):
    """The denominator is the running part's published figure, never a guess."""

    def test_chip_from_vulkan_device_name_and_device_tree_model(self):
        self.assertEqual(bmb.chip_name("Apple M5 Max (G17C B1)"), "M5 Max")
        self.assertEqual(
            bmb.chip_name("Apple MacBook Pro (14-inch PROLED XDR, M5 Max, 2026)"), "M5 Max")
        self.assertEqual(bmb.chip_name("Apple M4 (G16G B0)"), "M4")
        self.assertEqual(bmb.chip_name("AMD Radeon Graphics"), None)
        self.assertEqual(bmb.chip_name(None, "", "Apple M2 Pro (G14C B0)"), "M2 Pro")

    def test_m5_max_has_two_parts_and_the_core_count_selects(self):
        self.assertEqual(bmb.spec_for("M5 Max", gpu_cores=40)["gbps"], 614.0)
        self.assertEqual(bmb.spec_for("M5 Max", gpu_cores=32)["gbps"], 460.0)
        self.assertEqual(bmb.spec_for("M5 Max", gpu_cores=40)["selection"], "table: gpu cores")
        self.assertEqual(bmb.spec_for("M5 Max", gpu_cores=48), {
            "gbps": None, "chip": "M5 Max", "variant": None, "gpu_cores": 48,
            "selection": None, "source": bmb.SPEC_SOURCE, "reason": bmb.spec_for(
                "M5 Max", gpu_cores=48)["reason"]})

    def test_memory_configuration_resolves_when_the_core_count_is_not_readable(self):
        # a 128 GB machine reports about 121.9 GiB of MemTotal
        r = bmb.spec_for("M5 Max", gpu_cores=None, memory_bytes=127854240 * 1024)
        self.assertEqual((r["gbps"], r["variant"]), (614.0, "40-core GPU"))
        self.assertEqual(r["selection"], "table: memory configuration (inference)")
        self.assertEqual(
            bmb.spec_for("M5 Max", gpu_cores=None, memory_bytes=36 * bmb.GIB)["gbps"], 460.0)
        self.assertIsNone(bmb.spec_for("M5 Max", gpu_cores=None, memory_bytes=None)["gbps"])

    def test_every_resolved_spec_names_the_source(self):
        for chip, kwargs in (("M5 Max", {"gpu_cores": 40}),
                             ("M5 Max", {"memory_bytes": 127854240 * 1024}),
                             ("M5 Pro", {})):
            r = bmb.spec_for(chip, **kwargs)
            self.assertEqual(r["source"], bmb.SPEC_SOURCE)
            self.assertTrue(r["source"]["url"].startswith("https://www.apple.com/"))
            self.assertIsNone(r["reason"])

    def test_unresolvable_cases_carry_a_reason_and_no_number(self):
        self.assertIn("no spec table entry", bmb.spec_for("M1")["reason"])
        self.assertIn("pass --gpu-cores or --spec-gbs",
                      bmb.spec_for("M5 Max", gpu_cores=None, memory_bytes=None)["reason"])
        self.assertIn("no Apple chip", bmb.spec_for(None)["reason"])

    def test_explicit_spec_overrides_the_table(self):
        specs, theoretical = bmb.resolve_spec("614, 273", None, None, None, None, None)
        self.assertEqual(specs, [614.0, 273.0])
        self.assertEqual(theoretical["selection"], "cli: --spec-gbs")
        self.assertIsNone(theoretical["gbps"])  # two numbers: no single denominator
        specs, theoretical = bmb.resolve_spec("614", None, None, None, None, None)
        self.assertEqual(theoretical["gbps"], 614.0)

    def test_default_resolution_reads_the_runtime_facts(self):
        specs, theoretical = bmb.resolve_spec(
            None, None, "Apple MacBook Pro (14-inch PROLED XDR, M5 Max, 2026)",
            "Apple M5 Max (G17C B1)", "activeComputeUnitCount = 40\n",
            127854240 * 1024)
        self.assertEqual(specs, [614.0])
        self.assertEqual(theoretical["selection"], "table: gpu cores")
        self.assertEqual(theoretical["gpu_cores"], 40)
        # with no core count anywhere, the memory configuration decides and says so
        specs, theoretical = bmb.resolve_spec(
            None, None, "Apple MacBook Pro (14-inch PROLED XDR, M5 Max, 2026)",
            "Apple M5 Max (G17C B1)", None, 127854240 * 1024)
        self.assertEqual(specs, [614.0])
        self.assertIn("inference", theoretical["selection"])

    def test_vulkaninfo_core_count_parse(self):
        self.assertEqual(bmb.gpu_cores_from_vulkaninfo_text(
            "VkPhysicalDeviceShaderCoreProperties2AMD:\n"
            "\tcomputeUnitsPerShaderArray = 5\n\tactiveComputeUnitCount = 40\n"), 40)
        self.assertIsNone(bmb.gpu_cores_from_vulkaninfo_text("no such field"))
        self.assertIsNone(bmb.gpu_cores_from_vulkaninfo_text(None))

    def test_percentage_line_without_a_spec_says_so(self):
        self.assertEqual(bmb.pct_line(1.0, []), "n/a (no theoretical spec resolved)")


class ReceiptHygieneTests(unittest.TestCase):
    """Provenance, the exact command and redaction travel inside the record."""

    def test_quiescence_verdicts(self):
        self.assertEqual(bmb.quiescence_verdict([0.1, 0.2, 0.2], 18, 0)["verdict"], "quiescent")
        self.assertEqual(bmb.quiescence_verdict([0.1], 18, 1)["verdict"], "busy")
        self.assertEqual(bmb.quiescence_verdict([12.0], 18, 0)["verdict"], "busy")
        self.assertEqual(bmb.quiescence_verdict(None, 18, None)["verdict"], "unknown")

    def test_serving_count_is_a_count_not_a_list(self):
        self.assertIn(type(bmb.serving_process_count()), (int, type(None)))

    def test_redaction_keeps_identity_and_replaces_host_facts(self):
        from collect_common import Redactor
        # a host named after a model word must not touch the chip and device names;
        # the path and address are built here so this file carries no real ones
        home = "/" + "home" + "/alice"
        addr = "203.0.113.7"  # RFC 5737 documentation address
        red = Redactor(hostname="m5", username="alice", home=home)
        dirty = {"uname": {"node": "m5"}, "model": "Apple MacBook Pro (M5 Max, 2026)",
                 "vulkaninfo": {"devices": [{"deviceName": "Apple M5 Max (G17C B1)"}]},
                 "provenance_line": f"harness=abc123 {home}/venv/libmlx.so {addr}",
                 "exact_command": "bench_memory_bandwidth.py --lock /tmp/m5-gpu.lock",
                 "legs": [{"device": "gpu", "rows": [{"op": "read", "median_gbs": 500.0}]}]}
        clean, info = bmb.redact_record(dirty, red)
        text = json.dumps(clean)
        self.assertTrue(info["applied"])
        self.assertTrue(info["counts"])
        self.assertNotIn("alice", text)
        self.assertIn("[host]", text)
        self.assertIn("[home]", text)
        self.assertNotIn(addr, text)
        self.assertEqual(clean["model"], "Apple MacBook Pro (M5 Max, 2026)")
        self.assertEqual(clean["vulkaninfo"]["devices"][0]["deviceName"], "Apple M5 Max (G17C B1)")
        self.assertEqual(clean["legs"][0]["rows"][0]["median_gbs"], 500.0)

    def test_redaction_absence_is_reported_not_hidden(self):
        record = {"uname": {"node": "m5"}}
        with patch.dict(sys.modules, {"collect_common": None}):
            clean, info = bmb.redact_record(record)
        self.assertEqual(clean, record)
        self.assertFalse(info["applied"])
        self.assertIn("not importable", info["reason"])

    def test_secret_shaped_env_names_are_never_recorded(self):
        with patch.dict(os.environ, {"MLX_OMARCHY_X": "1", "VK_ICD_FILENAMES": "/dev/null",
                                     "MLX_API_TOKEN": "abc", "VK_SECRET": "s"}):
            env = bmb.relevant_env()
        self.assertEqual(env, {"MLX_OMARCHY_X": "1", "VK_ICD_FILENAMES": "/dev/null"})

    def test_environment_replaces_the_host_name(self):
        env = bmb.environment()
        self.assertEqual(env["uname"]["node"], "[host]")
        self.assertIn("model", env)
        self.assertNotIn("device_tree_model", env)


class VulkanSummaryTests(unittest.TestCase):
    SUMMARY = (
        "Devices:\n========\nGPU0:\n"
        "\tdeviceName        = Apple M5 Max (G17C B1)\n"
        "\tdriverName        = Borealis\n"
        "\tdriverInfo        = Mesa git-d4ad4a4dce\n"
        "\tapiVersion        = 1.4.370\n"
        "GPU1:\n"
        "\tdeviceName        = llvmpipe (LLVM 15.0.7, 256 bits)\n"
        "\tdriverName        = llvmpipe\n"
        "\tapiVersion        = 1.3.255\n")

    def test_summary_devices_are_parsed_in_order(self):
        devices = bmb.parse_vulkaninfo_summary(self.SUMMARY)
        self.assertEqual([d["deviceName"] for d in devices],
                         ["Apple M5 Max (G17C B1)", "llvmpipe (LLVM 15.0.7, 256 bits)"])
        self.assertEqual(devices[0]["driverName"], "Borealis")
        self.assertEqual(devices[0]["driverInfo"], "Mesa git-d4ad4a4dce")
        self.assertEqual(devices[0]["apiVersion"], "1.4.370")
        self.assertNotIn("driverInfo", devices[1])

    def test_full_dump_blocks_parse_too(self):
        text = ("VkPhysicalDeviceProperties:\n===========================\n"
                "\tapiVersion         = 1.4.370 (4203264)\n"
                "\tdeviceName         = Apple M5 Max (G17C B1)\n"
                "\tdriverName         = Borealis\n"
                "VkPhysicalDeviceLimits:\n---------------------\n"
                "\tmaxStorageBufferRange = 2147483647\n")
        devices = bmb.parse_vulkaninfo_summary(text)
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0]["deviceName"], "Apple M5 Max (G17C B1)")
        self.assertTrue(devices[0]["apiVersion"].startswith("1.4.370"))

    def test_no_devices_gives_an_empty_list(self):
        self.assertEqual(bmb.parse_vulkaninfo_summary("ERROR: [Loader Message]\n"), [])

    def test_missing_vulkaninfo_is_an_error_dict_not_an_exception(self):
        with patch("subprocess.run", side_effect=FileNotFoundError("vulkaninfo")):
            result = bmb.vulkaninfo_summary()
        self.assertIn("FileNotFoundError", result["error"])

    def test_vulkaninfo_without_devices_reports_its_stderr(self):
        fake = subprocess.CompletedProcess(
            ["vulkaninfo", "--summary"], 1, stdout="", stderr="ERROR: no ICDs")
        with patch("subprocess.run", return_value=fake):
            result = bmb.vulkaninfo_summary()
        self.assertEqual(result["error"], "ERROR: no ICDs")


class LockTests(unittest.TestCase):
    def test_a_created_lock_file_is_removed_and_a_preexisting_one_kept(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            created = Path(tmp) / "created.lock"
            with bmb.hold_lock(str(created)):
                self.assertTrue(created.exists())
            self.assertFalse(created.exists())

            kept = Path(tmp) / "kept.lock"
            kept.write_text("holder\n")
            with bmb.hold_lock(str(kept)):
                self.assertTrue(kept.exists())
            self.assertEqual(kept.read_text(), "holder\n")

    def test_no_lock_path_is_a_no_op(self):
        with bmb.hold_lock(None) as handle:
            self.assertIsNone(handle)


class CommandLineTests(unittest.TestCase):
    def test_self_test_passes_without_mlx(self):
        out = subprocess.run([sys.executable, str(SCRIPT), "--self-test"],
                             capture_output=True, text=True, check=False, timeout=120)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("SELF-TEST OK", out.stdout)
        self.assertNotIn("FAIL", out.stdout)

    def test_bad_spec_is_a_usage_error(self):
        out = subprocess.run([sys.executable, str(SCRIPT), "--spec-gbs", "614,abc"],
                             capture_output=True, text=True, check=False, timeout=120)
        self.assertEqual(out.returncode, 2)
        self.assertIn("bad --spec-gbs entry 'abc'", out.stderr)

    def test_bad_device_and_op_are_usage_errors(self):
        for flag, value in (("--device", "tpu"), ("--ops", "scatter")):
            out = subprocess.run([sys.executable, str(SCRIPT), flag, value],
                                 capture_output=True, text=True, check=False, timeout=120)
            self.assertEqual(out.returncode, 2, value)

    def test_gib_and_passes_bounds_are_usage_errors(self):
        for args in (["--gib", "0"], ["--passes", "0"], ["--warmup", "-1"]):
            out = subprocess.run([sys.executable, str(SCRIPT), *args],
                                 capture_output=True, text=True, check=False, timeout=120)
            self.assertEqual(out.returncode, 2, args)

    def test_without_mlx_the_run_refuses_before_taking_a_lock(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / "gpu.lock"
            out = subprocess.run(
                [sys.executable, str(SCRIPT), "--quick", "--lock", str(lock)],
                capture_output=True, text=True, check=False, timeout=120)
            self.assertEqual(out.returncode, 2, out.stderr)
            self.assertIn("verified=no-mlx", out.stdout)
            self.assertIn("mlx is not importable", out.stderr)
            self.assertFalse(lock.exists())


if __name__ == "__main__":
    unittest.main()
