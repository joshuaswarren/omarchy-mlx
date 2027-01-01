import contextlib
import hashlib
import io
import json
import os
import shutil
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import maclab
import run
import stream

FIXTURE = Path(__file__).resolve().parent / "fixtures/g41-m5-stream-ram"
ROOT = Path(__file__).resolve().parents[2]

STREAM_TEXT = """STREAM Version 5.10
Copy:      123456.7    120000.0    110000.0    125000.0
Triad:     234567.8    220000.0    210000.0    240000.0
Solution Validates: avg error less than 1.000000e-13 on all three arrays
"""


class StreamTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.mac = self.base / "macos/ram"
        self.linux = self.base / "omarchy/ram"
        for folder, profile in [
            (self.mac, {"low_power_mode": False}),
            (self.linux, {"power_profile": "balanced"}),
        ]:
            folder.mkdir(parents=True)
            (folder / "complete").write_text(datetime.now(UTC).isoformat() + "\n")
            run.save(
                folder / "bench-conditions.json",
                dict(on_ac=True, backlight_percent=50, cpu_busy_percent=1, **profile),
            )
            rows = [
                {
                    "metric": name,
                    "value": value,
                    "unit": "GB/s",
                    "api": None,
                    "reason": None,
                    "category": "Memory",
                    "set": "bench-4",
                    "version": "5.10",
                    "higher_is_better": True,
                }
                for name, value in zip(stream.METRICS, [100, 100])
            ]
            run.save(folder / "bench.json", rows)
        (self.mac.parent / "maclab").write_text(maclab.COMMIT)
        (self.mac.parent / "platform.txt").write_text(
            "ProductVersion: 27.2.1\nmachdep.cpu.brand_string: Apple M4\nprivate data\n"
        )
        self.set_linux(98.8, 98.8)
        run.save(
            self.linux / "ram.json",
            {
                "chip": "Apple M5 Max",
                "kernel": "7.3.0",
                "maclab": maclab.COMMIT,
                "source": "a" * 40,
                "bench_sha256": hashlib.sha256(
                    (self.linux / "bench.json").read_bytes()
                ).hexdigest(),
            },
        )

    def set_linux(self, copy, triad):
        rows = json.loads((self.linux / "bench.json").read_text())
        for row, value in zip(rows, [copy, triad]):
            row["value"] = value
        run.save(self.linux / "bench.json", rows)
        info = json.loads((self.linux / "ram.json").read_text()) if (self.linux / "ram.json").exists() else None
        if info:
            info["bench_sha256"] = hashlib.sha256((self.linux / "bench.json").read_bytes()).hexdigest()
            run.save(self.linux / "ram.json", info)

    def cli(self, action, code):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                status = stream.main([action, str(self.base)])
            except SystemExit as exc:
                status = exc.code
        self.assertEqual(status, code, err.getvalue())
        if code == 2:
            self.assertEqual(out.getvalue(), "")
        self.assertNotIn("private data", out.getvalue())
        return err.getvalue() if code == 2 else out.getvalue()

    def test_ci_checks_the_published_stream_capture(self):
        workflow = (ROOT / ".github/workflows/par-m5.yml").read_text()
        self.assertIn("receipts/m5-max-stream/**", workflow)
        # A duplicate YAML job ID could silently replace the live gate with
        # G41's paired fixture check, even when both commands appear in text.
        self.assertEqual(workflow.count("\n  stream-ram-receipt-gate:\n"), 1)
        self.assertEqual(workflow.count("\n  stream-ram-spec-gate:\n"), 1)
        job = workflow.split("\n  stream-ram-spec-gate:\n")[1].split("\n\n")[0]
        self.assertIn(
            "run: python3 benchmarks/par-m5/stream.py gate receipts/m5-max-stream",
            job,
        )
        self.assertNotIn("continue-on-error", job)
        self.assertNotIn("if:", job)

    def test_gate_needs_all_linux_files_but_no_macos_reference(self):
        self.mac.parent.rename(self.base / "unused")
        self.set_linux(550, 550)
        self.cli("gate", 0)
        for name in ("complete", "ram.json", "bench.json", "bench-conditions.json"):
            with self.subTest(missing=name):
                path = self.linux / name
                saved = path.rename(self.base / name)
                self.assertIn(name, self.cli("gate", 2))
                saved.rename(path)
        bench = self.linux / "bench.json"
        bench.write_text(bench.read_text() + " ")
        self.assertIn("matching M5 Max", self.cli("gate", 2))

    def test_gate_uses_capture_time_not_checkout_time(self):
        self.set_linux(550, 550)
        marker = self.linux / "complete"
        now = datetime.now(UTC)
        cutoff = now - timedelta(days=7)
        marker.write_text(cutoff.isoformat() + "\n")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(stream.gate(self.base, now))
        marker.write_text((cutoff - timedelta(microseconds=1)).isoformat())
        self.assertIn("stale", self.cli("gate", 2))
        for stamp in (
            "",
            "not a timestamp",
            now.replace(tzinfo=None).isoformat(),
            (now + timedelta(days=1)).isoformat(),
        ):
            with self.subTest(stamp=stamp):
                marker.write_text(stamp)
                self.cli("gate", 2)

    def test_gate_enforces_the_exact_spec_floor_for_each_rate(self):
        self.set_linux(521.9, 521.9)
        self.assertEqual(self.cli("gate", 0).count("PASS"), 2)
        for metric, rates in [
            ("stream-copy", (521.899999, 600)),
            ("stream-triad", (600, 521.899999)),
        ]:
            with self.subTest(metric=metric):
                self.set_linux(*rates)
                output = self.cli("gate", 1)
                self.assertIn(f"FAIL M5 Max {metric}", output)
                self.assertEqual(output.count("FAIL"), 1)

    def test_gate_reads_the_configured_spec_and_refuses_an_invalid_target(self):
        config = self.base / "config.json"
        self.set_linux(510, 510)
        self.cli("gate", 1)
        with patch.object(stream, "CONFIG", config):
            self.cli("gate", 2)
            run.save(config, {"m5_max": {"ram_spec_gb_s": 600}})
            self.cli("gate", 0)
            for spec in (0, -1, None, True, "600"):
                with self.subTest(spec=spec):
                    run.save(config, {"m5_max": {"ram_spec_gb_s": spec}})
                    self.cli("gate", 2)

    def test_higher_is_better_geometric_mean(self):
        # sqrt(0.5 x 2) is 100%, not the arithmetic mean of the ratios.
        self.set_linux(50, 200)
        receipt = json.loads(self.cli("score", 0))
        self.assertEqual(receipt["ram_percent"], 100)
        self.assertTrue(receipt["passed"])
        self.assertEqual(receipt["m4_macos"], dict.fromkeys(stream.METRICS, 100.0))
        self.assertEqual(receipt["m5_max_linux"]["stream-triad"], 200.0)
        self.assertEqual(receipt["units"], dict.fromkeys(stream.METRICS, "GB/s"))
        self.assertEqual(receipt["target_percent"], 98.8)
        self.assertEqual(receipt["macos_version"], "27.2.1")
        self.assertEqual(receipt["kernel_grades"], [
            "FAIL STREAM Copy: M5 Max Linux 50 GB/s < 98.8% of M4 macOS 100 GB/s",
            "PASS STREAM Triad: M5 Max Linux 200 GB/s >= 98.8% of M4 macOS 100 GB/s",
        ])

    @staticmethod
    def manifest(side):
        (side / "SHA256SUMS").write_text("".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(side)}\n"
            for path in sorted(side.rglob("*")) if path.is_file() and path.name != "SHA256SUMS"
        ))

    def pair_m5(self):
        (self.linux.parent / "platform.txt").write_text(
            "7.3.0\napple,k114c\napple,t6050\n18\ndeviceName = G17C B1\n"
        )
        (self.mac.parent / "platform.txt").write_text(
            "ProductVersion:\t27.2.1\nhw.model: Mac17,11\n"
            "machdep.cpu.brand_string: Apple M5 Max\n"
            "hw.physicalcpu: 18\nhw.memsize: 137438953472\nprivate data\n"
        )
        for side in (self.mac.parent, self.linux.parent):
            (side / "pair").write_text("private pair\n")
            (side / "source").write_text("a" * 40 + "\n")
            (side / "maclab").write_text(maclab.COMMIT + "\n")
        self.manifest(self.mac.parent)

    def test_grade_each_kernel_against_its_own_macos_rate(self):
        self.pair_m5()
        rows = json.loads((self.mac / "bench.json").read_text())
        rows[1]["value"] = 200
        run.save(self.mac / "bench.json", rows[::-1])
        self.manifest(self.mac.parent)
        self.set_linux(98.8, 197.6)
        out = self.cli("grade", 0)
        self.assertNotIn("private pair", out)
        self.assertIn("source=" + "a" * 40, out)
        self.assertIn("kernel=7.3.0 macOS=27.2.1", out)
        for side, folder in [("macos", self.mac), ("linux", self.linux)]:
            digest = hashlib.sha256((folder / "bench.json").read_bytes()).hexdigest()
            self.assertIn(f"{side}_sha256={digest}", out)
        self.assertIn("PASS STREAM Copy: M5 Max Linux 98.8 GB/s >= 98.8% of M5 Max macOS 100 GB/s", out)
        self.assertIn("PASS STREAM Triad: M5 Max Linux 197.6 GB/s >= 98.8% of M5 Max macOS 200 GB/s", out)

    def test_grade_cannot_average_away_a_miss(self):
        self.pair_m5()
        for copy, triad, missed, passed in [
            (98.7999999999, 150, "Copy", "Triad"),
            (150, 98.7999999999, "Triad", "Copy"),
        ]:
            with self.subTest(missed=missed):
                self.set_linux(copy, triad)
                out = self.cli("grade", 1)
                self.assertIn(f"FAIL STREAM {missed}: M5 Max Linux 98.7999999999 GB/s < 98.8%", out)
                self.assertIn(f"PASS STREAM {passed}:", out)

    def test_grade_requires_matched_m5_captures(self):
        self.cli("grade", 2)  # M4 is only valid for the legacy cross-chip score.
        self.pair_m5()
        self.cli("score", 2)
        for path, bad in [
            (self.mac.parent / "platform.txt", "ProductVersion: 27.2.1\nmachdep.cpu.brand_string: Apple M4\n"),
            (self.mac.parent / "source", "b" * 40),
            (self.linux.parent / "pair", "other"),
            (self.linux.parent / "maclab", "0" * 40),
            (self.linux.parent / "platform.txt", "7.3.1\napple,k114c\napple,t6050\n18\nG17C B1\n"),
            (self.mac.parent / "pair", ""),
        ]:
            with self.subTest(path=path):
                original = path.read_text()
                path.write_text(bad)
                self.cli("grade", 2)
                path.write_text(original)
        with (self.linux / "bench.json").open("a") as f:
            f.write("\n")
        self.cli("grade", 2)

    def test_grade_native_runbook_pair_without_recapture(self):
        self.pair_m5()
        (self.linux / "ram.json").unlink()
        platform = self.linux.parent / "platform.txt"
        self.manifest(self.linux.parent)
        self.assertEqual(self.cli("grade", 0).count("PASS STREAM"), 2)
        with (self.linux / "bench.json").open("a") as f:
            f.write("\n")
        self.cli("grade", 2)
        platform.write_text(platform.read_text().replace("k114c", "k114s"))
        self.manifest(self.linux.parent)
        self.cli("grade", 2)

    def test_grade_rejects_unverified_reference_and_disagreeing_source(self):
        self.pair_m5()
        with (self.mac / "bench.json").open("a") as f:
            f.write("\n")
        self.cli("grade", 2)
        for side in (self.mac.parent, self.linux.parent):
            (side / "source").write_text("b" * 40)
        self.manifest(self.mac.parent)
        self.cli("grade", 2)

    def test_ci_job_grades_the_checked_in_g41_receipt(self):
        workflow = (ROOT / ".github/workflows/par-m5.yml").read_text()
        self.assertIn("stream-ram-receipt-gate:", workflow)
        self.assertIn(
            "python3 benchmarks/par-m5/stream.py grade "
            "benchmarks/par-m5/fixtures/g41-m5-stream-ram",
            workflow,
        )

    def test_g41_fixture_grades_at_target_and_fails_below(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = stream.main(["grade", str(FIXTURE)])
        self.assertEqual(status, 0, err.getvalue())
        self.assertIn("PASS STREAM Copy: M5 Max Linux 98.8 GB/s >= 98.8% of M5 Max macOS 100 GB/s", out.getvalue())
        self.assertIn("PASS STREAM Triad: M5 Max Linux 197.6 GB/s >= 98.8% of M5 Max macOS 200 GB/s", out.getvalue())

        for metric, missed, passed, low in [
            ("stream-copy", "Copy", "Triad", 98.79),
            ("stream-triad", "Triad", "Copy", 197.59),
        ]:
            with self.subTest(metric=metric):
                copy_dir = self.base / f"fixture-{metric}"
                shutil.copytree(FIXTURE, copy_dir)
                bench = copy_dir / "omarchy/ram/bench.json"
                rows = json.loads(bench.read_text())
                for row in rows:
                    if row["metric"] == metric:
                        row["value"] = low
                run.save(bench, rows)
                self.manifest(copy_dir / "omarchy")
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    status = stream.main(["grade", str(copy_dir)])
                self.assertEqual(status, 1, err.getvalue())
                self.assertIn(f"FAIL STREAM {missed}:", out.getvalue())
                self.assertIn(f"PASS STREAM {passed}:", out.getvalue())

    def test_macos_rows_omit_the_empty_api_field(self):
        # Mac Lab's macOS runner writes api with omitempty, so a STREAM row has
        # no api key at all, while the Linux runner writes "api": null.
        rows = json.loads((self.mac / "bench.json").read_text())
        for row in rows:
            del row["api"]
        run.save(self.mac / "bench.json", rows)
        receipt = json.loads(self.cli("score", 0))
        self.assertEqual(receipt["ram_percent"], 98.8)
        rows[0]["api"] = "stream"
        run.save(self.mac / "bench.json", rows)
        self.cli("score", 2)

    def test_exact_floor_and_rounded_miss(self):
        receipt = json.loads(self.cli("score", 0))
        self.assertEqual(receipt["ram_percent"], 98.8)
        self.set_linux(98.7999999999, 98.7999999999)
        receipt = json.loads(self.cli("score", 1))
        self.assertFalse(receipt["passed"])
        self.assertAlmostEqual(receipt["ram_percent"], 98.8)

    def test_reject_invalid_measurements_and_conditions(self):
        path = self.mac / "bench.json"
        rows = json.loads(path.read_text())
        for change in [
            {"reason": "fell_back"},
            {"api": "macsmc-hwmon"},
            {"unit": "MB/s"},
            {"value": True},
            {"value": 0},
            {"value": "98.8"},
            {"set": "bench-3"},
            {"version": "5.10.1"},
            {"category": "Storage"},
            {"higher_is_better": False},
            {"metric": "stream-scale"},
        ]:
            with self.subTest(change=change):
                run.save(path, [*rows[:1], dict(rows[1], **change)])
                self.cli("score", 2)
        run.save(path, rows[:-1])
        self.cli("score", 2)
        run.save(path, rows)
        path.write_text(path.read_text().replace('"value": 100,', '"value": 1e500,'))
        self.cli("score", 2)
        run.save(path, rows)
        (self.mac / "complete").unlink()
        self.cli("score", 2)
        (self.mac / "complete").touch()
        run.save(self.linux / "bench-conditions.json", {"on_ac": False, "cpu_busy_percent": 0})
        self.cli("score", 2)

    def test_no_m4_substitution_or_mismatched_capture(self):
        platform_file = self.mac.parent / "platform.txt"
        original = platform_file.read_text()
        platform_file.write_text(original.replace("M4", "M4 Pro"))
        self.cli("score", 2)
        platform_file.write_text(original.replace("27.2.1", "27.0"))
        self.cli("score", 2)
        platform_file.write_text(original)
        (self.mac.parent / "maclab").write_text("0" * 40)
        self.cli("score", 2)
        (self.mac.parent / "maclab").write_text(maclab.COMMIT)
        path = self.linux / "ram.json"
        info = json.loads(path.read_text())
        for key, value in [("chip", "Apple M5"), ("source", "dirty"), ("kernel", "path/log"),
                           ("bench_sha256", "0" * 64)]:
            run.save(path, {**info, key: value})
            self.cli("score", 2)

    def test_no_nonfinite_json_on_output(self):
        with patch.object(stream, "score", return_value={"ram_percent": float("nan")}):
            self.assertIn("JSON", self.cli("score", 2))

    def test_capture_as_desktop_user_and_replay(self):
        lab = Mock()
        lab.Host.return_value.cpus.return_value = 18
        lab.Host.return_value.lock.return_value = contextlib.nullcontext()
        lab.cpu_temp.return_value = 38
        lab.selected.return_value = [{"id": key} for key in stream.METRICS]
        rows = json.loads((self.linux / "bench.json").read_text())
        conditions = json.loads((self.linux / "bench-conditions.json").read_text())
        info = json.loads((self.linux / "ram.json").read_text())
        self.linux.parent.rename(self.base / "original")
        with (
            patch.object(run, "check_host"),
            patch.object(run, "conditions", return_value=conditions),
            patch.object(stream, "provenance", return_value=info),
            patch.object(lab, "run_list", side_effect=lambda *a, **k: k["out"].extend(rows)),
            patch.object(maclab, "load", return_value=(lab, {"set": "bench-4"})),
            patch.object(maclab, "prepare") as prepare,
        ):
            self.cli("prepare", 0)
            self.assertFalse(prepare.call_args.args[-1])
            lab.Host.return_value.cpus.return_value = 17
            self.cli("capture", 2)
            lab.Host.return_value.cpus.return_value = 18
            self.cli("capture", 0)
            self.assertTrue(prepare.call_args.args[-1])
            # The capture directory is written once and never overwritten.
            self.cli("capture", 2)
        self.assertEqual(json.loads(self.cli("score", 0))["ram_percent"], 98.8)
        self.assertEqual(self.cli("gate", 1).count("FAIL"), 2)

    @unittest.skipUnless(os.getenv("PAR_M5_TEST_REFERENCE") == "1", "CI checks pinned STREAM runner")
    def test_pinned_stream_kernels(self):
        lab, spec = maclab.load(self.base, False, maclab.BENCH4)
        metrics = lab.selected(spec, "full", stream.METRICS)
        self.assertEqual(sorted(m["id"] for m in metrics), sorted(stream.METRICS))
        for m in metrics:
            self.assertEqual((m["category"], m["version"], m["unit"]), ("Memory", "5.10", "GB/s"))
        maclab.prepare(self.base, spec, metrics, False)
        ctx = lab.Ctx(lab.Host(), spec, self.base, self.base)
        by_id = {m["id"]: m for m in metrics}
        # The pinned build is unpacked and run; only its output is substituted.
        ctx.run = lambda *args, **kw: lab.Ran(0, STREAM_TEXT, 1.0)
        self.assertEqual(lab.METRICS["stream-copy"](ctx, by_id["stream-copy"]).value, 123.457)
        self.assertEqual(lab.METRICS["stream-triad"](ctx, by_id["stream-triad"]).value, 234.568)
        ctx.run = lambda *args, **kw: lab.Ran(0, "Copy: 1 2 3 4\n", 1.0)
        with self.assertRaises(lab.ParseError):
            lab.METRICS["stream-copy"](ctx, by_id["stream-copy"])


if __name__ == "__main__":
    unittest.main()
