import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import maclab
import run
import stream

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
            (folder / "complete").touch()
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
        self.assertNotIn("private data", out.getvalue())
        return err.getvalue() if code == 2 else out.getvalue()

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
