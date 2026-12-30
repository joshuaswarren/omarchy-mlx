import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import energy
import maclab
import run


class EnergyTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.mac = self.base / "macos/energy"
        self.linux = self.base / "omarchy/energy"
        for folder, api, profile in [
            (self.mac, "smc-power", {"low_power_mode": False}),
            (self.linux, "macsmc-hwmon", {"power_profile": "balanced"}),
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
                    "unit": unit,
                    "api": api,
                    "reason": None,
                    "category": "Power",
                    "set": "bench-4",
                    "version": "1",
                    "higher_is_better": False,
                }
                for name, value, unit in zip(energy.METRICS, [5, 100, 500], ["W", "J", "J"])
            ]
            run.save(folder / "bench.json", rows)
        (self.mac.parent / "maclab").write_text(maclab.COMMIT)
        (self.mac.parent / "platform.txt").write_text(
            "ProductVersion: 27.2.1\nmachdep.cpu.brand_string: Apple M4\nprivate data\n"
        )
        run.save(
            self.linux / "power.json",
            {
                "chip": "Apple M5 Max",
                "kernel": "7.3.0",
                "maclab": maclab.COMMIT,
                "source": "a" * 40,
                "samples_w": dict(zip(energy.METRICS, [[5] * 60, [9, 11] * 5, [50] * 10])),
                "mean_watts": dict(zip(energy.METRICS, [5, 10, 50])),
                "bench_sha256": hashlib.sha256(
                    (self.linux / "bench.json").read_bytes()
                ).hexdigest(),
            },
        )

    def cli(self, action, code):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                status = energy.main([action, str(self.base)])
            except SystemExit as exc:
                status = exc.code
        self.assertEqual(status, code, err.getvalue())
        self.assertNotIn("private data", out.getvalue())
        return err.getvalue() if code == 2 else out.getvalue()

    def test_lower_is_better_geometric_mean_and_watts(self):
        rows = json.loads((self.mac / "bench.json").read_text())
        # 0.5 x 2 x 1 gives 100%, not the arithmetic mean of the ratios.
        rows[0]["value"], rows[1]["value"] = 2.5, 200
        run.save(self.mac / "bench.json", rows[::-1])
        receipt = json.loads(self.cli("score", 1))
        self.assertEqual(receipt["efficiency_percent"], 100)
        self.assertFalse(receipt["passed"])
        self.assertEqual(receipt["mean_watts"], dict(zip(energy.METRICS, [5, 10, 50])))
        self.assertEqual(receipt["m4_macos"]["power-all-core"], 500)
        self.assertEqual(receipt["target_percent"], 143.6)

    def test_exact_floor_and_rounded_miss(self):
        rows = json.loads((self.mac / "bench.json").read_text())
        for idle, code in [(7.18, 0), (7.1799999999, 1)]:
            for row, value in zip(rows, [idle, 143.6, 718]):
                row["value"] = value
            run.save(self.mac / "bench.json", rows)
            receipt = json.loads(self.cli("score", code))
            self.assertEqual(receipt["passed"], not code)
            self.assertAlmostEqual(receipt["efficiency_percent"], 143.6)

    def test_reject_invalid_measurements_and_conditions(self):
        path = self.mac / "bench.json"
        rows = json.loads(path.read_text())
        for change in [
            {"reason": "fell_back"},
            {"api": "macsmc-hwmon"},
            {"unit": "W"},
            {"value": True},
            {"value": 0},
            {"value": "718"},
            {"set": "bench-3"},
            {"higher_is_better": True},
            {"metric": "power-idle"},
        ]:
            with self.subTest(change=change):
                run.save(path, [*rows[:2], dict(rows[2], **change)])
                self.cli("score", 2)
        run.save(path, rows[:-1])
        self.cli("score", 2)
        run.save(path, rows)
        path.write_text(path.read_text().replace('"value": 5,', '"value": 1e500,'))
        self.cli("score", 2)
        run.save(path, rows)
        (self.mac / "complete").unlink()
        self.cli("score", 2)
        (self.mac / "complete").touch()
        run.save(self.linux / "bench-conditions.json", {"on_ac": False, "cpu_busy_percent": 0})
        self.cli("score", 2)

    def test_no_m4_substitution_or_missing_samples(self):
        platform = self.mac.parent / "platform.txt"
        original = platform.read_text()
        platform.write_text(original.replace("M4", "M4 Pro"))
        self.cli("score", 2)
        platform.write_text(original.replace("27.2.1", "27.0"))
        self.cli("score", 2)
        platform.write_text(original)
        path = self.linux / "power.json"
        power = json.loads(path.read_text())
        for key, value in [("chip", "Apple M5"), ("source", "dirty"), ("kernel", "path/log")]:
            run.save(path, {**power, key: value})
            self.cli("score", 2)
        for samples in [[], [5], [6] * 60, [0] * 60, [1000] * 60]:
            power["samples_w"]["power-idle"] = samples
            run.save(path, power)
            self.cli("score", 2)
        power["samples_w"]["power-idle"] = [5] * 60
        for value in (0, 1000):
            power["samples_w"]["power-playback-1080p"] = [value]
            run.save(path, power)
            self.assertIn("invalid PSTR", self.cli("score", 2))

    def test_minimum_valid_idle_samples_and_subwatt_readings(self):
        path = self.linux / "power.json"
        power = json.loads(path.read_text())
        power["samples_w"]["power-idle"] = [0.5, 9.5] * 15
        run.save(path, power)
        self.cli("score", 1)
        power["samples_w"]["power-idle"] = [5] * 29
        run.save(path, power)
        self.cli("score", 2)

    def test_reject_inconsistent_task_windows(self):
        path = self.linux / "power.json"
        original = path.read_bytes()
        for name in energy.METRICS[1:]:
            for readings, mean in [
                ([], 0), ([999], 999), ([1] * 5, 1), ([100] * 10, 100), ([10] * 10, 12)
            ]:
                with self.subTest(name=name, readings=readings):
                    power = json.loads(original)
                    power["samples_w"][name] = readings
                    power["mean_watts"][name] = mean
                    run.save(path, power)
                    self.cli("score", 2)

    def test_task_window_upper_limit_after_rounding(self):
        # Just under 10 s rounds to 100 J at 10 W; floor(seconds/2) is 4.
        path = self.linux / "power.json"
        power = json.loads(path.read_text())
        power["samples_w"]["power-playback-1080p"] = [10] * 4
        run.save(path, power)
        self.cli("score", 1)
        power["samples_w"]["power-playback-1080p"] = [10] * 3
        run.save(path, power)
        self.cli("score", 2)

    def test_no_nonfinite_json_on_output(self):
        with patch.object(energy, "score", return_value={"efficiency_percent": float("nan")}):
            self.assertIn("JSON", self.cli("score", 2))

    def test_reject_unrelated_linux_rows(self):
        path = self.linux / "bench.json"
        rows = json.loads(path.read_text())
        rows[2]["value"] *= 0.5
        run.save(path, rows)
        self.cli("score", 2)

    def test_require_internal_display_and_settled_battery(self):
        host, lab = Mock(), Mock()
        lab.supplies.return_value = (["battery"], [True])
        host.glob.return_value = ["card2-eDP-1/status"]
        # At its charge limit the pack reads about zero; while charging the real
        # M5 Max read 21.771 W on power_now, which must be refused.
        sysfs = {"battery/power_now": "0", "card2-eDP-1/status": "connected"}
        host.read.side_effect = sysfs.get
        energy.check_power(lab, host)
        lab.supplies.return_value = (["battery"], [False])
        with self.assertRaises(ValueError):
            energy.check_power(lab, host)
        lab.supplies.return_value = (["battery"], [True])
        # Sign does not matter: discharging is as contaminating as charging.
        for power in ["21771000", "-21771000", "500001", "1717000"]:
            sysfs["battery/power_now"] = power
            with self.assertRaises(ValueError):
                energy.check_power(lab, host)
        # At or under the threshold is settled, including the observed 21.771 W
        # charging case once the pack has actually stopped.
        for power in ["0", "499999", "500000"]:
            sysfs["battery/power_now"] = power
            energy.check_power(lab, host)
        # No power channel: fall back to current_now x voltage_now.
        del sysfs["battery/power_now"]
        sysfs.update({"battery/current_now": "0", "battery/voltage_now": "12680000"})
        energy.check_power(lab, host)
        sysfs["battery/current_now"] = "1717000"
        with self.assertRaises(ValueError):
            energy.check_power(lab, host)
        # Unreadable or malformed channels are refused, never assumed settled.
        for broken in [{"battery/current_now": None}, {"battery/current_now": "abc"},
                       {"battery/current_now": "0", "battery/voltage_now": None}]:
            sysfs.update({"battery/current_now": None, "battery/voltage_now": None})
            sysfs.update(broken)
            with self.assertRaises(ValueError):
                energy.check_power(lab, host)
        # A pack exposing neither channel is refused.
        sysfs.pop("battery/current_now", None)
        sysfs.pop("battery/voltage_now", None)
        with self.assertRaises(ValueError):
            energy.check_power(lab, host)
        # A malformed power_now refuses rather than falling back or assuming zero.
        sysfs["battery/power_now"] = "abc"
        sysfs.update({"battery/current_now": "0", "battery/voltage_now": "12680000"})
        with self.assertRaises(ValueError):
            energy.check_power(lab, host)
        # A non-string power_now is refused too, not left to raise TypeError.
        sysfs["battery/power_now"] = object()
        with self.assertRaises(ValueError):
            energy.check_power(lab, host)
        sysfs["battery/power_now"] = "0"
        # No battery at all, and more than one, are both refused before any read.
        for packs in ([], ["battery", "second"]):
            lab.supplies.return_value = (packs, [True])
            with self.assertRaises(ValueError):
                energy.check_power(lab, host)
        lab.supplies.return_value = (["battery"], [True])
        sysfs["card2-DP-7/status"] = "connected"
        host.glob.return_value.append("card2-DP-7/status")
        with self.assertRaises(ValueError):
            energy.check_power(lab, host)

    @patch("subprocess.check_output")
    def test_capture_pins_checkout_and_decoder(self, output):
        output.side_effect = ["dirty"]
        with self.assertRaisesRegex(ValueError, "clean"):
            energy.provenance()
        output.side_effect = ["", "ffmpeg version 8.0"]
        with self.assertRaisesRegex(ValueError, "9.1"):
            energy.provenance()
        output.side_effect = ["", "ffmpeg version n9.1-4\nbuild", "a" * 40, "mesa-aurora 27"]
        info = energy.provenance()
        self.assertEqual(info["ffmpeg"], "ffmpeg version n9.1-4")
        self.assertTrue(output.call_args.kwargs["text"])

    def test_capture_as_desktop_user_and_replay(self):
        lab = Mock()
        lab.Host.return_value.cpus.return_value = 18
        lab.Host.return_value.lock.return_value = contextlib.nullcontext()
        lab.cpu_temp.return_value = 38
        lab.selected.return_value = [{"id": key} for key in energy.METRICS]
        rows = json.loads((self.linux / "bench.json").read_text())
        power = json.loads((self.linux / "power.json").read_text())
        conditions = json.loads((self.linux / "bench-conditions.json").read_text())
        self.linux.parent.rename(self.base / "original")
        with (
            patch.object(run, "check_host"),
            patch.object(energy, "check_power"),
            patch.object(run, "conditions", return_value=conditions),
            patch.object(energy, "measure", return_value=(rows, power["samples_w"])),
            patch.object(energy, "provenance", return_value=power),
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
            self.cli("capture", 2)
        self.assertEqual(json.loads(self.cli("score", 1))["mean_watts"]["power-idle"], 5)

    @unittest.skipUnless(os.getenv("PAR_M5_TEST_REFERENCE") == "1", "CI checks pinned Power runner")
    def test_pinned_power_windows(self):
        lab, spec = maclab.load(self.base, False, maclab.BENCH4)
        metrics = lab.selected(spec, "full", energy.METRICS)
        # Accelerate the pinned sampler and substitute the sensor and device work.
        # Each first read is a probe, not a measurement. Task seconds include setup.
        readings = iter([99, *([5] * 60), 99, 10, 12, 99, 48, 52])
        host = lab.Host()
        ctx = lab.Ctx(host, spec, self.base, self.base)
        timer = Mock()
        timer.Event.return_value.wait.side_effect = [False, False, True] * 2
        timer.Thread.side_effect = lambda target, daemon: Mock(start=target)
        clock = Mock()
        clock.monotonic.side_effect = [0, 2, 3, 5]
        with (
            patch.object(lab, "threading", timer),
            patch.object(lab, "time", clock),
            patch.object(host, "now", return_value=0),
            patch.object(host, "sleep"),
            patch.object(host, "cpus", return_value=18),
            patch.object(lab, "watts", side_effect=readings),
            patch.object(lab, "pstr", return_value="PSTR"),
            patch.object(lab, "battery_charging", return_value=False),
            patch.object(lab, "cool_down", return_value=(0, 40)),
            patch.object(lab, "decoder") as decode,
            patch.object(
                lab, "run_coremark", return_value=lab.Ran(0, "Correct operation validated", 2)
            ) as core,
        ):
            rows, samples = energy.measure(lab, ctx, metrics)
        decode.assert_called_once_with(ctx, metrics[1], "clip-h264-1080p", realtime=True)
        core.assert_called_once_with(ctx, 18, 222223)
        self.assertEqual([r["value"] for r in rows], [5, 22, 100])
        self.assertEqual(samples, dict(zip(energy.METRICS, [[5] * 60, [10, 12], [48, 52]])))
