import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import maclab
import nvme
import run

CONDITIONS = {"on_ac": True, "cpu_busy_percent": 2, "backlight_percent": 50}
ROOT = Path(__file__).resolve().parents[2]
G41_FIXTURE = Path(__file__).resolve().parent / "fixtures/g41-m5-nvme-fio"


def score_path(base):
    return subprocess.run(
        [sys.executable, nvme.__file__, "score", base],
        text=True,
        capture_output=True,
        check=False,
        timeout=10,
    )


def rows(rates):
    return [
        {
            "metric": metric,
            "value": rate,
            "unit": "MB/s" if i < 2 else "kIOPS",
            "version": "3.43",
            "set": "bench-4",
            "category": "Storage",
            "higher_is_better": True,
            "reason": None,
        }
        for i, (metric, rate) in enumerate(zip(nvme.METRICS, rates, strict=True))
    ]


class NVMeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base / "omarchy/nvme"
        for side in ("macos", "omarchy"):
            folder = self.base / side
            out = folder / "nvme"
            out.mkdir(parents=True)
            (folder / "pair").write_text("p01")
            (folder / "source").write_text("a" * 40)
            (folder / "maclab").write_text(maclab.COMMIT)
            (out / "complete").touch()
            extra = (
                {"low_power_mode": False}
                if side == "macos"
                else {"power_profile": "balanced"}
            )
            run.save(out / "bench-conditions.json", {**CONDITIONS, **extra})
            run.save(out / "bench.json", rows([1000, 1000, 100, 100]))

    def score(self, rc):
        result = score_path(self.base)
        self.assertEqual(result.returncode, rc, result.stderr + result.stdout)
        self.assertNotIn("Traceback", result.stderr)
        return result.stdout

    def test_checked_in_g41_fixture_passes_at_target(self):
        result = score_path(G41_FIXTURE)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        for metric in nvme.METRICS:
            self.assertIn(metric, result.stdout)
        self.assertIn("PASS NVMe", result.stdout)
        self.assertIn("target=112.3%", result.stdout)

    def test_ci_job_scores_the_checked_in_g41_receipt(self):
        workflow = (ROOT / ".github/workflows/par-m5.yml").read_text()
        self.assertIn("nvme-fio-receipt-gate:", workflow)
        self.assertIn(
            "python3 benchmarks/par-m5/nvme.py score "
            "benchmarks/par-m5/fixtures/g41-m5-nvme-fio",
            workflow,
        )

    def test_g41_fixture_fails_below_target_for_sequential_and_4k_random(self):
        cases = {
            "fio-seq-read": 1122.999999,
            "fio-rand-read-4k": 112.29999999,
        }
        for metric, below in cases.items():
            with self.subTest(metric=metric):
                copy = self.base / f"fixture-{metric}"
                shutil.copytree(G41_FIXTURE, copy)
                receipt = copy / "omarchy/nvme/bench.json"
                rows = json.loads(receipt.read_text())
                next(row for row in rows if row["metric"] == metric)["value"] = below
                receipt.write_text(json.dumps(rows))
                result = score_path(copy)
                self.assertEqual(
                    result.returncode, 1, result.stderr + result.stdout
                )
                self.assertIn("FAIL NVMe", result.stdout)

    def test_equality_and_unrounded_miss(self):
        for rate, expected in [(112.3, 0), (112.29999999, 1)]:
            run.save(self.out / "bench.json", rows([1123, 1123, 112.3, rate])[::-1])
            text = self.score(expected)
            self.assertIn("target=112.3%", text)
            self.assertIn("FAIL NVMe" if expected else "PASS NVMe", text)
            if expected:
                self.assertNotIn("M5 Max=112.300000%", text)

    def test_geometric_not_arithmetic_or_per_job(self):
        # Arithmetic mean is 112.5%, geometric mean only 100%.
        run.save(self.out / "bench.json", rows([500, 2000, 100, 100]))
        self.assertIn("FAIL NVMe: M5 Max=100.000000%", self.score(1))
        run.save(self.out / "bench.json", rows([500, 2000, 100, 200]))
        self.assertIn("PASS NVMe: M5 Max=118.920712%", self.score(0))

    def test_missing_duplicate_fallback_and_bad_measurements(self):
        valid = rows([1000, 1000, 100, 100])
        invalid = [valid[:-1], valid + valid[:1], valid[:3] + valid[:1]]
        for changes in [
            {"reason": "fell_back"},
            {"category": "CPU"},
            {"unit": "MB/s"},
            {"set": "bench-3"},
            {"version": "3.42"},
            {"higher_is_better": False},
            *(
                {"value": v}
                for v in (0, -1, True, "10", None, float("nan"), float("inf"))
            ),
        ]:
            invalid.append([*valid[:3], dict(valid[-1], **changes)])
        for bad in invalid:
            with self.subTest(rows=bad), self.assertRaises(ValueError):
                (self.out / "bench.json").write_text(json.dumps(bad))
                nvme.replay(self.out.parent)

    def test_unmatched_incomplete_and_busy_runs_refused(self):
        for name in ("source", "pair", "maclab"):
            path = self.out.parent / name
            original = path.read_text()
            path.write_text("different")
            self.score(2)
            path.write_text(original)
        (self.out / "complete").unlink()
        self.score(2)
        (self.out / "complete").touch()
        run.save(
            self.out / "bench-conditions.json",
            dict(CONDITIONS, cpu_busy_percent=5.1, power_profile="balanced"),
        )
        self.score(2)

    def test_staged_runner_is_pinned_before_execution(self):
        with self.assertRaisesRegex(ValueError, "wrong Mac Lab"):
            maclab.runner(b"raise RuntimeError('unexpected execution')")

    def test_localbench_receives_only_fio_metrics(self):
        (self.base / "macos/assets.json").write_text("[]")
        out = self.base / "macos/nvme"
        with (
            patch("platform.system", return_value="Darwin"),
            patch("platform.machine", return_value="arm64"),
            patch("subprocess.check_output", side_effect=["Mac17,11", "27.2.1"]),
            patch("subprocess.run") as command,
        ):
            nvme.macos(self.base, out, io.StringIO())
        self.assertEqual(
            command.call_args.args[0], [self.base / "localbench", out, *nvme.METRICS]
        )
        self.assertTrue(command.call_args.kwargs["check"])

    @unittest.skipUnless(
        os.getenv("PAR_M5_TEST_REFERENCE") == "1", "CI checks pinned fio runner"
    )
    def test_pinned_runner_argv_and_fio_json(self):
        # Real bench-4 settings, fio argument builder, parser and cleanup.
        # Substitute the device and executable, never allocate the 8 GiB file in CI.
        bench = self.base / "omarchy-maclab/internal/agent/tests/bench"
        (bench / "sets").mkdir(parents=True)
        for path, sha, size in [
            ("bench.py", maclab.RUNNER, 68571),
            ("sets/bench-4.json", nvme.MANIFEST, 26796),
        ]:
            src = maclab.fetch(
                self.base, False, path, f"{maclab.BASE}/{path}", sha, size
            )
            (bench / path).write_bytes(src.read_bytes())
        lab = maclab.runner((bench / "bench.py").read_bytes())
        commands = []
        cached = 0

        def fake_run(cmd, **kwargs):
            if cmd[0] == "fincore":
                return lab.Ran(0, str(cached), 0)
            commands.append(cmd)
            rw = next(opt[5:] for opt in cmd if opt.startswith("--rw="))
            side = "write" if "write" in rw else "read"
            stats = {"io_bytes": 8192, "bw_bytes": 1234000000, "iops": 56700}
            return lab.Ran(0, json.dumps({"jobs": [{side: stats}]}), 1)

        with (
            patch.object(run, "check_host"),
            patch.object(
                run,
                "conditions",
                return_value=dict(CONDITIONS, power_profile="balanced"),
            ),
            patch.object(maclab, "runner", return_value=lab),
            patch.object(maclab, "prepare"),
            patch.object(lab, "cool_down", return_value=(0, 40)),
            patch.object(
                lab, "storage_room", return_value={"bytes": 10**12, "fill_percent": 50}
            ),
            patch.object(lab.Ctx, "program", return_value="fio"),
            patch.object(lab.Ctx, "libs", return_value={}),
            patch.object(
                lab.Host, "which", side_effect=lambda x: x if x == "fincore" else None
            ),
            patch.object(lab.Host, "run", side_effect=fake_run),
        ):
            nvme.linux(self.base, self.out, io.StringIO())
            rates = nvme.replay(self.out.parent)
            good_commands = commands.copy()
            cached = 1 << 30  # 12.5% of the 8 GiB file; reject cached results.
            nvme.linux(self.base, self.out, io.StringIO())
            with self.assertRaisesRegex(ValueError, "fell_back"):
                nvme.replay(self.out.parent)
        self.assertEqual(
            list(rates.values()),
            [1234, 1234, Decimal("56.7"), Decimal("56.7")],
        )
        scratch = {
            opt[11:]
            for cmd in good_commands
            for opt in cmd
            if opt.startswith("--filename=")
        }
        self.assertEqual(len(scratch), 1)
        self.assertFalse(Path(scratch.pop()).exists())
        for cmd, rw in zip(
            good_commands,
            ["write", "read", "write", "randread", "randwrite"],
            strict=True,
        ):
            required = {
                "fio",
                f"--rw={rw}",
                "--direct=1",
                "--ioengine=psync",
                "--iodepth=1",
                "--output-format=json",
            }
            if rw.startswith("rand"):
                required.update(
                    {
                        "--bs=4k",
                        "--numjobs=32",
                        "--size=256M",
                        "--offset_increment=256M",
                        "--time_based",
                        "--runtime=30",
                        "--group_reporting",
                    }
                )
            else:
                required.update({"--bs=1M", "--size=8G"})
            self.assertFalse(required.difference(cmd), cmd)
