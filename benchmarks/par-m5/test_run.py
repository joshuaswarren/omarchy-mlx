import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gpu
import maclab
import run


class HarnessTest(unittest.TestCase):
    def test_list_never_loads_the_engine(self):
        output = io.StringIO()
        with patch.object(maclab, "load") as load, contextlib.redirect_stdout(output):
            self.assertEqual(run.main(["--list"]), 0)
        load.assert_not_called()
        groups = json.loads(output.getvalue())
        self.assertEqual(list(groups), ["HW Video Decode", "Energy", "NVMe", "GPU Compute AI",
                                        "RAM", "CPU", "Web", "GPU Web/2D"])
        self.assertEqual(len({name for group in groups.values() for name in group}), 22)

    def test_wrong_arch_refuses_before_network(self):
        with (patch("platform.machine", return_value="x86_64"), patch.object(maclab, "load") as load,
              self.assertRaisesRegex(ValueError, "M5 Max")):
            run.main([])
        load.assert_not_called()

    def test_host_requires_max_not_just_t6050_and_real_disk(self):
        with (patch("platform.system", return_value="Linux"), patch("platform.machine", return_value="aarch64"),
              patch.object(Path, "glob", return_value=[]), patch.object(Path, "read_bytes") as read,
              patch("os.geteuid", return_value=1000), patch("subprocess.check_output") as disk):
            read.return_value = b"apple,j714s\0apple,t6050\0"
            with self.assertRaisesRegex(ValueError, "M5 Max"):
                run.check_host(Path.home())
            read.return_value = b"apple,k114c\0apple,t6050\0"
            disk.return_value = "tmpfs\n"
            with self.assertRaisesRegex(ValueError, "NVMe"):
                run.check_host(Path.home())
            disk.return_value = "/dev/nvme0n1p5[/@home]\n"
            run.check_host(Path.home())

    def test_conditions_observe_only_and_refuse_load(self):
        lab = SimpleNamespace(on_ac=lambda h: (True, True), busy=Mock(return_value=1),
                              BUSY_LIMIT=5, POWER_PROFILE="balanced", BRIGHTNESS=0.5)
        host = Mock()
        host.run.return_value = SimpleNamespace(code=0, out="balanced\n")
        host.glob.return_value = ["panel/max_brightness"]
        host.read.side_effect = ["100", "50"]
        self.assertEqual(run.conditions(lab, host)["backlight_percent"], 50)
        host.run.assert_called_once_with(["powerprofilesctl", "get"], timeout=5)
        host.write.assert_not_called()
        lab.busy.return_value = 90
        with self.assertRaisesRegex(ValueError, "not idle"):
            run.conditions(lab, host)

    def test_missing_model_pin_is_not_a_receipt(self):
        with self.assertRaisesRegex(ValueError, "llama-model"):
            gpu.provenance("test", {"files": {"omarchy": []}})

    def test_device_selection(self):
        info = {"device_name": "Apple M5 Max (G17C B1)", "device_id": 0x6050,
                "driver": "Borealis", "icd_source": "search"}
        self.assertTrue(gpu.is_max(info))
        self.assertTrue(gpu.is_max(dict(info, driver="Honeykrisp", icd_source="packaged")))
        for change in ({"driver": "llvmpipe"}, {"device_id": 1}, {"icd_source": "override"},
                       {"device_name": "Apple M5 Pro (G17S B1)"}):
            self.assertFalse(gpu.is_max(dict(info, **change)))

    def test_never_accept_missing_duplicate_fallback_or_invalid_scores(self):
        metrics = [{"id": "a"}, {"id": "b"}]
        a = {"metric": "a", "value": 1.0, "reason": None}
        b = dict(a, metric="b")
        self.assertTrue(run.complete(metrics, [a, b]))
        for rows in ([a], [a, a], [a, b, b], [a, dict(b, reason="fell_back")]):
            self.assertFalse(run.complete(metrics, rows))
        for bad in (True, None, "1", 0, -1, float("inf"), float("nan")):
            self.assertFalse(run.complete(metrics, [a, dict(b, value=bad)]))


@unittest.skipUnless(os.getenv("PAR_M5_TEST_REFERENCE") == "1", "CI checks the pinned Mac Lab contract")
class ReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.cache = Path(tmp.name)
        cls.lab, cls.bset = maclab.load(cls.cache, False)
        cls.metrics = run.selected(cls.lab, cls.bset)

    def test_bench_3_receipts(self):
        # themartiano/omarchy-maclab@d868832, internal/agent/tests/bench/bench.py:FIELDS.
        # Use the actual run_list, entry, clean and selected, never a second serializer.
        fields = "set metric category version value unit higher_is_better spread seconds cool_down api capacity fill reason"
        lab = self.lab
        self.assertEqual(list(lab.FIELDS), fields.split())
        self.assertEqual(len(self.metrics), 22)
        self.assertEqual({m["category"] for m in self.metrics},
                         {"CPU", "GPU", "Storage", "Memory", "Web", "Video", "AI", "Power"})
        for fail in (False, True):
            def fake(ctx, metric, fail=fail):
                if fail and metric["id"] == "decode-h264-1080p":
                    raise lab.Reason("no_driver", "private detail")
                return lab.Value(1.25)

            out = self.cache / str(fail)
            with (patch.dict(lab.METRICS, dict.fromkeys(lab.METRICS, fake)),
                  patch.object(lab.Host, "lock", return_value=contextlib.nullcontext()),
                  patch.object(run, "conditions", return_value={"set": "bench-3"}),
                  patch.object(lab, "cool_down", return_value=(4, 40)),
                  patch.object(lab, "cpu_temp", return_value=40),
                  patch.object(gpu, "matmul", return_value=fake), contextlib.redirect_stdout(io.StringIO())):
                status = run.measure(lab, self.bset, self.metrics, self.cache, self.cache, out)
            self.assertEqual(status, int(fail))
            meta = json.loads((out / "provenance.json").read_text())
            self.assertEqual(list(meta["groups"]), list(run.GROUPS))
            raw = (out / "bench.json").read_text()
            self.assertNotIn("private detail", raw)
            rows = json.loads(raw)
            for row, metric in zip(rows, self.metrics, strict=True):
                self.assertEqual(list(row), fields.split())
                self.assertEqual(row["set"], "bench-3")
                self.assertEqual(row["metric"], metric["id"])
                for key in ("category", "unit", "version"):
                    self.assertEqual(row[key], metric[key])
                self.assertEqual(row["higher_is_better"], metric["direction"] == "higher")
                self.assertEqual(row["cool_down"], 4)
                self.assertEqual(row["api"], metric["omarchy"].get("api"))
                missing = fail and metric["id"] == "decode-h264-1080p"
                self.assertEqual(row["reason"], "no_driver" if missing else None)
                self.assertEqual(row["value"], None if missing else 1.25)

    def test_mlx_requires_dispatch_and_reopen(self):
        lab = self.lab
        ctx = Mock(work=self.cache)
        ctx.host.path.return_value = __file__
        identity = json.dumps({"provenance": "test", "vulkan": {}})
        score = json.dumps({"status": "ok", "tflops": 3.0})
        ctx.run.return_value = lab.Ran(0, score, 1)
        with self.assertRaisesRegex(lab.Reason, "identity, timing and dispatch"):
            gpu.matmul(lab, {})(ctx, {})
        for count, code in ((0, 0), (lab.MLX_REPS, 1), (lab.MLX_REPS, 0)):
            output = "\n".join((identity, score, json.dumps({"dispatches": count})))
            ctx.run.side_effect = [lab.Ran(0, output, 1), lab.Ran(code, identity, 1)]
            evidence = {}
            measure = gpu.matmul(lab, evidence)
            with contextlib.redirect_stdout(io.StringIO()):
                if not count or code:
                    with self.assertRaises(lab.Reason):
                        measure(ctx, {})
                else:
                    self.assertEqual(measure(ctx, {}).value, 3.0)
                    self.assertTrue(evidence["reopened"])
