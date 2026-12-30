"""Offline controls for the same-boot hardware gate. No fleet access."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import mlx_provenance
from scripts.chain_census import kernel_names
from scripts.ci import default_boot as gate


class DefaultBootTests(unittest.TestCase):
    def test_requires_new_boot_same_machine_and_stock_command_line(self):
        before = {"boot": "first", "machine": "same", "cmdline": "stock"}
        after = dict(before, boot="second")
        gate.check_boot(before, after, 90)
        for change in ({"boot": "first"}, {"machine": "other"}, {"cmdline": "test"}):
            with self.subTest(change=change), self.assertRaises(gate.Failure):
                gate.check_boot(before, after | change, 90)
        with self.assertRaises(gate.Failure):
            gate.check_boot(before, after, 3600)

    def test_overrides_fail_before_running_workloads_without_disclosing_values(self):
        for key in (
            "MLX_OMARCHY_PLACED",
            "MLX_OMARCHY_QMM_NAX_F16",
            "MLX_DISABLE_COMPILE",
            "ANE_DEVICE",
            "NAX_ENABLE",
            "VK_DRIVER_FILES",
            "LD_PRELOAD",
        ):
            with self.subTest(key=key), self.assertRaises(gate.Failure) as caught:
                gate.check_flags({key: "private"}, "quiet")
            self.assertNotIn("private", str(caught.exception))
        for line in ("quiet ane.enable=1", "ane quiet", "quiet nax", "systemd.setenv=MLX_FOO=1"):
            with self.subTest(line=line), self.assertRaises(gate.Failure):
                gate.check_flags({}, line)
        gate.check_flags({"LANG": "C"}, "quiet")

    def test_wifi_requires_association_not_just_an_interface(self):
        with (
            patch.object(gate, "output", return_value="Not connected.\n"),
            self.assertRaises(gate.Failure),
        ):
            gate.wifi([Path("wlan0")])
        with patch.object(
            gate, "output", side_effect=[gate.Failure(), "Connected to private (on wlan1)\n"]
        ):
            self.assertNotIn("private", str(gate.wifi([Path("wlan0"), Path("wlan1")])))

    def test_ethernet_needs_matching_live_dhcp_address_and_carrier(self):
        with tempfile.TemporaryDirectory() as tmp:
            dev = Path(tmp) / "eth0"
            dev.mkdir()
            (dev / "ifindex").write_text("5\n")
            (dev / "carrier").write_text("1\n")
            addr = {"scope": "global", "local": "192.0.2.5", "dynamic": True, "valid_life_time": 120}
            lease = Path(tmp) / "5"
            lease.write_text("ADDRESS=192.0.2.5\nLIFETIME=300\n")
            with patch.object(gate, "output", return_value=json.dumps([{"addr_info": [addr]}])):
                gate.ethernet([dev], Path(tmp))
                (dev / "carrier").write_text("0\n")
                with self.assertRaises(gate.Failure):
                    gate.ethernet([dev], Path(tmp))
                (dev / "carrier").write_text("1\n")
                lease.write_text("ADDRESS=192.0.2.6\nLIFETIME=300\n")
                with self.assertRaises(gate.Failure):
                    gate.ethernet([dev], Path(tmp))
            # A stale networkd file must not mask a live NetworkManager lease.
            for change in ({}, {"dynamic": False}, {"valid_life_time": 0}):
                with (
                    self.subTest(change=change),
                    patch.object(
                        gate,
                        "output",
                        side_effect=[
                            json.dumps([{"addr_info": [addr | change]}]),
                            "ip_address = 192.0.2.5\ndhcp_lease_time = 300\n",
                        ],
                    ),
                ):
                    if change:
                        with self.assertRaises(gate.Failure):
                            gate.ethernet([dev], Path(tmp))
                    else:
                        gate.ethernet([dev], Path(tmp))

    def test_display_name_and_physical_mode_must_match_on_one_output(self):
        display = {
            "make": "Apple Computer Inc",
            "model": "StudioDisplay",
            "width": 5120,
            "height": 2880,
            "scale": 2,
            "serial": "private",
        }
        with patch.object(gate, "output", return_value=json.dumps([display])):
            self.assertNotIn("private", str(gate.studio_display()))
        others = [
            display | change
            for change in (
                {"width": 3840},
                {"height": 1440},
                {"model": "other"},
                {"make": "LG"},
                {"disabled": True},
            )
        ]
        with (
            patch.object(gate, "output", return_value=json.dumps(others)),
            self.assertRaises(gate.Failure),
        ):
            gate.studio_display()

    def test_requires_real_nax_dispatch_not_just_gpu_or_capabilities(self):
        names = ["MatmulF16", "QmmPrefillCoopmat16NaxF16"]
        trace = "[rtmod] DISPATCH kernel=1 count=16384 gx=1 gy=1 gz=1\n"
        self.assertEqual(gate.nax_kernel(trace, names), names[1])
        for text in (
            "",
            names[1],
            trace.replace("kernel=1", "kernel=0"),
            trace.replace("kernel=1", "kernel=999"),
        ):
            with self.subTest(text=text), self.assertRaises(gate.Failure):
                gate.nax_kernel(text, names)

    def test_qmm_checks_wheel_default_gpu_and_all_output_values(self):
        mx = Mock()
        mx.default_device.return_value = mx.gpu
        mx.device_info.return_value = {"device_name": "Apple GPU"}
        values = [[256.0] * 128 for _ in range(128)]
        mx.quantized_matmul.return_value.tolist.return_value = values
        prov = {"verified": "match", "files": [{"path": "mlx/lib/libmlx.so", "sha256": "hash"}]}
        with (
            patch.dict(sys.modules, {"mlx": Mock(core=mx), "mlx.core": mx}),
            patch.object(mlx_provenance, "installed_provenance", return_value=prov),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            gate.qmm()
            self.assertEqual(json.loads(out.getvalue())["libmlx_sha256"], "hash")
            values[-1][-1] = 0
            with self.assertRaisesRegex(gate.Failure, "numerical"):
                gate.qmm()
            mx.default_device.return_value = mx.cpu
            with self.assertRaisesRegex(gate.Failure, "GPU"):
                gate.qmm()
            prov["verified"] = "mismatch"
            with self.assertRaisesRegex(gate.Failure, "provenance"):
                gate.qmm()

    def test_only_the_replay_adds_logging_and_requires_identical_results(self):
        header = gate.ROOT / "overlay/mlx/backend/omarchy/compute.h"
        name = "QmmPrefillQ4Coopmat16NaxV2M128K32F16"
        kid = kernel_names(header).index(name)
        run = subprocess.CompletedProcess([], 0, '{"device":"Apple"}', "")
        trace = subprocess.CompletedProcess([], 0, run.stdout, f"[rtmod] DISPATCH kernel={kid} count=1")
        with (
            patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=True),
            patch.object(gate, "distribution") as dist,
            patch.object(gate, "run", side_effect=[run, trace]) as child,
        ):
            dist.return_value.locate_file.return_value = header
            self.assertEqual(gate.mlx_nax()["kernel"], name)
            dist.return_value.locate_file.assert_called_once_with(
                "mlx/include/mlx/backend/omarchy/compute.h"
            )
            first, second = child.call_args_list
            self.assertEqual(first.args, second.args)
            self.assertNotIn("env", first.kwargs)
            self.assertEqual(second.kwargs["env"], {**os.environ, "MLX_OMARCHY_TRACE_DISPATCH": "1"})
            trace.stdout = '{"device":"other"}'
            child.side_effect = [run, trace]
            with self.assertRaisesRegex(gate.Failure, "differ"):
                gate.mlx_nax()

    def test_ane_needs_golden_worker_execution_not_a_device_node(self):
        report = {
            "schema": "mlx-omarchy.parakeet-transcribe.v1",
            "mode": "golden",
            "status": "match",
            "mlx": {"libmlx_sha256": "hash"},
            "host": {"hostname": "private"},
            "verification": {
                "checks": [
                    {"check": name, "pass": True}
                    for name in ("encoder_hidden_sha256", "transcript", "token_ids")
                ]
            },
            "execution": {
                "ane_mode": True,
                "control": "gpu-chain",
                "encoder_ane_ops": 10,
                "cpu_tensor_events": 0,
                "tdt_fallback_reason": None,
            },
            "ane": {"submissions": 1, "timeouts": 0, "exec_ns": 100},
        }
        self.assertNotIn("private", str(gate.ane_result(report, "hash")))
        for field, bad in (
            ("status", "diverged"),
            ("mode", "general"),
            ("mlx.libmlx_sha256", "other"),
            ("ane.submissions", 0),
            ("ane.submissions", True),
            ("ane.timeouts", 1),
            ("ane.exec_ns", 0),
            ("execution.cpu_tensor_events", 1),
            ("execution.encoder_ane_ops", 0),
            ("execution.ane_mode", False),
            ("execution.tdt_fallback_reason", "fallback"),
            ("execution.control", "host"),
            ("verification.checks", []),
        ):
            copy = json.loads(json.dumps(report))
            parent, _, key = field.rpartition(".")
            (copy[parent] if parent else copy)[key] = bad
            with self.subTest(field=field), self.assertRaises(gate.Failure):
                gate.ane_result(copy, "hash")

    def test_reopen_requires_a_real_copy_on_the_same_device(self):
        info = json.dumps(
            {"device_name": "Apple GPU", "driver_name": "Borealis", "driver_info": "Mesa"}
        )
        smoke = "buffer round trip: OK (65536 bytes, device Apple GPU)"
        with patch.object(gate, "output", side_effect=[info, smoke]) as probe:
            self.assertEqual(gate.vulkan_reopen("Apple GPU")["driver"], "Borealis")
            probe.assert_called_with("mlx-omarchy-info", "--trace-smoke", timeout=30)
        for text in ("", smoke.replace("GPU", "other")):
            with (
                patch.object(gate, "output", side_effect=[info, text]),
                self.assertRaises(gate.Failure),
            ):
                gate.vulkan_reopen("Apple GPU")

    def test_failure_is_nonzero_redacted_and_blocks_work(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gate, "accelerators") as work:
            marker = str(Path(tmp) / "marker")
            before = {"boot": "same", "machine": "m", "cmdline": "c"}
            with (
                patch.object(gate, "identity", return_value=before),
                patch.object(gate, "uptime_seconds", return_value=20),
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(gate.main(["prepare", marker]), 0)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertNotEqual(gate.main(["after-cold-boot", marker]), 0)
                self.assertFalse(json.loads(out.getvalue())["passed"])
                work.assert_not_called()

    def test_complete_report_and_peripheral_failure_exit_codes(self):
        before = {"boot": "first", "machine": "m", "cmdline": "c"}
        after = before | {"boot": "new"}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(gate, "identity", return_value=after),
            patch.object(gate, "wifi", return_value={"associated": True}),
            patch.object(gate, "ethernet", return_value={"dhcp4": "networkd"}) as wired,
            patch.object(gate, "studio_display", return_value={"mode": "5120x2880"}),
            patch.object(gate, "accelerators", side_effect=lambda c: c.update(mlx_nax={}, ane={})),
            patch.object(gate, "output", return_value="commit"),
        ):
            marker = Path(tmp) / "marker"
            marker.write_text(json.dumps(before))
            for fail in (False, True):
                if fail:
                    wired.side_effect = gate.Failure("missing lease")
                with (
                    patch.object(gate, "uptime_seconds", return_value=120),
                    contextlib.redirect_stdout(io.StringIO()) as out,
                ):
                    self.assertEqual(gate.main(["after-cold-boot", str(marker)]), int(fail))
                report = json.loads(out.getvalue())
                self.assertEqual(report["passed"], not fail)
                self.assertEqual("ethernet" in report["failures"], fail)
                self.assertEqual("ane" in report["checks"], not fail)
                self.assertIn("studio_display", report["checks"])
                self.assertNotIn("cmdline", report["checks"]["boot"])

    def test_timeout_does_not_leak_command_output(self):
        with (
            patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("private", 1)),
            self.assertRaises(gate.Failure) as caught,
        ):
            gate.output("iw", "dev")
        self.assertNotIn("private", str(caught.exception))
